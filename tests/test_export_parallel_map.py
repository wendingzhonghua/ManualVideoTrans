import io
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from manual_video_trans import exporter
from manual_video_trans.background_repair import (
    FrameReference,
    GLYPH_MASK,
    LOCAL_REPAIR,
    RECTANGLE_MASK,
    SCENE_FRAME_REPAIR,
    TEXTBOX_FILL,
    repair_frame,
)
from manual_video_trans.exporter import (
    ExportTask,
    _export_parallel_limits,
    _ordered_parallel_map,
)
from manual_video_trans.models import OverlayBox, TranslationSegment


class OrderedParallelMapTests(unittest.TestCase):
    def test_runs_concurrently_and_yields_results_in_input_order(self):
        workers_ready = threading.Barrier(3)

        def worker(value):
            workers_ready.wait(timeout=3)
            if value == 0:
                time.sleep(0.04)
            return value * 10

        results = list(
            _ordered_parallel_map(
                range(3),
                worker,
                max_workers=3,
                max_pending=3,
            )
        )

        self.assertEqual(results, [0, 10, 20])

    def test_empty_input_yields_no_results(self):
        self.assertEqual(
            list(
                _ordered_parallel_map(
                    (),
                    lambda value: value,
                    max_workers=2,
                    max_pending=4,
                )
            ),
            [],
        )

    def test_worker_timeout_exception_is_not_swallowed(self):
        def worker(_value):
            raise TimeoutError("worker failed")

        with self.assertRaisesRegex(TimeoutError, "worker failed"):
            list(_ordered_parallel_map([1], worker, 1, 1))

    def test_parallel_limits_account_for_frame_size(self):
        self.assertEqual(_export_parallel_limits(1920, 1080, 16), (4, 8))
        self.assertEqual(_export_parallel_limits(3840, 2160, 16), (3, 3))
        self.assertEqual(_export_parallel_limits(7680, 4320, 16), (1, 1))
        self.assertEqual(_export_parallel_limits(1920, 1080, 2), (2, 4))

    def test_real_repair_matches_serial_in_all_modes(self):
        rng = np.random.default_rng(42)
        frames = [rng.integers(0, 256, (96, 160, 3), dtype=np.uint8)
                  for _ in range(6)]
        boxes = [
            OverlayBox(0.15, 0.2, 0.3, 0.15, source_text="first"),
            OverlayBox(0.48, 0.2, 0.3, 0.15, source_text="second"),
        ]
        for mode in (LOCAL_REPAIR, SCENE_FRAME_REPAIR, TEXTBOX_FILL):
            for mask in (RECTANGLE_MASK, GLYPH_MASK):
                with self.subTest(mode=mode, mask=mask):
                    def worker(frame):
                        return repair_frame(
                            frame, boxes, mode, references={}, mask_mode=mask,
                            context_overlays=boxes, cancel_check=lambda: False,
                        )

                    expected = [repair_frame(
                        frame, boxes, mode, references={}, mask_mode=mask,
                        context_overlays=boxes,
                    ) for frame in frames]
                    actual = list(_ordered_parallel_map(frames, worker, 4, 6))
                    for serial_frame, parallel_frame in zip(expected, actual):
                        np.testing.assert_array_equal(serial_frame, parallel_frame)

    def test_parallel_scene_repair_preserves_valid_reference(self):
        frames = [np.full((60, 80, 3), 100, dtype=np.uint8) for _ in range(4)]
        for frame in frames:
            frame[15:27, 20:40] = (0, 0, 255)
        box = OverlayBox(0.25, 0.25, 0.25, 0.2, source_text="text")
        reference = FrameReference(
            left=12,
            top=7,
            image=np.full((28, 36, 3), 100, dtype=np.uint8),
            phase="before",
        )
        references = {box.overlay_id: [reference]}
        statuses = []
        expected = repair_frame(
            frames[0], [box], SCENE_FRAME_REPAIR, references,
            expansion_pixels=0,
            status_callback=lambda _box, status: statuses.append(status),
        )
        self.assertEqual(statuses, ["采用前帧参考修复"])
        actual = list(_ordered_parallel_map(
            frames,
            lambda frame: repair_frame(
                frame, [box], SCENE_FRAME_REPAIR, references,
                expansion_pixels=0, cancel_check=lambda: False,
            ),
            4, 4,
        ))
        for frame in actual:
            np.testing.assert_array_equal(frame, expected)


class FakeCapture:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0

    def isOpened(self):
        return True

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index].copy()
        self.index += 1
        return True, frame

    def get(self, prop):
        if prop == exporter.cv2.CAP_PROP_POS_MSEC:
            return (self.index - 1) * 1000
        return 0

    def release(self):
        pass


class FakeStdin:
    def __init__(self):
        self.data = bytearray()

    def write(self, data):
        self.data.extend(data)
        return len(data)

    def close(self):
        pass


class FakeProcess:
    def __init__(self):
        self.stdin = FakeStdin()
        self.stderr = io.BytesIO()
        self.terminated = False

    def terminate(self):
        self.terminated = True

    def poll(self):
        return 1 if self.terminated else None

    def wait(self):
        return 0


class ExportFrameOrderingTests(unittest.TestCase):
    def test_pipeline_writes_repaired_frames_in_source_order(self):
        frames = [
            np.full((1, 1, 3), value, dtype=np.uint8)
            for value in range(4)
        ]
        capture = FakeCapture(frames)
        process = FakeProcess()
        workers_ready = threading.Barrier(4)

        def repair_out_of_order(frame, *_args, **_kwargs):
            value = int(frame[0, 0, 0])
            workers_ready.wait(timeout=3)
            time.sleep((3 - value) * 0.01)
            repaired = frame.copy()
            repaired[0, 0, 0] += 10
            return repaired

        segment = TranslationSegment(
            start=0,
            end=4,
            overlays=[OverlayBox(0, 0, 1, 1, source_text="text")],
            repair_mode=LOCAL_REPAIR,
            removal_mask_mode=RECTANGLE_MASK,
        )
        task = ExportTask(
            ffmpeg="ffmpeg",
            video_path="source.mp4",
            output_path="output.mp4",
            width=1,
            height=1,
            duration=4,
            segments=[segment],
        )

        with (
            patch.object(exporter.cv2, "VideoCapture", return_value=capture),
            patch.object(exporter.subprocess, "Popen", return_value=process),
            patch.object(exporter, "repair_frame", side_effect=repair_out_of_order),
            patch.object(exporter.os, "cpu_count", return_value=4),
        ):
            code, error_text = task._run_frame_pipeline(
                ["ffmpeg"],
                [segment],
                {},
                fps=1,
                frame_count=4,
                width=1,
                height=1,
            )

        self.assertEqual(code, 0, error_text)
        output = np.frombuffer(process.stdin.data, dtype=np.uint8).reshape(
            (4, 1, 1, 3)
        )
        self.assertEqual(output[:, 0, 0, 0].tolist(), [10, 11, 12, 13])

    def test_cancel_discards_inflight_frames(self):
        frames = [np.full((1, 1, 3), value, dtype=np.uint8) for value in range(4)]
        capture = FakeCapture(frames)
        process = FakeProcess()
        started = threading.Event()
        result = []

        def repair_until_cancelled(frame, *_args, cancel_check, **_kwargs):
            started.set()
            while not cancel_check():
                time.sleep(0.005)
            return frame + 10

        segment = TranslationSegment(
            start=0,
            end=4,
            overlays=[OverlayBox(0, 0, 1, 1, source_text="text")],
            repair_mode=LOCAL_REPAIR,
            removal_mask_mode=RECTANGLE_MASK,
        )
        task = ExportTask("ffmpeg", "source.mp4", "output.mp4", 1, 1, 4, [segment])
        with (
            patch.object(exporter.cv2, "VideoCapture", return_value=capture),
            patch.object(exporter.subprocess, "Popen", return_value=process),
            patch.object(exporter, "repair_frame", side_effect=repair_until_cancelled),
            patch.object(exporter.os, "cpu_count", return_value=4),
        ):
            thread = threading.Thread(target=lambda: result.append(
                task._run_frame_pipeline(["ffmpeg"], [segment], {}, 1, 4, 1, 1)
            ))
            thread.start()
            self.assertTrue(started.wait(3))
            task.cancel()
            thread.join(3)

        self.assertFalse(thread.is_alive())
        self.assertEqual(result[0][0], 130)
        self.assertEqual(process.stdin.data, b"")


if __name__ == "__main__":
    unittest.main()
