import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from manual_video_trans import ocr_removal
from manual_video_trans.models import OverlayBox, TranslationSegment
from manual_video_trans.ocr_removal import (
    OCRPreviewTask,
    TextRemovalScanTask,
    _boxes_from_ocr,
    _exclusions_at_time,
    _run_removal_ocr,
)


class FakeCapture:
    def __init__(self, frame):
        self.frame = frame
        self.index = 0
        self.last_index = 0

    def isOpened(self):
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FPS: 1,
            cv2.CAP_PROP_FRAME_COUNT: 2,
            cv2.CAP_PROP_FRAME_WIDTH: self.frame.shape[1],
            cv2.CAP_PROP_FRAME_HEIGHT: self.frame.shape[0],
            cv2.CAP_PROP_POS_MSEC: self.last_index * 1000,
            cv2.CAP_PROP_POS_FRAMES: self.index,
        }.get(prop, 0)

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_MSEC:
            self.index = round(value / 1000)
        elif prop == cv2.CAP_PROP_POS_FRAMES:
            self.index = round(value)
        return True

    def read(self):
        if self.index >= 2:
            return False, None
        self.last_index = self.index
        self.index += 1
        return True, self.frame.copy()

    def release(self):
        pass


class RemovalExclusionTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((100, 100, 3), 100, dtype=np.uint8)
        self.frame[:, 1::2] = 110
        self.frame[10:20, 10:20] = (255, 120, 230)
        self.exclusion = {"x": 0.1, "y": 0.1, "width": 0.1, "height": 0.1}

    def test_exclusion_time_range_is_half_open_and_zero_duration_is_inactive(self):
        active_region = {
            **self.exclusion,
            "start_time": 2.0,
            "end_time": 4.0,
        }
        zero_duration = {
            **self.exclusion,
            "start_time": 5.0,
            "end_time": 5.0,
        }

        self.assertEqual(_exclusions_at_time([active_region], 1.99), [])
        self.assertEqual(_exclusions_at_time([active_region], 2.0), [active_region])
        self.assertEqual(_exclusions_at_time([active_region], 3.99), [active_region])
        self.assertEqual(_exclusions_at_time([active_region], 4.0), [])
        self.assertEqual(_exclusions_at_time([zero_duration], 5.0), [])

    def test_ocr_masks_copy_and_preserves_original_frame(self):
        original = self.frame.copy()
        received = []

        def fake_ocr(frame, *_args, **_kwargs):
            received.append(frame.copy())
            return (["result"], 0), False

        with patch.object(
            ocr_removal,
            "_run_ocr",
            side_effect=fake_ocr,
        ):
            result, _ = _run_removal_ocr(self.frame, False, "", [self.exclusion])

        self.assertEqual(result, ["result"])
        self.assertTrue(np.all(received[0][10:20, 10:20] == 0))
        np.testing.assert_array_equal(received[0][:10], original[:10])
        np.testing.assert_array_equal(received[0][:, 20:], original[:, 20:])
        np.testing.assert_array_equal(self.frame, original)

    def test_ocr_without_exclusions_receives_original_frame(self):
        with patch.object(
            ocr_removal, "_run_ocr", return_value=((["result"], 0), False),
        ) as engine:
            _run_removal_ocr(self.frame, False, "", [])
        self.assertIs(engine.call_args.args[0], self.frame)
        self.assertTrue(engine.call_args.kwargs["return_word_box"])
        self.assertFalse(engine.call_args.kwargs["use_cls"])

    def test_enhanced_retry_ignores_excluded_pixels_in_statistics(self):
        received = []

        def fake_ocr(frame, *_args, **_kwargs):
            received.append(frame.copy())
            return (([] if len(received) == 1 else ["result"]), 0), False

        with patch.object(
            ocr_removal,
            "_run_ocr",
            side_effect=fake_ocr,
        ) as engine:
            result, _ = _run_removal_ocr(self.frame, False, "", [self.exclusion])
        self.assertEqual(result, ["result"])
        self.assertEqual(len(received), 2)
        for call in engine.call_args_list:
            self.assertFalse(call.kwargs["use_cls"])
        self.assertTrue(np.all(received[1][10:20, 10:20] == 0))
        self.assertGreater(int(received[1][:10].max()), int(received[1][:10].min()))

    def test_excluded_results_are_neither_processed_nor_displayed(self):
        inside = np.array([[10, 10], [20, 10], [20, 20], [10, 20]])
        outside = np.array([[40, 40], [52, 40], [52, 49], [40, 49]])
        frame = self.frame.copy()
        frame[40:49, 40:52] = 255
        frame[42:47, 43:45] = 100
        frame[42:47, 48:50] = 100
        diagnostics = []
        with patch.object(
            ocr_removal, "_passes_ocr_thresholds",
            wraps=ocr_removal._passes_ocr_thresholds,
        ) as quality:
            boxes = _boxes_from_ocr(
                frame, [[inside, "IGNORE", 0.9], [outside, "KEEP", 0.9]],
                [self.exclusion], 0, 1, ocr_diagnostics=diagnostics,
            )
        self.assertEqual([box.source_text for box in boxes], ["KEEP"])
        self.assertEqual([item["text"] for item in diagnostics], ["KEEP"])
        self.assertEqual(quality.call_count, 1)

    def test_scan_uses_each_segments_own_exclusions(self):
        second_exclusion = {"x": 0.7, "y": 0.7, "width": 0.1, "height": 0.1}
        segments = [
            TranslationSegment(0, 1, exclusions=[self.exclusion]),
            TranslationSegment(1, 2, exclusions=[second_exclusion]),
        ]
        received = []

        def fake_ocr(frame, *_args, **_kwargs):
            received.append(frame.copy())
            return (["invalid candidate"], 0), False

        with tempfile.TemporaryDirectory() as folder:
            task = TextRemovalScanTask(
                "source.mp4", segments, str(Path(folder) / "checkpoint.json"),
                sample_interval=1,
            )
            failures = []
            task.failed.connect(failures.append)
            with (
                patch.object(ocr_removal.cv2, "VideoCapture", return_value=FakeCapture(self.frame)),
                patch.object(ocr_removal, "_run_ocr", side_effect=fake_ocr),
            ):
                task.run()
            task.failed.disconnect(failures.append)

        self.assertEqual(failures, [])
        self.assertEqual(len(received), 2)
        self.assertTrue(np.all(received[0][10:20, 10:20] == 0))
        np.testing.assert_array_equal(received[0][70:80, 70:80], self.frame[70:80, 70:80])
        self.assertTrue(np.all(received[1][70:80, 70:80] == 0))
        np.testing.assert_array_equal(received[1][10:20, 10:20], self.frame[10:20, 10:20])

    def test_punctuation_change_does_not_force_an_extra_repair_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TextRemovalScanTask(
                "source.mp4",
                [TranslationSegment(0, 2)],
                str(Path(folder) / "checkpoint.json"),
                sample_interval=1,
                ocr_fallback_interval=0,
                repair_preview_enabled=True,
                repair_preview_interval_seconds=10,
            )
            previews = []
            failures = []
            task.preview_frame.connect(
                lambda _original, _boxes, repaired, timestamp, *_rest:
                    previews.append((timestamp, repaired is not None))
            )
            task.failed.connect(failures.append)
            boxes = [
                [OverlayBox(0.2, 0.2, 0.3, 0.1, source_text="ENGINE,")],
                [OverlayBox(0.2, 0.2, 0.3, 0.1, source_text="ENGINE")],
            ]
            with (
                patch.object(ocr_removal.cv2, "VideoCapture", return_value=FakeCapture(self.frame)),
                patch.object(ocr_removal, "_run_removal_ocr", return_value=([], False)),
                patch.object(ocr_removal, "_boxes_from_ocr", side_effect=boxes),
                patch.object(ocr_removal, "repair_frame", side_effect=lambda frame, *_a, **_k: frame),
            ):
                task.run()

        self.assertEqual(failures, [])
        self.assertEqual(previews, [(0.0, True), (1.0, False)])
        self.assertEqual(len(task.segments[0].overlays), 1)
        self.assertEqual(task.segments[0].overlays[0].source_text, "ENGINE,")

    def test_preview_masks_ocr_but_displays_original_image(self):
        segment = TranslationSegment(0, 1, exclusions=[self.exclusion])
        task = OCRPreviewTask(self.frame, 0, segment, False, "")
        results = []
        failures = []
        task.succeeded.connect(lambda *args: results.append(args))
        task.failed.connect(failures.append)
        received = []

        def fake_ocr(frame, *_args, **_kwargs):
            received.append(frame.copy())
            return (["invalid candidate"], 0), False

        with patch.object(ocr_removal, "_run_ocr", side_effect=fake_ocr):
            task.run()

        self.assertEqual(failures, [])
        self.assertEqual(len(results), 1)
        self.assertTrue(np.all(received[0][10:20, 10:20] == 0))
        original_image = results[0][0]
        self.assertEqual(original_image.pixelColor(15, 15).getRgb()[:3], (230, 120, 255))


if __name__ == "__main__":
    unittest.main()
