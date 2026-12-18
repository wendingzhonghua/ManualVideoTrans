import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from manual_video_trans import exporter
from manual_video_trans.background_repair import (
    LOCAL_REPAIR,
    RECTANGLE_MASK,
    SCENE_FRAME_REPAIR,
    TEXTBOX_FILL,
)
from manual_video_trans.exporter import ExportTask, find_ffmpeg
from manual_video_trans.models import OverlayBox, TranslationSegment


def _video_frames(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frames.append(frame)
    finally:
        capture.release()
    return frames


class ExportEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("MVT_EXPORT_TEST_CHILD") == "1":
            cls.app = QApplication.instance() or QApplication([])

    def test_serial_and_parallel_exports_match_with_audio_and_text(self):
        if os.environ.get("MVT_EXPORT_TEST_CHILD") != "1":
            env = os.environ.copy()
            env["MVT_EXPORT_TEST_CHILD"] = "1"
            result = subprocess.run(
                [
                    sys.executable, "-m", "unittest", "discover",
                    "-s", "tests", "-p", "test_export_end_to_end.py",
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            self.skipTest("FFmpeg is not available")

        with tempfile.TemporaryDirectory(prefix="mvt_export_test_") as folder:
            folder = Path(folder)
            source = folder / "source.mkv"
            subprocess.run(
                [
                    ffmpeg, "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=5:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                    "-c:v", "ffv1", "-c:a", "pcm_s16le", str(source),
                ],
                check=True, capture_output=True, timeout=30,
            )
            local_box = OverlayBox(
                0.1, 0.15, 0.3, 0.2, source_text="local",
                translated_text="hello", text_color=(255, 255, 255),
                repair_mode=LOCAL_REPAIR,
            )
            fill_box = OverlayBox(
                0.55, 0.15, 0.3, 0.2, source_text="fill",
                text_color=(255, 255, 255), repair_mode=TEXTBOX_FILL,
            )
            scene_box = OverlayBox(
                0.2, 0.5, 0.4, 0.2, source_text="scene",
                text_color=(255, 255, 255), repair_mode=SCENE_FRAME_REPAIR,
            )
            segments = [
                TranslationSegment(
                    0, 0.4, [local_box, fill_box],
                    removal_mask_mode=RECTANGLE_MASK,
                ),
                TranslationSegment(
                    0.4, 1, [scene_box], removal_mask_mode=RECTANGLE_MASK,
                ),
            ]
            outputs = []
            for cpus in (1, 4):
                output = folder / f"output-{cpus}.mp4"
                task = ExportTask(
                    ffmpeg, str(source), str(output), 128, 96, 1, segments,
                    precomputed_references={scene_box.overlay_id: []},
                )
                failures = []
                successes = []
                task.failed.connect(failures.append)
                task.succeeded.connect(successes.append)
                with patch.object(exporter.os, "cpu_count", return_value=cpus):
                    task.run()
                task.failed.disconnect(failures.append)
                task.succeeded.disconnect(successes.append)
                self.assertEqual(failures, [])
                self.assertEqual(successes, [str(output)])
                subprocess.run(
                    [ffmpeg, "-v", "error", "-i", str(output), "-map", "0:a:0",
                     "-f", "null", "-"],
                    check=True, capture_output=True, timeout=30,
                )
                outputs.append(_video_frames(output))
                del task

            self.assertEqual([len(frames) for frames in outputs], [5, 5])
            for serial, parallel in zip(*outputs):
                np.testing.assert_array_equal(serial, parallel)


if __name__ == "__main__":
    unittest.main()
