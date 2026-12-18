import base64
import os
import subprocess
import tempfile
import unittest
from types import MethodType, SimpleNamespace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtWidgets import QApplication

from manual_video_trans.background_repair import mask_from_saved_contours
from manual_video_trans.manual_repair import build_manual_repair_overlay
from manual_video_trans.models import OverlayBox
from manual_video_trans.exporter import find_ffmpeg
from manual_video_trans.subtitle import (
    SubtitleCue,
    SubtitleDocument,
    SubtitleExportTask,
)
from manual_video_trans.timeline import TimelineWidget
from manual_video_trans.workspaces import SubtitleMergePage


class ManualOverlayMergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_new_manual_box_is_kept_selected_and_added_to_timeline(self):
        page = SubtitleMergePage()
        page.duration = 10.0
        page._position = 3.0
        page.source_canvas.set_frame(QImage(320, 180, QImage.Format.Format_RGB32))
        page._cue_edit_dialog = MethodType(
            lambda _self, _cue, _title: SimpleNamespace(
                setWindowTitle=lambda _title: None,
                exec=lambda: 0,
            ),
            page,
        )

        page._manual_cue_region_selected(
            {"x": 0.2, "y": 0.3, "width": 0.4, "height": 0.2}
        )

        cue = page.document.cues[0]
        self.assertTrue(cue.manual_overlay)
        self.assertEqual(cue.source_box, (0.2, 0.3, 0.4, 0.2))
        self.assertEqual(page._selected_manual_overlay_id, cue.cue_id)
        self.assertEqual(page.source_canvas.selected_overlay_id, cue.cue_id)
        self.assertEqual(page.timeline.selected_time_range_ids, {cue.cue_id})
        self.assertEqual(page.timeline.time_ranges[0]["start"], cue.start)
        page.close()

    def test_time_range_drag_updates_selected_manual_cue(self):
        page = SubtitleMergePage()
        page.duration = 10.0
        cue = SubtitleCue(
            1.0,
            3.0,
            "label",
            manual_overlay=True,
            source_box=(0.1, 0.2, 0.3, 0.2),
        )
        page.document = SubtitleDocument(cues=[cue])
        page._selected_manual_overlay_id = cue.cue_id
        page._selected_manual_overlay_ids = {cue.cue_id}
        page._refresh_canvas()

        page._manual_time_range_changed((cue.cue_id,), 4.0, 6.0)

        self.assertEqual((cue.start, cue.end), (4.0, 6.0))
        self.assertTrue(page.undo_button.isEnabled())
        page.close()

    def test_time_ranges_overlap_on_original_segment_strip(self):
        page = SubtitleMergePage()
        timeline = page.timeline
        timeline.resize(320, timeline.height())
        timeline.set_state(10.0, 0.0, [])
        timeline.set_time_ranges(
            [
                {"id": "first", "start": 2.0, "end": 5.0},
                {"id": "second", "start": 3.0, "end": 6.0},
            ]
        )

        layout = timeline._time_range_layout()

        self.assertEqual(len(layout), 2)
        self.assertEqual(layout[0][1].top(), timeline.SEGMENT_BAR_TOP)
        self.assertEqual(layout[1][1].top(), timeline.SEGMENT_BAR_TOP)
        self.assertEqual(
            layout[0][1].height(),
            layout[1][1].height(),
        )
        self.assertLessEqual(
            timeline.height(),
            timeline.SEGMENT_BAR_TOP + timeline.SEGMENT_BAR_HEIGHT + 4,
        )
        page.close()

    def test_empty_range_strip_is_black_and_ranges_are_green(self):
        timeline = TimelineWidget()
        timeline.resize(320, 90)
        timeline.set_state(
            10.0,
            0.0,
            [SimpleNamespace(start=0.0, end=10.0)],
        )

        def strip_pixel(timestamp):
            image = QImage(
                timeline.size(),
                QImage.Format.Format_ARGB32,
            )
            image.fill(Qt.GlobalColor.transparent)
            timeline.render(image)
            x = round(timeline._time_to_x(timestamp))
            y = round(
                timeline.SEGMENT_BAR_TOP
                + timeline.SEGMENT_BAR_HEIGHT / 2
            )
            return image.pixelColor(x, y).name()

        timeline.set_time_ranges([])
        self.assertEqual(strip_pixel(3.0), "#000000")

        timeline.set_time_ranges(
            [{"id": "range", "start": 2.0, "end": 5.0}]
        )
        self.assertEqual(strip_pixel(3.0), "#35b779")
        timeline.close()

    def test_range_only_drags_after_endpoint_capture(self):
        timeline = TimelineWidget()
        timeline.resize(320, 90)
        timeline.set_state(10.0, 0.0, [])
        timeline.set_time_ranges(
            [{"id": "range", "start": 1.0, "end": 3.0}]
        )
        changed = []
        timeline.time_range_changed.connect(
            lambda identifiers, start, end: changed.append(
                (identifiers, start, end)
            )
        )

        range_rect = timeline._time_range_layout()[0][1]
        track_y = round(range_rect.center().y())
        body_x = round(timeline._time_to_x(2.0))
        start_x = round(timeline._time_to_x(1.0))
        moved_start_x = round(timeline._time_to_x(0.5))

        def track_pixel(timestamp):
            image = QImage(
                timeline.size(),
                QImage.Format.Format_ARGB32,
            )
            image.fill(Qt.GlobalColor.transparent)
            timeline.render(image)
            x = round(timeline._time_to_x(timestamp))
            y = round(
                timeline.SEGMENT_BAR_TOP
                + timeline.SEGMENT_BAR_HEIGHT / 2
            )
            return image.pixelColor(x, y).name()

        def mouse_event(event_type, x, y, button, buttons):
            position = QPointF(x, y)
            return QMouseEvent(
                event_type,
                position,
                position,
                button,
                buttons,
                Qt.KeyboardModifier.NoModifier,
            )

        timeline.mousePressEvent(
            mouse_event(
                QEvent.Type.MouseButtonPress,
                body_x,
                track_y,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
            )
        )
        self.assertFalse(timeline._range_drag_ids)
        self.assertEqual(timeline.selected_time_range_ids, {"range"})
        timeline.mouseReleaseEvent(
            mouse_event(
                QEvent.Type.MouseButtonRelease,
                body_x,
                track_y,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
            )
        )

        timeline.mousePressEvent(
            mouse_event(
                QEvent.Type.MouseButtonPress,
                start_x,
                track_y,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
            )
        )
        self.assertEqual(timeline._range_drag_ids, ("range",))
        timeline.mouseMoveEvent(
            mouse_event(
                QEvent.Type.MouseMove,
                moved_start_x,
                track_y,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
            )
        )
        self.assertEqual(track_pixel(0.75), "#f4b85a")
        timeline.mouseReleaseEvent(
            mouse_event(
                QEvent.Type.MouseButtonRelease,
                moved_start_x,
                track_y,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
            )
        )

        self.assertEqual(len(changed), 1)
        self.assertEqual(changed[0][0], ("range",))
        self.assertAlmostEqual(changed[0][1], 0.5)
        self.assertAlmostEqual(changed[0][2], 3.0)
        timeline.set_time_ranges(
            [{"id": "range", "start": 0.5, "end": 3.0}],
            {"range"},
        )
        self.assertEqual(track_pixel(0.75), "#f4b85a")
        timeline.close()

    def test_range_endpoints_have_white_rulers_and_snap_to_playhead(self):
        timeline = TimelineWidget()
        timeline.resize(320, 90)
        timeline.set_state(10.0, 3.0, [])
        timeline.set_time_ranges(
            [{"id": "range", "start": 1.0, "end": 4.0}],
            {"range"},
        )

        image = QImage(timeline.size(), QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        timeline.render(image)
        start_x = round(timeline._time_to_x(1.0))
        self.assertEqual(image.pixelColor(start_x, 50).name(), "#ffffff")

        previews = []
        timeline.time_range_preview.connect(
            lambda identifiers, start, end: previews.append(
                (identifiers, start, end)
            )
        )

        def mouse_event(event_type, x, y, button, buttons):
            position = QPointF(x, y)
            return QMouseEvent(
                event_type,
                position,
                position,
                button,
                buttons,
                Qt.KeyboardModifier.NoModifier,
            )

        track_y = round(
            timeline.SEGMENT_BAR_TOP + timeline.SEGMENT_BAR_HEIGHT / 2
        )
        timeline.mousePressEvent(
            mouse_event(
                QEvent.Type.MouseButtonPress,
                start_x,
                track_y,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
            )
        )
        timeline.mouseMoveEvent(
            mouse_event(
                QEvent.Type.MouseMove,
                round(timeline._time_to_x(5.0)),
                track_y,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
            )
        )
        self.assertEqual(previews[-1][0], ("range",))
        self.assertAlmostEqual(previews[-1][1], 3.0)
        self.assertAlmostEqual(previews[-1][2], 4.0)
        timeline.mouseReleaseEvent(
            mouse_event(
                QEvent.Type.MouseButtonRelease,
                round(timeline._time_to_x(5.0)),
                track_y,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
            )
        )

        timeline.set_time_ranges(
            [{"id": "range", "start": 3.0, "end": 4.0}],
            {"range"},
        )
        coincident_start_x = round(timeline._time_to_x(3.0))
        timeline.mousePressEvent(
            mouse_event(
                QEvent.Type.MouseButtonPress,
                coincident_start_x,
                track_y,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
            )
        )
        timeline.mouseMoveEvent(
            mouse_event(
                QEvent.Type.MouseMove,
                round(timeline._time_to_x(3.5)),
                track_y,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
            )
        )
        self.assertAlmostEqual(previews[-1][1], 3.5)
        self.assertAlmostEqual(previews[-1][2], 4.0)
        timeline.mouseMoveEvent(
            mouse_event(
                QEvent.Type.MouseMove,
                round(timeline._time_to_x(2.0)),
                track_y,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
            )
        )
        self.assertAlmostEqual(previews[-1][1], 3.0)
        self.assertAlmostEqual(previews[-1][2], 4.0)
        timeline.mouseReleaseEvent(
            mouse_event(
                QEvent.Type.MouseButtonRelease,
                round(timeline._time_to_x(2.0)),
                track_y,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
            )
        )
        timeline.close()

    def test_global_font_does_not_overwrite_independent_manual_font(self):
        cue = SubtitleCue(
            0.0,
            1.0,
            "label",
            font_name="Private Font",
            manual_overlay=True,
            uses_global_font_family=False,
        )
        document = SubtitleDocument(cues=[cue])

        document.set_global_font("Global Font")

        self.assertEqual(cue.font_name, "Private Font")

    def test_repair_seed_finds_matching_characters_across_box(self):
        frame = np.zeros((60, 120, 3), dtype=np.uint8)
        box = (0.1, 0.2, 0.8, 0.6)
        x0, y0, x1, y1 = 12, 12, 108, 48
        crop = frame[y0:y1, x0:x1]
        for x in (15, 42, 69):
            crop[8:29, x:x + 5] = 255
        seed = np.zeros(crop.shape[:2], dtype=np.uint8)
        seed[14:21, 16:19] = 255
        success, encoded = cv2.imencode(".png", seed)
        self.assertTrue(success)

        overlay = build_manual_repair_overlay(
            frame,
            "cue",
            box,
            base64.b64encode(encoded.tobytes()).decode("ascii"),
            2.0,
            5.0,
        )

        self.assertIsNotNone(overlay)
        assert overlay is not None
        mask = mask_from_saved_contours(
            (0, 0, frame.shape[1], frame.shape[0]),
            frame.shape[1],
            frame.shape[0],
            overlay.source_mask_contours,
        )
        for x in (15, 42, 69):
            self.assertGreater(
                int(mask[y0 + 15:y0 + 24, x0 + x:x0 + x + 5].sum()),
                0,
            )

    def test_z_export_repairs_video_frames_and_keeps_original_audio(self):
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            self.skipTest("FFmpeg is not available")

        with tempfile.TemporaryDirectory(prefix="mvt_manual_repair_") as folder:
            root = Path(folder)
            silent_path = root / "silent.mp4"
            source_path = root / "source.mp4"
            ass_path = root / "captions.ass"
            output_path = root / "repaired.mp4"
            writer = cv2.VideoWriter(
                str(silent_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                4.0,
                (64, 64),
            )
            self.assertTrue(writer.isOpened())
            for _ in range(4):
                frame = np.zeros((64, 64, 3), dtype=np.uint8)
                frame[20:30, 20:30] = 255
                writer.write(frame)
            writer.release()
            subprocess.run(
                [
                    ffmpeg,
                    "-v", "error", "-y",
                    "-i", str(silent_path),
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                    "-shortest", "-c:v", "copy", "-c:a", "aac",
                    str(source_path),
                ],
                check=True,
                capture_output=True,
                timeout=30,
            )
            ass_path.write_text(
                SubtitleDocument().to_ass(64, 64),
                encoding="utf-8",
            )
            repair = OverlayBox(
                x=0.3,
                y=0.3,
                width=0.15,
                height=0.15,
                manual_overlay=True,
                start_time=0.0,
                end_time=1.0,
                source_mask_contours=[
                    {
                        "is_hole": False,
                        "points": [
                            (20 / 64, 20 / 64),
                            (30 / 64, 20 / 64),
                            (30 / 64, 30 / 64),
                            (20 / 64, 30 / 64),
                        ],
                    }
                ],
            )
            task = SubtitleExportTask(
                ffmpeg,
                str(source_path),
                str(ass_path),
                str(output_path),
                "burn",
                repair_overlays=[repair],
            )
            succeeded = []
            failures = []
            task.succeeded.connect(succeeded.append)
            task.failed.connect(failures.append)
            task.run()

            self.assertEqual(failures, [])
            self.assertEqual(succeeded, [str(output_path)])
            result = cv2.VideoCapture(str(output_path))
            try:
                success, repaired_frame = result.read()
            finally:
                result.release()
            self.assertTrue(success)
            self.assertLess(float(repaired_frame[20:30, 20:30].mean()), 180.0)
            probe = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-i",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertIn("Audio:", probe.stderr)


if __name__ == "__main__":
    unittest.main()
