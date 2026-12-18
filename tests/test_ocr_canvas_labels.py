from copy import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QHBoxLayout,
    QWidget,
)

from manual_video_trans.background_repair import (
    CHARACTER_MODE,
    GLYPH_MASK,
    LOCAL_REPAIR,
    RECTANGLE_MASK,
    SCENE_FRAME_REPAIR,
    TEXTBOX_FILL,
    WORD_BLOCK_MODE,
)
from manual_video_trans.canvas import VideoCanvas
from manual_video_trans.app import MainWindow, _WorkspaceNavigation
from manual_video_trans.dialogs import RemovalBatchQueueDialog, SettingsDialog
from manual_video_trans.models import OverlayBox, TranslationSegment
from manual_video_trans.ocr_labels import (
    deduplicate_ocr_labels,
    format_ocr_metrics,
    paint_ocr_label,
    resolve_ocr_label_placements,
)
from manual_video_trans.subtitle import SubtitlePreviewCanvas
from manual_video_trans.ui_theme import DIALOG_STYLESHEET
from manual_video_trans.removal_batch import RemovalBatchQueue
from manual_video_trans.workspaces import DetectionCanvas, TextRemovalPage


class OcrCanvasLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_clear_frame_removes_the_previous_video_image(self):
        canvas = VideoCanvas()
        frame = QImage(32, 18, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)

        canvas.set_frame(QImage())
        self.assertFalse(canvas.image.isNull())

        canvas.clear_frame()
        self.assertTrue(canvas.image.isNull())
        self.assertTrue(canvas._processed_image.isNull())
        self.assertIsNone(canvas._frame_bgr)
        self.assertIsNone(canvas._processed_key)

    def test_file_dialog_theme_highlights_active_and_inactive_selection(self):
        self.assertIn("QFileDialog QTreeView::item:selected", DIALOG_STYLESHEET)
        self.assertIn(
            "QFileDialog QListView::item:selected:!active",
            DIALOG_STYLESHEET,
        )
        self.assertIn(
            "QAbstractItemView::item:selected",
            DIALOG_STYLESHEET,
        )

    def test_detection_and_subtitle_canvases_clear_their_frames(self):
        frame = QImage(32, 18, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        detection_canvas = DetectionCanvas()
        detection_canvas.set_frame(frame)
        detection_canvas.set_ocr_diagnostics([{"text": "old"}])
        detection_canvas.clear_frame()
        self.assertTrue(detection_canvas.frame.isNull())
        self.assertEqual(detection_canvas.ocr_diagnostics, [])

        subtitle_canvas = SubtitlePreviewCanvas()
        subtitle_canvas.set_frame(frame)
        subtitle_canvas.selected_id = "old-cue"
        subtitle_canvas.clear_frame()
        self.assertTrue(subtitle_canvas.frame.isNull())
        self.assertEqual(subtitle_canvas.selected_id, "")

    def test_player_clear_resets_canvases_in_all_workspaces(self):
        canvases = [
            VideoCanvas(),
            VideoCanvas(),
            DetectionCanvas(),
            DetectionCanvas(),
            DetectionCanvas(),
            SubtitlePreviewCanvas(),
        ]
        frame = QImage(32, 18, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        for canvas in canvases:
            canvas.set_frame(frame)

        window = SimpleNamespace(
            source_canvas=canvases[0],
            preview_canvas=canvases[1],
            removal_page=SimpleNamespace(
                source_canvas=canvases[2],
                result_canvas=canvases[3],
            ),
            subtitle_page=SimpleNamespace(
                source_canvas=canvases[4],
                canvas=canvases[5],
            ),
        )
        MainWindow._clear_player_canvases(window)

        self.assertTrue(
            all(
                canvas.image.isNull()
                if isinstance(canvas, VideoCanvas)
                else canvas.frame.isNull()
                for canvas in canvases
            )
        )

    def test_workspace_navigation_lock_keeps_page_enabled(self):
        navigation = _WorkspaceNavigation()
        page = QWidget()
        navigation.addTab(page, "文本识别去除")

        navigation.set_navigation_enabled(False)

        self.assertTrue(navigation.isEnabled())
        self.assertTrue(page.isEnabled())
        self.assertFalse(navigation._buttons[0].isEnabled())

        navigation.set_navigation_enabled(True)
        self.assertTrue(navigation._buttons[0].isEnabled())

    def test_manual_translation_canvas_renders_ocr_metrics(self):
        frame = QImage(400, 200, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas = VideoCanvas()
        canvas.resize(400, 200)
        canvas.set_frame(frame)
        box = OverlayBox(
            x=0.25,
            y=0.4,
            width=0.25,
            height=0.15,
            source_text="CARinfo3D.COM",
            translated_text="",
            text_color=(255, 255, 255),
            ocr_contrast=144.0,
            ocr_confidence_percent=97.0,
            ocr_text_height_px=49,
            ocr_contrast_passed=True,
            ocr_confidence_passed=True,
            ocr_height_passed=False,
        )
        canvas.set_ocr_labels([box])
        output = QImage(400, 200, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))

        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()

        green_pixels = 0
        red_pixels = 0
        for y in range(output.height()):
            for x in range(output.width()):
                color = output.pixelColor(x, y)
                if (
                    color.green() > color.red() * 1.25
                    and color.green() > color.blue()
                ):
                    green_pixels += 1
                if (
                    color.red() > color.green() * 1.25
                    and color.red() > color.blue() * 1.15
                ):
                    red_pixels += 1

        self.assertGreater(green_pixels, 5)
        self.assertGreater(red_pixels, 2)

        duplicate = copy(box)
        duplicate.overlay_id = "duplicate"
        duplicate_canvas = VideoCanvas()
        duplicate_canvas.resize(400, 200)
        duplicate_canvas.set_frame(frame)
        duplicate_canvas.set_ocr_labels([box, duplicate])
        duplicate_output = QImage(400, 200, QImage.Format.Format_ARGB32)
        duplicate_output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(duplicate_output)
        duplicate_canvas.render(painter, QPoint())
        painter.end()
        self.assertEqual(
            output.pixelColor(100, 60),
            duplicate_output.pixelColor(100, 60),
        )

        previous_signature = canvas._ocr_label_signature
        box.ocr_confidence_percent = 96.0
        canvas.set_ocr_labels([box])
        self.assertNotEqual(canvas._ocr_label_signature, previous_signature)

    def test_ocr_label_source_text_uses_detected_text_color(self):
        output = QImage(220, 60, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        paint_ocr_label(
            painter,
            QRectF(0, 0, 220, 60),
            QRectF(10, 34, 180, 18),
            "TEXT",
            source_color=(255, 0, 0),
        )
        painter.end()

        red_text_pixels = 0
        for y in range(0, 34):
            for x in range(0, 80):
                color = output.pixelColor(x, y)
                if color.red() > 150 and color.green() < 80 and color.blue() < 80:
                    red_text_pixels += 1
        self.assertGreater(red_text_pixels, 0)

    def test_text_mask_toggle_draws_saved_contour_in_detected_color(self):
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        canvas.set_ocr_diagnostics(
            [
                {
                    "text": "TEXT",
                    "pixel_rect": [80, 45, 240, 135],
                    "expanded_pixel_rect": [70, 35, 250, 145],
                    "contrast": 100.0,
                    "confidence_percent": 95.0,
                    "text_height_px": 20,
                    "contrast_passed": True,
                    "confidence_passed": True,
                    "height_passed": True,
                    "thresholds_passed": True,
                    "text_color": [255, 0, 0],
                    "mask_pixel_count": 100,
                    "mask_contours": [
                        {
                            "is_hole": False,
                            "points": [
                                (0.25, 0.25),
                                (0.75, 0.25),
                                (0.75, 0.75),
                                (0.25, 0.75),
                            ],
                        }
                    ],
                }
            ]
        )
        canvas.set_overlay_visibility(text_mask=True)

        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()
        masked_pixel = output.pixelColor(160, 90)
        self.assertGreater(masked_pixel.red(), masked_pixel.green() + 50)

        canvas.set_overlay_visibility(recognition_results=False)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()
        masked_pixel_without_boxes = output.pixelColor(160, 90)
        self.assertGreater(
            masked_pixel_without_boxes.red(),
            masked_pixel_without_boxes.green() + 50,
        )

        canvas.set_overlay_visibility(text_mask=False)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()
        self.assertEqual(output.pixelColor(160, 90), QColor("#202020"))

    def test_text_mask_uses_solid_fallback_when_contours_are_unavailable(self):
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        canvas.set_ocr_diagnostics(
            [
                {
                    "pixel_rect": [40, 40, 80, 80],
                    "text_color": [0, 0, 255],
                    "mask_pixel_count": 100,
                    "mask_contours": [],
                }
            ]
        )
        canvas.set_overlay_visibility(text_mask=True)

        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()

        filled_pixel = output.pixelColor(60, 60)
        self.assertGreater(filled_pixel.blue(), filled_pixel.red())

    def test_difference_threshold_contour_shows_without_a_final_mask(self):
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        canvas.set_ocr_diagnostics(
            [
                {
                    "pixel_rect": [64, 36, 256, 144],
                    "expanded_pixel_rect": [64, 36, 256, 144],
                    "contrast": 0.0,
                    "confidence_percent": 90.0,
                    "text_height_px": 20,
                    "text_color": [255, 255, 255],
                    "mask_pixel_count": 0,
                    "mask_contours": [],
                    "color_difference_contours": [
                        {
                            "points": [
                                (0.2, 0.2),
                                (0.8, 0.2),
                                (0.8, 0.8),
                                (0.2, 0.8),
                            ]
                        }
                    ],
                }
            ]
        )
        canvas.set_overlay_visibility(
            recognition_results=False,
            text_mask=True,
        )

        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()
        yellow_pixels = sum(
            1
            for y in range(output.height())
            for x in range(output.width())
            if (
                output.pixelColor(x, y).red() > 200
                and output.pixelColor(x, y).green() > 200
                and output.pixelColor(x, y).blue() < 80
            )
        )
        self.assertGreater(yellow_pixels, 0)

        canvas.set_overlay_visibility(text_mask=False)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()
        self.assertEqual(
            output.pixelColor(64, 36),
            QColor("#202020"),
        )

    def test_final_mask_contour_is_painted_over_difference_contour(self):
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        inner_contour = {
            "is_hole": False,
            "points": [
                (0.4, 0.4),
                (0.6, 0.4),
                (0.6, 0.6),
                (0.4, 0.6),
            ],
        }
        canvas.set_ocr_diagnostics(
            [
                {
                    "pixel_rect": [120, 60, 200, 120],
                    "text_color": [255, 255, 255],
                    "mask_pixel_count": 100,
                    "mask_contours": [inner_contour],
                    "color_difference_contours": [
                        {
                            "points": [
                                (0.2, 0.2),
                                (0.8, 0.2),
                                (0.8, 0.8),
                                (0.2, 0.8),
                            ]
                        },
                        inner_contour,
                    ],
                }
            ]
        )
        canvas.set_overlay_visibility(
            recognition_results=False,
            text_mask=True,
        )

        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()

        yellow_pixels = 0
        cyan_pixels = 0
        for y in range(68, 77):
            for x in range(124, 133):
                color = output.pixelColor(x, y)
                yellow_pixels += (
                    color.red() > 200
                    and color.green() > 200
                    and color.blue() < 80
                )
                cyan_pixels += (
                    color.red() < 80
                    and color.green() > 150
                    and color.blue() > 150
                )
        self.assertEqual(yellow_pixels, 0)
        self.assertGreater(cyan_pixels, 0)
        self.assertGreater(
            sum(
                1
                for y in range(output.height())
                for x in range(output.width())
                if (
                    output.pixelColor(x, y).red() > 200
                    and output.pixelColor(x, y).green() > 200
                    and output.pixelColor(x, y).blue() < 80
                )
            ),
            0,
        )

    def test_repair_expansion_settings_are_side_by_side(self):
        settings = SimpleNamespace(
            value=lambda _key, default=None: default,
            secret=lambda _name: "",
            path=Path("settings.json"),
        )
        with patch("manual_video_trans.dialogs.get_secret", return_value=""):
            dialog = SettingsDialog(settings)

        self.assertEqual(
            dialog.tabs.tabText(dialog.tabs.currentIndex()),
            "文字处理参数",
        )
        layout = dialog.repair_expansion_controls.layout()
        self.assertIsInstance(layout, QHBoxLayout)
        self.assertEqual(layout.count(), 4)
        self.assertEqual(layout.itemAt(0).widget().text(), "修复区域外扩像素")
        self.assertIs(
            layout.itemAt(1).widget(),
            dialog.repair_expansion_pixels,
        )
        self.assertEqual(layout.itemAt(2).widget().text(), "原始识别框外扩")
        self.assertIs(
            layout.itemAt(3).widget(),
            dialog.ocr_box_expansion_percent,
        )
        self.assertEqual(
            dialog.repair_settings_form.itemAt(
                0,
                dialog.repair_settings_form.ItemRole.LabelRole,
            )
            .widget()
            .text(),
            "前景筛选",
        )
        self.assertIs(
            dialog.repair_settings_form.itemAt(
                0,
                dialog.repair_settings_form.ItemRole.FieldRole,
            ).widget(),
            dialog.ocr_foreground_controls,
        )
        self.assertEqual(dialog.ocr_foreground_difference.value(), 42.0)
        self.assertEqual(dialog.ocr_foreground_cluster_radius.value(), 20.0)
        self.assertEqual(
            dialog.ocr_mask_growth_adjacent_difference.value(),
            80.0,
        )
        self.assertEqual(
            dialog.ocr_mask_growth_text_difference.value(),
            80.0,
        )
        self.assertEqual(
            dialog.repair_settings_form.itemAt(
                1,
                dialog.repair_settings_form.ItemRole.LabelRole,
            )
            .widget()
            .text(),
            "Mask 扩散结束条件",
        )
        self.assertIs(
            dialog.repair_settings_form.itemAt(
                1,
                dialog.repair_settings_form.ItemRole.FieldRole,
            ).widget(),
            dialog.ocr_mask_growth_controls,
        )
        self.assertGreater(
            dialog.ocr_foreground_controls.layout().indexOf(
                dialog.ocr_foreground_cluster_radius
            ),
            dialog.ocr_foreground_controls.layout().indexOf(
                dialog.ocr_foreground_difference
            ),
        )
        dialog.close()

    def test_metric_values_use_half_up_rounding_and_compact_units(self):
        self.assertEqual(
            format_ocr_metrics(144.5, 97.5, 49.5, True, False, True),
            (("145", True), ("98%", False), ("50", True)),
        )

    def test_unmeasured_contrast_is_not_shown_as_a_number(self):
        self.assertEqual(
            format_ocr_metrics(None, 97, 49, True, True, True),
            (("未测", False), ("97%", True), ("49", True)),
        )

    def test_canvas_draws_diagnostic_with_missing_contrast(self):
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        canvas.set_ocr_diagnostics([{
            "text": "TEXT",
            "pixel_rect": [40, 40, 160, 80],
            "expanded_pixel_rect": [35, 35, 165, 85],
            "mask_available": True,
            "contrast": None,
            "confidence_percent": 97,
            "text_height_px": 40,
        }])
        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        painter = QPainter(output)
        with patch.object(DetectionCanvas, "_paint_ocr_label") as paint_label:
            canvas.render(painter, QPoint())
        painter.end()
        self.assertEqual(paint_label.call_count, 1)
        self.assertEqual(paint_label.call_args.args[4][0], ("未测", False))

    def test_metric_values_append_heartbeat_after_text_height(self):
        self.assertEqual(
            format_ocr_metrics(
                144,
                97,
                49,
                True,
                True,
                True,
                heartbeat=12,
            ),
            (("144", True), ("97%", True), ("49", True), ("12", True)),
        )

    def test_close_vertical_boxes_place_labels_above_and_below(self):
        placements = resolve_ocr_label_placements(
            QRectF(0, 0, 300, 200),
            [
                QRectF(40, 80, 120, 10),
                QRectF(40, 92, 120, 10),
            ],
        )

        self.assertEqual(placements, ["above", "below"])

    def test_text_removal_page_exposes_independent_overlay_toggles(self):
        page = TextRemovalPage()

        self.assertFalse(hasattr(page, "status_label"))
        self.assertEqual(
            [
                page.recognition_results_checkbox.text(),
                page.image_changes_checkbox.text(),
                page.key_difference_blocks_checkbox.text(),
            ],
            ["识别结果", "图像变化", "关键差异块"],
        )
        self.assertTrue(page.recognition_results_checkbox.isChecked())
        self.assertTrue(page.image_changes_checkbox.isChecked())
        self.assertTrue(page.key_difference_blocks_checkbox.isChecked())

        page.recognition_results_checkbox.setChecked(False)
        page.image_changes_checkbox.setChecked(False)
        page.key_difference_blocks_checkbox.setChecked(False)
        self.assertFalse(page.source_canvas.show_recognition_results)
        self.assertFalse(page.source_canvas.show_image_changes)
        self.assertFalse(page.source_canvas.show_key_differences)

        page.video_path = "sample.mp4"
        page.duration = 10.0
        page.segments = [TranslationSegment(start=0.0, end=10.0)]
        page.timeline.set_state(page.duration, 0.0, page.segments)
        page._refresh_segments()
        status_messages = []
        page.status_changed.connect(status_messages.append)
        page._add_segment()

        self.assertEqual(
            status_messages[-1],
            "请将时间标尺停在当前分段内部，再添加分段。",
        )

    def test_removal_processing_preferences_apply_to_new_videos(self):
        page = TextRemovalPage()
        page.set_default_processing_options(CHARACTER_MODE, TEXTBOX_FILL)
        page.set_video("sample.mp4", 10.0)

        self.assertEqual(page.mask_combo.currentData(), CHARACTER_MODE)
        self.assertEqual(page.fill_combo.currentData(), TEXTBOX_FILL)
        self.assertEqual(
            page.segments[0].text_processing_mode,
            CHARACTER_MODE,
        )
        self.assertEqual(page.segments[0].repair_mode, TEXTBOX_FILL)

    def test_removal_start_option_is_included_in_process_request(self):
        page = TextRemovalPage()
        page.set_video("sample.mp4", 10.0)
        page.timeline.set_state(page.duration, 6.25, page.segments)
        page.start_from_beginning_checkbox.setChecked(True)
        requests = []
        page.process_requested.connect(
            lambda *arguments: requests.append(arguments)
        )

        page._request_process()

        self.assertEqual(len(requests), 1)
        self.assertTrue(requests[0][1])
        self.assertEqual(requests[0][2], 6.25)
        self.assertEqual(len(requests[0][0]), 1)

    def test_removal_processing_uses_clicked_timeline_position(self):
        start_scan = Mock()
        host = SimpleNamespace(
            _removal_batch=SimpleNamespace(pending_paths=[]),
            removal_page=SimpleNamespace(
                timeline=SimpleNamespace(position=0.0)
            ),
            _start_removal_scan=start_scan,
        )

        MainWindow._start_removal_processing(
            host,
            [],
            False,
            6.25,
        )

        start_scan.assert_called_once_with([], start_time=6.25)

    def test_removal_batch_first_video_uses_playhead_when_preview_matches(self):
        video = Path("first.mp4").resolve()
        start_batch = Mock()
        host = SimpleNamespace(
            _removal_batch=SimpleNamespace(
                pending_paths=[str(video)],
                current_path=str(video),
            ),
            removal_page=SimpleNamespace(
                timeline=SimpleNamespace(position=6.25)
            ),
            _workspace_video_paths={"removal": str(video)},
            _active_video_path=str(video),
            _removal_batch_start_request=None,
            _start_removal_batch=start_batch,
        )

        MainWindow._start_removal_processing(
            host,
            [],
            False,
            6.25,
        )

        self.assertEqual(
            host._removal_batch_start_request,
            (str(video), 6.25),
        )
        start_batch.assert_called_once_with()

    def test_removal_batch_does_not_apply_preview_position_to_other_video(self):
        queued_video = Path("queued.mp4").resolve()
        preview_video = Path("preview.mp4").resolve()
        host = SimpleNamespace(
            _removal_batch=SimpleNamespace(
                pending_paths=[str(queued_video)],
                current_path=str(queued_video),
            ),
            removal_page=SimpleNamespace(
                timeline=SimpleNamespace(position=6.25)
            ),
            _workspace_video_paths={"removal": str(preview_video)},
            _active_video_path=str(preview_video),
            _removal_batch_start_request=None,
            _start_removal_batch=Mock(),
        )

        MainWindow._start_removal_processing(
            host,
            [],
            False,
            6.25,
        )

        self.assertIsNone(host._removal_batch_start_request)

    def test_batch_scan_consumes_matching_initial_start_once(self):
        video = Path("first.mp4").resolve()
        start_scan = Mock()
        host = SimpleNamespace(
            _removal_batch=SimpleNamespace(
                active=True,
                cancel_requested=False,
                current_path=str(video),
                completed_count=0,
                total_count=1,
            ),
            duration_seconds=10.0,
            _active_removal_scan=None,
            _active_removal_export=None,
            _workspace_video_paths={"removal": str(video)},
            _active_video_path=str(video),
            _removal_batch_start_request=(str(video), 6.25),
            removal_page=SimpleNamespace(segments=[]),
            statusBar=lambda: SimpleNamespace(showMessage=Mock()),
            _start_removal_scan=start_scan,
        )

        MainWindow._try_start_removal_batch_video(host)

        start_scan.assert_called_once_with([], start_time=6.25)
        self.assertIsNone(host._removal_batch_start_request)

    def test_batch_scan_does_not_reuse_first_video_start_for_next_video(self):
        first_video = Path("first.mp4").resolve()
        next_video = Path("next.mp4").resolve()
        start_scan = Mock()
        host = SimpleNamespace(
            _removal_batch=SimpleNamespace(
                active=True,
                cancel_requested=False,
                current_path=str(next_video),
                completed_count=1,
                total_count=2,
            ),
            duration_seconds=10.0,
            _active_removal_scan=None,
            _active_removal_export=None,
            _workspace_video_paths={"removal": str(next_video)},
            _active_video_path=str(next_video),
            _removal_batch_start_request=(str(first_video), 6.25),
            removal_page=SimpleNamespace(segments=[]),
            statusBar=lambda: SimpleNamespace(showMessage=Mock()),
            _start_removal_scan=start_scan,
        )

        MainWindow._try_start_removal_batch_video(host)

        start_scan.assert_called_once_with([], start_time=None)
        self.assertIsNone(host._removal_batch_start_request)

    def test_stale_player_position_does_not_reset_clicked_scan_start(self):
        page = TextRemovalPage()
        page.set_video("sample.mp4", 10.0)
        requests = []
        page.process_requested.connect(
            lambda *arguments: requests.append(arguments)
        )

        page.timeline.seek_finished.emit(6.25)
        page.set_position(0.0)
        page._request_process()

        self.assertEqual(page.timeline.position, 6.25)
        self.assertEqual(len(requests), 1)
        self.assertFalse(requests[0][1])
        self.assertEqual(requests[0][2], 6.25)

    def test_text_removal_batch_keeps_operation_controls_available(self):
        page = TextRemovalPage()
        page.set_video("sample.mp4", 10.0)
        page.set_batch_queue(
            ["first.mp4", "second.mp4"],
            active=True,
            completed_count=0,
            total_count=2,
        )

        self.assertEqual(page.batch_queue_button.text(), "查看队列 (2)")
        self.assertTrue(page.batch_queue_button.isEnabled())
        self.assertFalse(page.batch_queue_button.isHidden())
        self.assertEqual(page.process_button.text(), "批量处理中 1/2")
        self.assertTrue(page.interrupt_resume_button.isEnabled())
        self.assertTrue(page.cancel_button.isEnabled())
        self.assertFalse(page.open_video_button.isEnabled())
        self.assertFalse(page.mask_combo.isEnabled())
        self.assertFalse(page.process_button.isEnabled())

        page.set_batch_queue([], active=False)
        self.assertTrue(page.open_video_button.isEnabled())
        self.assertTrue(page.mask_combo.isEnabled())
        self.assertTrue(page.batch_queue_button.isHidden())
        self.assertEqual(page.process_button.text(), "开始处理")

        page.set_batch_queue(["first.mp4"], active=False)
        self.assertTrue(page.batch_queue_button.isHidden())
        self.assertFalse(page.batch_queue_button.isEnabled())
        self.assertEqual(page.process_button.text(), "开始处理")

        page.set_batch_queue(
            ["first.mp4", "second.mp4"],
            active=False,
        )
        self.assertFalse(page.batch_queue_button.isHidden())
        self.assertTrue(page.batch_queue_button.isEnabled())
        self.assertEqual(page.process_button.text(), "处理队列 (2)")

    def test_active_batch_controls_dispatch_mouse_clicks(self):
        page = TextRemovalPage()
        page.show()
        page.set_video("sample.mp4", 10.0)
        page.set_batch_queue(
            ["first.mp4", "second.mp4"],
            active=True,
            completed_count=0,
            total_count=2,
        )
        self.app.processEvents()

        clicked = {"queue": 0, "interrupt": 0, "cancel": 0}
        page.batch_queue_requested.connect(
            lambda: clicked.__setitem__("queue", clicked["queue"] + 1)
        )
        page.interrupt_resume_requested.connect(
            lambda: clicked.__setitem__("interrupt", clicked["interrupt"] + 1)
        )
        page.cancel_requested.connect(
            lambda: clicked.__setitem__("cancel", clicked["cancel"] + 1)
        )
        for button in (
            page.batch_queue_button,
            page.interrupt_resume_button,
            page.cancel_button,
        ):
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            self.app.processEvents()

        self.assertEqual(
            clicked,
            {"queue": 1, "interrupt": 1, "cancel": 1},
        )
        page.close()

    def test_removal_action_buttons_keep_positions_across_batch_states(self):
        page = TextRemovalPage()
        page.resize(1500, 800)
        page.set_video("sample.mp4", 10.0)
        page.set_batch_queue(
            ["first.mp4", "second.mp4"],
            active=True,
            completed_count=0,
            total_count=2,
        )
        page.show()
        self.app.processEvents()

        buttons = (
            page.process_button,
            page.cancel_button,
            page.interrupt_resume_button,
        )
        initial_positions = [button.geometry().topLeft() for button in buttons]
        initial_sizes = [button.size() for button in buttons]

        page.set_batch_queue(
            ["first.mp4", "second.mp4"],
            active=False,
            paused=True,
            completed_count=0,
            total_count=2,
        )
        page.set_processing(False, resumable=True)
        self.app.processEvents()

        self.assertEqual(
            [button.geometry().topLeft() for button in buttons],
            initial_positions,
        )
        self.assertEqual(
            [button.size() for button in buttons],
            initial_sizes,
        )
        self.assertEqual(page.interrupt_resume_button.text(), "继续处理")
        page.close()

    def test_space_interrupt_shortcut_preserves_text_entry(self):
        page = TextRemovalPage()
        page.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        page.resize(1200, 700)
        page.set_batch_queue(
            ["first.mp4", "second.mp4"],
            active=True,
            completed_count=0,
            total_count=2,
        )
        page.show()
        self.app.processEvents()

        interrupted = []
        page.interrupt_resume_requested.connect(
            lambda: interrupted.append(True)
        )
        page.setFocus()
        self.app.processEvents()
        QTest.keyClick(page, Qt.Key.Key_Space)
        self.assertEqual(interrupted, [True])

        interrupted.clear()
        text_input = QLineEdit(page)
        text_input.show()
        text_input.setFocus()
        self.app.processEvents()
        QTest.keyClick(text_input, Qt.Key.Key_Space)
        self.assertEqual(text_input.text(), " ")
        self.assertEqual(interrupted, [])
        page.close()

    def test_removal_queue_dialog_emits_path_for_individual_removal(self):
        dialog = RemovalBatchQueueDialog(
            ["C:/videos/first.mp4", "C:/videos/second.mp4"]
        )
        removed = []
        dialog.removal_requested.connect(removed.append)

        buttons = dialog.findChildren(QPushButton)
        remove_button = next(button for button in buttons if button.text() == "移除")
        QTest.mouseClick(remove_button, Qt.MouseButton.LeftButton)

        self.assertEqual(removed, ["C:/videos/first.mp4"])
        dialog.close()

    def test_active_queue_only_locks_the_video_currently_being_processed(self):
        dialog = RemovalBatchQueueDialog(
            ["C:/videos/first.mp4", "C:/videos/second.mp4"],
            active_path="C:/videos/first.mp4",
        )
        remove_buttons = [
            button
            for button in dialog.findChildren(QPushButton)
            if button.text() == "移除"
        ]

        self.assertEqual(len(remove_buttons), 2)
        self.assertFalse(remove_buttons[0].isEnabled())
        self.assertTrue(remove_buttons[1].isEnabled())
        dialog.close()

    def test_paused_current_item_requires_explicit_abandon_action(self):
        dialog = RemovalBatchQueueDialog(
            ["C:/videos/first.mp4", "C:/videos/second.mp4"],
            active_path="C:/videos/first.mp4",
            paused=True,
        )
        remove_buttons = [
            button
            for button in dialog.findChildren(QPushButton)
            if button.text() == "放弃并移除"
        ]

        self.assertEqual(len(remove_buttons), 1)
        self.assertTrue(remove_buttons[0].isEnabled())
        self.assertTrue(
            any(
                "移除会放弃已保存进度" in label.text()
                for label in dialog.findChildren(QLabel)
            )
        )
        dialog.close()

    def test_removing_interrupted_current_item_deletes_its_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            first_path = Path(folder) / "first.mp4"
            second_path = Path(folder) / "second.mp4"
            checkpoint = Path(folder) / "first.checkpoint"
            first_path.touch()
            second_path.touch()
            checkpoint.write_text("partial progress", encoding="utf-8")

            queue = RemovalBatchQueue()
            queue.add([str(first_path), str(second_path)])
            queue.start()
            queue.pause()
            page = TextRemovalPage()
            page.set_video(str(first_path.resolve()), 0.0)
            window = SimpleNamespace(
                _removal_batch=queue,
                _workspace_video_paths={
                    "removal": str(first_path.resolve())
                },
                current_workspace="removal",
                removal_page=page,
                _removal_checkpoint_path=lambda _path: checkpoint,
                _delete_removal_checkpoint=lambda path: (
                    path.unlink(missing_ok=True),
                    True,
                )[1],
                _set_workspace_video=Mock(return_value=True),
                _sync_removal_batch_page=Mock(),
                statusBar=lambda: SimpleNamespace(
                    showMessage=lambda *_args: None
                ),
            )

            with patch(
                "manual_video_trans.app.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Yes,
            ):
                removed = MainWindow._remove_removal_batch_path(
                    window,
                    str(first_path.resolve()),
                )

        self.assertTrue(removed)
        self.assertFalse(checkpoint.exists())
        self.assertTrue(queue.paused)
        self.assertEqual(queue.current_path, str(second_path.resolve()))
        window._set_workspace_video.assert_called_once_with(
            "removal",
            str(second_path.resolve()),
            format_checked=True,
        )

    def test_batch_import_reaches_video_preview_after_queue_refresh(self):
        with tempfile.TemporaryDirectory() as folder:
            video_path = Path(folder) / "sample.mp4"
            checkpoint = Path(folder) / "sample.checkpoint"
            video_path.touch()
            checkpoint.write_text("stale progress", encoding="utf-8")
            page = TextRemovalPage()
            page.set_processing(False, resumable=True)

            def load_preview(_mode, path, **_kwargs):
                page.set_video(path, 0.0)
                page.set_processing(
                    False,
                    resumable=checkpoint.is_file(),
                )
                return True

            tabs = QWidget()
            tabs.set_navigation_enabled = lambda _enabled: None
            window = SimpleNamespace(
                _workspace_video_paths={"removal": ""},
                _removal_batch=RemovalBatchQueue(),
                _dialog_start_directory=lambda *_args: "",
                _video_format_is_supported=lambda _path: True,
                _remember_dialog_directory=lambda *_args: None,
                _removal_checkpoint_path=lambda _path: checkpoint,
                _delete_removal_checkpoint=lambda path: (
                    path.unlink(missing_ok=True),
                    True,
                )[1],
                _sync_removal_batch_page=None,
                _update_workspace_toolbar=None,
                _update_workspace_history_controls=lambda: None,
                _update_close_video_buttons=lambda: None,
                _set_workspace_video=Mock(side_effect=load_preview),
                _translation_busy=False,
                current_workspace="removal",
                workspace_tabs=tabs,
                removal_page=page,
                findChild=lambda *_args: None,
                statusBar=lambda: SimpleNamespace(
                    showMessage=lambda *_args: None
                ),
            )
            window._update_workspace_toolbar = lambda: (
                MainWindow._update_workspace_toolbar(window)
            )
            window._sync_removal_batch_page = lambda: (
                MainWindow._sync_removal_batch_page(window)
            )

            with patch(
                "manual_video_trans.app.QFileDialog.getOpenFileNames",
                return_value=([str(video_path)], ""),
            ):
                MainWindow._open_workspace_video(window, "removal")

        window._set_workspace_video.assert_called_once_with(
            "removal",
            str(video_path.resolve()),
            format_checked=True,
        )
        self.assertFalse(checkpoint.exists())
        self.assertEqual(page.video_path, str(video_path.resolve()))
        self.assertFalse(page._resumable)
        self.assertTrue(page.process_button.isEnabled())
        self.assertEqual(page.process_button.text(), "开始处理")
        self.assertFalse(page.interrupt_resume_button.isEnabled())
        self.assertFalse(page.cancel_button.isEnabled())

    def test_text_removal_segments_follow_playhead_and_split_at_position(self):
        page = TextRemovalPage()
        page.video_path = "sample.mp4"
        page.duration = 30.0
        source_box = OverlayBox(
            x=0.2,
            y=0.2,
            width=0.2,
            height=0.1,
            source_text="TITLE",
            manual_overlay=True,
            start_time=2.0,
            end_time=20.0,
        )
        first_exclusion = {
            "x": 0.1,
            "y": 0.2,
            "width": 0.1,
            "height": 0.1,
            "overlay_id": source_box.overlay_id,
        }
        page.segments = [
            TranslationSegment(
                start=0.0,
                end=30.0,
                overlays=[source_box],
                repair_mode=SCENE_FRAME_REPAIR,
                removal_mask_mode=GLYPH_MASK,
                text_processing_mode=CHARACTER_MODE,
                exclusions=[first_exclusion],
            )
        ]
        page.timeline.set_state(page.duration, 0.0, page.segments)
        page._refresh_segments()

        self.assertFalse(hasattr(page, "segment_combo"))
        self.assertFalse(hasattr(page, "video_label"))
        self.assertEqual(page.add_segment_button.text(), "添加分段")
        self.assertEqual(page.delete_segment_button.text(), "删除分段")
        self.assertEqual(page.mask_combo.currentData(), CHARACTER_MODE)
        self.assertEqual(page.fill_combo.currentData(), SCENE_FRAME_REPAIR)
        self.assertEqual(page.source_canvas.exclusions, [first_exclusion])

        page.set_position(10.0)
        page._add_segment()

        self.assertEqual(
            [(segment.start, segment.end) for segment in page.segments],
            [(0.0, 10.0), (10.0, 30.0)],
        )
        self.assertTrue(page.delete_segment_button.isEnabled())
        left, right = page.segments
        self.assertEqual(left.text_processing_mode, CHARACTER_MODE)
        self.assertEqual(right.text_processing_mode, CHARACTER_MODE)
        self.assertEqual(left.repair_mode, SCENE_FRAME_REPAIR)
        self.assertEqual(right.repair_mode, SCENE_FRAME_REPAIR)
        self.assertEqual(left.exclusions, [first_exclusion])
        self.assertEqual(
            {
                key: value
                for key, value in right.exclusions[0].items()
                if key != "overlay_id"
            },
            {
                key: value
                for key, value in first_exclusion.items()
                if key != "overlay_id"
            },
        )
        self.assertIsNot(left.exclusions, right.exclusions)
        self.assertEqual(
            (left.overlays[0].start_time, left.overlays[0].end_time),
            (2.0, 10.0),
        )
        self.assertEqual(
            (right.overlays[0].start_time, right.overlays[0].end_time),
            (10.0, 20.0),
        )
        self.assertNotEqual(
            left.overlays[0].overlay_id,
            right.overlays[0].overlay_id,
        )
        self.assertEqual(
            right.exclusions[0]["overlay_id"],
            right.overlays[0].overlay_id,
        )

        page.mask_combo.setCurrentIndex(
            page.mask_combo.findData(WORD_BLOCK_MODE)
        )
        page.fill_combo.setCurrentIndex(page.fill_combo.findData(LOCAL_REPAIR))
        page.set_position(5.0)
        self.assertEqual(page.mask_combo.currentData(), CHARACTER_MODE)
        self.assertEqual(page.fill_combo.currentData(), SCENE_FRAME_REPAIR)
        self.assertEqual(page.source_canvas.exclusions, [first_exclusion])
        page.set_position(15.0)
        self.assertEqual(page.mask_combo.currentData(), WORD_BLOCK_MODE)
        self.assertEqual(page.fill_combo.currentData(), LOCAL_REPAIR)

    def test_deleting_segment_merges_into_previous_or_next(self):
        page = TextRemovalPage()
        page.video_path = "sample.mp4"
        page.duration = 30.0

        def reset_segments():
            page.segments = [
                TranslationSegment(
                    start=0.0,
                    end=10.0,
                    repair_mode=LOCAL_REPAIR,
                    removal_mask_mode=RECTANGLE_MASK,
                    text_processing_mode=WORD_BLOCK_MODE,
                    exclusions=[{"region": "first"}],
                ),
                TranslationSegment(
                    start=10.0,
                    end=20.0,
                    overlays=[
                        OverlayBox(
                            x=0.1,
                            y=0.1,
                            width=0.2,
                            height=0.1,
                            source_text="MIDDLE",
                        )
                    ],
                    repair_mode=SCENE_FRAME_REPAIR,
                    removal_mask_mode=GLYPH_MASK,
                    text_processing_mode=CHARACTER_MODE,
                    exclusions=[{"region": "middle"}],
                ),
                TranslationSegment(
                    start=20.0,
                    end=30.0,
                    repair_mode=TEXTBOX_FILL,
                    removal_mask_mode=RECTANGLE_MASK,
                    text_processing_mode=WORD_BLOCK_MODE,
                    exclusions=[{"region": "last"}],
                ),
            ]
            page.timeline.set_state(page.duration, 0.0, page.segments)
            page._refresh_segments()
            page.set_position(15.0)

        reset_segments()
        self.assertTrue(page._merge_segment(1, "previous"))
        self.assertEqual(
            [(segment.start, segment.end) for segment in page.segments],
            [(0.0, 20.0), (20.0, 30.0)],
        )
        self.assertEqual(page.timeline.position, 15.0)
        self.assertEqual(
            page.segments[0].text_processing_mode,
            WORD_BLOCK_MODE,
        )
        self.assertEqual(
            page.segments[0].repair_mode,
            LOCAL_REPAIR,
        )
        self.assertEqual(
            [item["region"] for item in page.segments[0].exclusions],
            ["first"],
        )
        self.assertEqual(len(page.segments[0].overlays), 1)

        reset_segments()
        self.assertTrue(page._merge_segment(1, "next"))
        self.assertEqual(
            [(segment.start, segment.end) for segment in page.segments],
            [(0.0, 10.0), (10.0, 30.0)],
        )
        self.assertEqual(page.timeline.position, 15.0)
        self.assertEqual(
            page.segments[1].text_processing_mode,
            WORD_BLOCK_MODE,
        )
        self.assertEqual(
            page.segments[1].repair_mode,
            TEXTBOX_FILL,
        )
        self.assertEqual(
            [item["region"] for item in page.segments[1].exclusions],
            ["last"],
        )
        self.assertEqual(len(page.segments[1].overlays), 1)
        self.assertTrue(page.delete_segment_button.isEnabled())
        self.assertTrue(page._merge_segment(0, "next"))
        self.assertFalse(page.delete_segment_button.isEnabled())
        self.assertFalse(page._merge_segment(0, "previous"))

    def test_recognition_results_toggle_hides_detection_overlay(self):
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        canvas.set_detections(
            [
                OverlayBox(
                    x=0.2,
                    y=0.2,
                    width=0.3,
                    height=0.2,
                    source_text="TEXT",
                )
            ]
        )
        output = QImage(320, 180, QImage.Format.Format_ARGB32)

        def render_canvas():
            output.fill(QColor(0, 0, 0, 0))
            painter = QPainter(output)
            canvas.render(painter, QPoint())
            painter.end()
            return sum(
                1
                for y in range(output.height())
                for x in range(output.width())
                if output.pixelColor(x, y) != QColor("#202020")
            )

        self.assertGreater(render_canvas(), 0)
        canvas.set_overlay_visibility(recognition_results=False)
        self.assertEqual(render_canvas(), 0)

    def test_text_mask_preview_shows_outward_soft_edge_without_shrinking_core(self):
        output = QImage(20, 20, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        DetectionCanvas._paint_text_mask(
            painter,
            QRectF(0, 0, 20, 20),
            (4.5, 4.5, 15.5, 15.5),
            [
                {
                    "points": [
                        (0.225, 0.225),
                        (0.775, 0.225),
                        (0.775, 0.775),
                        (0.225, 0.775),
                    ],
                }
            ],
            (255, 255, 255),
            20,
            20,
        )
        painter.end()

        outer_alpha = output.pixelColor(3, 10).alpha()
        self.assertGreater(outer_alpha, 0)
        self.assertLess(outer_alpha, 255)
        self.assertEqual(output.pixelColor(4, 10).alpha(), 255)
        self.assertEqual(output.pixelColor(1, 10).alpha(), 0)
        outline_pixel = output.pixelColor(4, 10)
        self.assertLess(outline_pixel.red(), 80)
        self.assertGreater(outline_pixel.green(), 220)
        self.assertEqual(outline_pixel.blue(), 255)
        self.assertEqual(outline_pixel.alpha(), 255)
        self.assertEqual(output.pixelColor(10, 10), QColor(255, 255, 255))

    def test_text_mask_outline_calculation_follows_preview_toggle(self):
        canvas = DetectionCanvas()
        canvas.resize(20, 20)
        frame = QImage(20, 20, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        canvas.set_ocr_diagnostics(
            [
                {
                    "pixel_rect": [4, 4, 16, 16],
                    "mask_pixel_count": 100,
                    "text_color": [255, 255, 255],
                    "mask_contours": [
                        {
                            "points": [
                                (0.2, 0.2),
                                (0.8, 0.2),
                                (0.8, 0.8),
                                (0.2, 0.8),
                            ],
                        }
                    ],
                }
            ]
        )

        def render():
            output = QImage(20, 20, QImage.Format.Format_ARGB32)
            output.fill(QColor(0, 0, 0, 0))
            painter = QPainter(output)
            canvas.render(painter, QPoint())
            painter.end()

        canvas.set_overlay_visibility(text_mask=False)
        with patch(
            "manual_video_trans.workspaces.cv2.findContours",
            return_value=([], None),
        ) as find_contours:
            render()
            find_contours.assert_not_called()

        canvas.set_overlay_visibility(text_mask=True)
        with patch(
            "manual_video_trans.workspaces.cv2.findContours",
            return_value=([], None),
        ) as find_contours:
            render()
            find_contours.assert_called_once()

    def test_rejected_diagnostics_do_not_duplicate_active_ocr_boxes(self):
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        canvas.set_detections(
            [
                OverlayBox(
                    x=0.2,
                    y=0.2,
                    width=0.3,
                    height=0.2,
                    source_text="CAR ENGINE",
                    source_x=0.6,
                    source_y=0.6,
                )
            ]
        )
        base_diagnostic = {
            "contrast": 20.0,
            "confidence_percent": 98.0,
            "text_height_px": 36,
            "contrast_passed": False,
            "confidence_passed": True,
            "height_passed": True,
            "thresholds_passed": False,
            "accepted": False,
        }
        canvas.set_ocr_diagnostics(
            [
                {
                    **base_diagnostic,
                    "text": "CARENGINE",
                    "pixel_rect": [65, 37, 159, 71],
                },
                {
                    **base_diagnostic,
                    "text": "OTHER",
                    "pixel_rect": [200, 100, 280, 140],
                },
            ]
        )
        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()

        self.assertEqual(output.pixelColor(64, 54), QColor("#f4b85a"))
        self.assertEqual(output.pixelColor(200, 120), QColor("#ff6b72"))

    def test_ocr_preview_shows_expanded_and_foreground_boxes(self):
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        canvas.set_detections([])
        canvas.set_ocr_diagnostics(
            [
                {
                    "text": "TEXT",
                    "pixel_rect": [40, 40, 60, 60],
                    "expanded_pixel_rect": [30, 30, 70, 70],
                    "contrast": 100.0,
                    "confidence_percent": 95.0,
                    "text_height_px": 20,
                    "contrast_passed": True,
                    "confidence_passed": True,
                    "height_passed": True,
                    "thresholds_passed": True,
                    "accepted": True,
                }
            ]
        )
        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()

        self.assertEqual(output.pixelColor(30, 50), QColor("#f4b85a"))
        self.assertEqual(output.pixelColor(40, 50), QColor("#4ade80"))

    def test_current_ocr_candidate_replaces_old_track_outline(self):
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        canvas.set_detections(
            [
                OverlayBox(
                    x=20 / 320, y=60 / 180,
                    width=60 / 320, height=30 / 180,
                    source_text="HOWA", ocr_heartbeat=8,
                ),
                OverlayBox(
                    x=256 / 320, y=60 / 180,
                    width=30 / 320, height=30 / 180,
                    manual_overlay=True,
                ),
            ]
        )
        canvas.set_ocr_diagnostics(
            [{
                "text": "HOWA",
                "pixel_rect": [135, 55, 225, 115],
                "expanded_pixel_rect": [125, 45, 235, 125],
                "contrast": 100.0,
                "confidence_percent": 95.0,
                "text_height_px": 60,
                "contrast_passed": True,
                "confidence_passed": True,
                "height_passed": True,
                "thresholds_passed": True,
                "accepted": True,
                "track_heartbeat": 9,
            }]
        )
        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        painter = QPainter(output)
        with patch.object(DetectionCanvas, "_paint_ocr_label") as paint_label:
            canvas.render(painter, QPoint())
        painter.end()

        self.assertEqual(output.pixelColor(20, 75), QColor("#202020"))
        self.assertEqual(output.pixelColor(125, 85), QColor("#f4b85a"))
        self.assertEqual(output.pixelColor(135, 85), QColor("#4ade80"))
        self.assertEqual(output.pixelColor(256, 75), QColor("#93c5fd"))
        howa_labels = [
            call for call in paint_label.call_args_list
            if call.args[3] == "HOWA"
        ]
        self.assertEqual(len(howa_labels), 1)
        self.assertEqual(howa_labels[0].args[4][-1], ("9", True))

        canvas.set_ocr_diagnostics([])
        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()
        self.assertEqual(output.pixelColor(20, 75), QColor("#f4b85a"))

    def test_final_ocr_box_uses_extracted_background_color(self):
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        canvas.final_ocr_boxes_only = True
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas.set_frame(frame)
        canvas.set_ocr_diagnostics(
            [
                {
                    "pixel_rect": [40, 40, 160, 160],
                    "contrast": 20.0,
                    "confidence_percent": 98.0,
                    "text_height_px": 12,
                    "contrast_passed": True,
                    "confidence_passed": True,
                    "height_passed": True,
                    "thresholds_passed": True,
                    "background_color": [40, 30, 20],
                }
            ]
        )
        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()

        self.assertEqual(output.pixelColor(40, 100), QColor(40, 30, 20))

    def test_text_removal_page_uses_interval_based_repair_preview(self):
        page = TextRemovalPage()

        self.assertFalse(hasattr(page, "preview_button"))
        self.assertFalse(page.repair_preview_checkbox.isChecked())
        self.assertFalse(page.text_mask_checkbox.isChecked())
        self.assertIs(
            page.text_mask_checkbox.parentWidget(),
            page.repair_preview_interval.parentWidget(),
        )
        preview_layout = page.text_mask_checkbox.parentWidget().layout()
        self.assertLess(
            preview_layout.indexOf(page.text_mask_checkbox),
            preview_layout.indexOf(page.repair_preview_checkbox),
        )
        page.text_mask_checkbox.setChecked(True)
        self.assertFalse(page.source_canvas.show_text_mask)
        self.assertTrue(page.result_canvas.show_text_mask)
        self.assertTrue(page.result_canvas.show_recognition_results)
        page.text_mask_checkbox.setChecked(False)
        self.assertFalse(page.result_canvas.show_recognition_results)
        self.assertEqual(page.repair_preview_interval.value(), 1.0)
        self.assertEqual(page.repair_preview_interval.minimum(), 0.0)
        self.assertEqual(page.repair_preview_interval.maximum(), 60.0)
        interval_style = page.repair_preview_interval.styleSheet()
        self.assertIn("background: #000000", interval_style)
        self.assertIn("color: #ffffff", interval_style)
        page.repair_preview_interval.setValue(0.0)
        self.assertEqual(page.repair_preview_interval.value(), 0.0)
        page.set_preview_options(False, False, 1.0)
        preview_options = []
        page.preview_options_changed.connect(
            lambda *values: preview_options.append(values)
        )
        page.text_mask_checkbox.setChecked(True)
        self.assertEqual(preview_options[-1], (False, True, 1.0))
        page.repair_preview_checkbox.setChecked(True)
        self.assertEqual(preview_options[-1], (True, True, 1.0))
        page.text_mask_checkbox.setChecked(False)
        self.assertEqual(preview_options[-1], (True, False, 1.0))
        page.repair_preview_interval.setValue(2.5)
        self.assertEqual(preview_options[-1], (True, False, 2.5))
        self.assertEqual(page.scan_display_options(), (True, True, True))
        changed_options = []
        page.scan_display_options_changed.connect(
            lambda *values: changed_options.append(values)
        )
        page.recognition_results_checkbox.setChecked(False)
        self.assertEqual(changed_options[-1], (False, True, True))
        page.set_scan_display_options(False, False, False)
        self.assertEqual(page.scan_display_options(), (False, False, False))
        self.assertFalse(page.result_canvas.show_recognition_results)

    def test_preview_result_shows_mask_and_final_box_on_both_canvases(self):
        page = TextRemovalPage()
        page.set_video("preview.mp4", 2.0)
        page.set_preview_options(False, True, 1.0)
        page.text_mask_checkbox.setChecked(True)

        original = QImage(320, 180, QImage.Format.Format_RGB32)
        original.fill(QColor("#202020"))
        final_box = OverlayBox(
            x=0.1,
            y=0.1,
            width=0.2,
            height=0.2,
            source_text="TEXT",
            text_color=(255, 0, 0),
            source_mask_contours=[
                {
                    "points": [
                        (0.42, 0.34),
                        (0.58, 0.34),
                        (0.58, 0.66),
                        (0.42, 0.66),
                    ]
                }
            ],
        )
        diagnostics = [
            {
                "text": "TEXT",
                "pixel_rect": [120, 60, 200, 120],
                "expanded_pixel_rect": [110, 50, 210, 130],
                "contrast": 100.0,
                "confidence_percent": 95.0,
                "text_height_px": 20,
                "contrast_passed": True,
                "confidence_passed": True,
                "height_passed": True,
                "thresholds_passed": True,
                "text_color": [255, 0, 0],
                "background_color": [12, 34, 56],
                "mask_pixel_count": 100,
                "mask_contours": [
                    {
                        "is_hole": False,
                        "points": [
                            (0.42, 0.34),
                            (0.58, 0.34),
                            (0.58, 0.66),
                            (0.42, 0.66),
                        ],
                    }
                ],
            }
        ]
        page.set_preview_result(
            original,
            [final_box],
            original,
            0.5,
            diagnostics,
        )
        page.source_canvas.resize(320, 180)
        page.result_canvas.resize(320, 180)

        self.assertEqual(page.result_canvas.frame, original)
        self.assertEqual(page.source_canvas.detections, [final_box])
        self.assertEqual(page.result_canvas.detections, [final_box])
        self.assertEqual(len(page.source_canvas.ocr_diagnostics), 1)
        self.assertEqual(len(page.result_canvas.ocr_diagnostics), 1)
        self.assertFalse(page.result_canvas.show_ocr_labels)
        self.assertFalse(page.result_canvas.show_exclusions)

        for canvas in (page.source_canvas, page.result_canvas):
            output = QImage(canvas.size(), QImage.Format.Format_ARGB32)
            output.fill(QColor(0, 0, 0, 0))
            painter = QPainter(output)
            canvas.render(painter, QPoint())
            painter.end()

            target = canvas._content_rect()
            mask_pixel = output.pixelColor(
                round(target.center().x()),
                round(target.center().y()),
            )
            formal_box_pixel = output.pixelColor(
                round(target.left() + target.width() * 0.1),
                round(target.top() + target.height() * 0.2),
            )
            final_box_color_pixel = output.pixelColor(
                round(target.left() + target.width() * 0.375),
                round(target.top() + target.height() * 0.5),
            )
            if canvas is page.source_canvas:
                self.assertEqual(mask_pixel, QColor("#202020"))
                self.assertEqual(formal_box_pixel, QColor("#202020"))
            else:
                self.assertEqual(mask_pixel, QColor(255, 0, 0))
                self.assertEqual(formal_box_pixel, QColor("#202020"))
            self.assertEqual(
                final_box_color_pixel,
                (
                    QColor("#4ade80")
                    if canvas is page.source_canvas
                    else QColor(12, 34, 56)
                ),
            )

        page.text_mask_checkbox.setChecked(False)
        result_canvas = page.result_canvas
        self.assertTrue(page.source_canvas.show_recognition_results)
        self.assertFalse(result_canvas.show_text_mask)
        self.assertFalse(result_canvas.show_recognition_results)
        self.assertTrue(page.result_canvas.frame.isNull())

    def test_repair_preview_works_without_mask_preview(self):
        page = TextRemovalPage()
        page.set_video("preview.mp4", 2.0)
        page.set_preview_options(True, False, 1.0)
        original = QImage(320, 180, QImage.Format.Format_RGB32)
        original.fill(QColor("#202020"))
        repaired = QImage(320, 180, QImage.Format.Format_RGB32)
        repaired.fill(QColor("#101010"))

        page.set_preview_result(original, [], repaired, 0.5)

        self.assertEqual(page.result_canvas.frame, repaired)
        self.assertFalse(page.result_canvas.show_text_mask)
        self.assertFalse(page.result_canvas.show_recognition_results)

    def test_duplicate_labels_ignore_internal_whitespace(self):
        values = format_ocr_metrics(157, 99, 26, True, True, True)
        labels = deduplicate_ocr_labels(
            [
                (QRectF(40, 80, 120, 18), "ELECTRICALSYSTEMS", values),
                (QRectF(43, 81, 118, 18), "ELECTRICAL SYSTEMS", values),
            ]
        )

        self.assertEqual(len(labels), 1)

    def test_small_scan_components_show_area_and_unfilled_contour(self):
        frame = QImage(320, 180, QImage.Format.Format_RGB32)
        frame.fill(QColor("#202020"))
        canvas = DetectionCanvas()
        canvas.resize(320, 180)
        canvas.set_frame(frame)
        canvas.set_trigger_components(
            [
                (
                    (
                        (0.5, 0.2),
                        (0.8, 0.5),
                        (0.5, 0.8),
                        (0.2, 0.5),
                    ),
                    6,
                    0.06,
                    13 / 255 * 100,
                    40 / 255 * 100,
                    True,
                ),
                (
                    (
                        (0.1, 0.1),
                        (0.3, 0.1),
                        (0.3, 0.3),
                    ),
                    10,
                    0.1,
                    15 / 255 * 100,
                    50 / 255 * 100,
                    False,
                )
            ]
        )
        self.assertEqual(len(canvas.trigger_components), 2)
        self.assertEqual(
            canvas.trigger_components[0][1:],
            (
                6,
                0.06,
                13 / 255 * 100,
                40 / 255 * 100,
                True,
            ),
        )
        self.assertEqual(
            canvas.trigger_components[1][1:],
            (
                10,
                0.1,
                15 / 255 * 100,
                50 / 255 * 100,
                False,
            ),
        )

        output = QImage(320, 180, QImage.Format.Format_ARGB32)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()

        def count_red_pixels(region):
            x0, y0, x1, y1 = region
            return sum(
                1
                for y in range(y0, y1)
                for x in range(x0, x1)
                if (
                    output.pixelColor(x, y).red() > 220
                    and output.pixelColor(x, y).red()
                    > output.pixelColor(x, y).green() * 2
                    and output.pixelColor(x, y).red()
                    > output.pixelColor(x, y).blue() * 1.5
                )
            )

        labeled_red_pixels = count_red_pixels((0, 0, 320, 180))
        self.assertGreater(labeled_red_pixels, 20)
        self.assertGreater(
            count_red_pixels((30, 15, 100, 58)),
            10,
        )
        canvas.set_overlay_visibility(key_differences=False)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()
        contour_red_pixels = count_red_pixels((0, 0, 320, 180))
        self.assertGreater(contour_red_pixels, 20)
        self.assertGreater(labeled_red_pixels, contour_red_pixels)
        self.assertGreater(count_red_pixels((30, 15, 100, 58)), 10)
        self.assertGreater(count_red_pixels((63, 35, 257, 145)), 10)

        canvas.set_overlay_visibility(image_changes=False)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()
        self.assertEqual(count_red_pixels((0, 0, 320, 180)), 0)

        canvas.set_overlay_visibility(key_differences=True)
        output.fill(QColor(0, 0, 0, 0))
        painter = QPainter(output)
        canvas.render(painter, QPoint())
        painter.end()
        self.assertGreater(count_red_pixels((0, 0, 320, 180)), 0)
        self.assertEqual(count_red_pixels((30, 15, 55, 22)), 0)
        self.assertGreater(count_red_pixels((250, 85, 263, 96)), 0)
        self.assertEqual(
            output.pixelColor(160, 90),
            QColor("#202020"),
        )
        self.assertEqual(
            output.pixelColor(210, 32),
            QColor("#202020"),
        )


if __name__ == "__main__":
    unittest.main()
