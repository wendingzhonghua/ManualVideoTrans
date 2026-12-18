import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage
from PySide6.QtWidgets import QApplication

from manual_video_trans.storage import AppConfig
from manual_video_trans.subtitle import (
    DEFAULT_GLOBAL_BOLD_STROKE_PX,
    SubtitleCue,
    SubtitleDocument,
    SubtitlePreviewCanvas,
    _qt_font_resolves,
    _ass_font_size_scale,
    normalize_global_bold_stroke_px,
    probe_subtitle_fonts,
    subtitle_font_display_spec,
)
from manual_video_trans.workspaces import (
    _preferred_verified_font,
    _sync_new_document_pixel_reference,
)


class MergeFontPreferenceTests(unittest.TestCase):
    def test_font_preference_persists_in_app_config(self):
        with tempfile.TemporaryDirectory(prefix="mvt_font_pref_") as folder:
            config = AppConfig()
            config.path = Path(folder) / "config.json"

            config.setValue("subtitle_merge_font_name", "Persisted Font")

            saved = json.loads(config.path.read_text(encoding="utf-8"))
            self.assertEqual(
                saved["subtitle_merge_font_name"],
                "Persisted Font",
            )

    def test_global_font_overrides_imported_cue_fonts(self):
        document = SubtitleDocument(
            font_name="ASS Font",
            cues=[
                SubtitleCue(0, 1, "first", font_name="ASS Font"),
                SubtitleCue(1, 2, "second", font_name="Other ASS Font"),
            ],
        )

        document.set_global_font("User Font")

        self.assertEqual(document.font_name, "User Font")
        self.assertEqual(
            [cue.font_name for cue in document.cues],
            ["User Font", "User Font"],
        )

    def test_export_removes_inline_font_overrides(self):
        document = SubtitleDocument(
            font_name="User Font",
            cues=[
                SubtitleCue(
                    start=0,
                    end=1,
                    text=r"normal {\fnOld Font\i1}italic",
                    font_name="User Font",
                )
            ],
        )

        dialogue = next(
            line
            for line in document.to_ass(1920, 1080).splitlines()
            if line.startswith("Dialogue:")
        )

        self.assertIn(r"\fnUser Font", dialogue)
        self.assertNotIn(r"\fnOld Font", dialogue)
        self.assertIn(r"\i1", dialogue)

    def test_export_preserves_fractional_scaled_font_sizes(self):
        document = SubtitleDocument(
            play_res_y=1080,
            cues=[
                SubtitleCue(0, 1, "first", font_size=49),
                SubtitleCue(1, 2, "second", font_size=50),
            ],
        )

        dialogues = [
            line
            for line in document.to_ass(1280, 720).splitlines()
            if line.startswith("Dialogue:")
        ]

        exported_sizes = [
            float(re.search(r"\\fs([\d.]+)", dialogue).group(1))
            for dialogue in dialogues
        ]
        scale = _ass_font_size_scale("Arial")
        self.assertAlmostEqual(exported_sizes[0], 49 * 2 / 3 * scale, places=2)
        self.assertAlmostEqual(exported_sizes[1], 50 * 2 / 3 * scale, places=2)

    def test_noto_black_family_exports_with_base_family_and_black_weight(self):
        document = SubtitleDocument(
            font_name="Noto Sans SC Black",
            cues=[
                SubtitleCue(
                    start=0,
                    end=1,
                    text="测试字体",
                    font_name="Noto Sans SC Black",
                )
            ],
        )

        generated = document.to_ass(1920, 1080)
        dialogue = next(
            line for line in generated.splitlines()
            if line.startswith("Dialogue:")
        )

        self.assertIn("Style: Default,Noto Sans SC,", generated)
        self.assertIn(r"\fnNoto Sans SC", dialogue)
        self.assertIn(r"\b900", dialogue)
        self.assertNotIn("Noto Sans SC Black", dialogue)

    def test_selector_preview_uses_the_requested_noto_weight(self):
        self.assertEqual(
            subtitle_font_display_spec("Noto Sans SC Bold"),
            ("Noto Sans SC", 700),
        )

    def test_global_bold_stroke_preserves_face_and_exports_selected_width(self):
        document = SubtitleDocument(
            font_name="Noto Sans SC",
            bold_stroke_px=1.5,
            cues=[
                SubtitleCue(
                    start=0,
                    end=1,
                    text="测试",
                    font_name="Noto Sans SC",
                )
            ],
        )

        generated = document.to_ass(1920, 1080)
        dialogue = next(
            line
            for line in generated.splitlines()
            if line.startswith("Dialogue:")
        )

        self.assertIn(r"\fnNoto Sans SC", dialogue)
        self.assertIn(r"\b400", dialogue)
        self.assertIn(r"\3c&H00FFFFFF", dialogue)
        self.assertIn(r"\bord1.5", dialogue)
        self.assertNotIn("Noto Sans SC Bold", dialogue)

    def test_global_bold_stroke_is_saved_in_document_data(self):
        document = SubtitleDocument(
            font_name="SimHei",
            bold_stroke_px=2.25,
        )

        restored = SubtitleDocument.from_dict(document.to_dict())

        self.assertEqual(restored.bold_stroke_px, 2.25)
        self.assertEqual(restored.font_name, "SimHei")

    def test_legacy_bold_draft_migrates_to_default_stroke(self):
        restored = SubtitleDocument.from_dict(
            {"font_name": "SimHei", "bold": True}
        )

        self.assertEqual(
            restored.bold_stroke_px,
            DEFAULT_GLOBAL_BOLD_STROKE_PX,
        )

    def test_global_bold_stroke_is_clamped_to_supported_range(self):
        self.assertEqual(normalize_global_bold_stroke_px(-1), 0.0)
        self.assertEqual(normalize_global_bold_stroke_px(12), 10.0)
        self.assertEqual(normalize_global_bold_stroke_px("2.5"), 2.5)

    def test_qt_font_check_rejects_synthetic_bold(self):
        regular_face = SimpleNamespace(
            family=lambda: "Noto Sans SC",
            styleName=lambda: "Regular",
            weight=lambda: 700,
        )
        bold_face = SimpleNamespace(
            family=lambda: "Noto Sans SC",
            styleName=lambda: "Bold",
            weight=lambda: 700,
        )
        with patch(
            "manual_video_trans.subtitle.QFontInfo",
            return_value=regular_face,
        ):
            self.assertFalse(_qt_font_resolves("Noto Sans SC", 700))
        with patch(
            "manual_video_trans.subtitle.QFontInfo",
            return_value=bold_face,
        ):
            self.assertTrue(_qt_font_resolves("Noto Sans SC", 700))

    def test_font_probe_rejects_fallbacks_and_wrong_weight_faces(self):
        result = SimpleNamespace(
            returncode=0,
            stderr=(
                "[Parsed_ass_0] fontselect: (Noto Sans SC, 400, 0) -> "
                "NotoSansSC-Regular, 0, NotoSansSC-Regular\n"
                "[Parsed_ass_0] fontselect: (Noto Sans SC, 900, 0) -> "
                "NotoSansSC-Bold, 0, NotoSansSC-Bold\n"
                "[Parsed_ass_0] fontselect: (Noto Sans SC, 700, 0) -> "
                "NotoSansSC-Bold, 0, NotoSansSC-Bold\n"
                "[Parsed_ass_0] fontselect: (Arial, 400, 0) -> "
                "LiberationSans, 0, LiberationSans\n"
            ),
        )
        with patch(
            "manual_video_trans.subtitle.subprocess.run",
            return_value=result,
        ) as run:
            verified = probe_subtitle_fonts(
                "ffmpeg.exe",
                [
                    "Noto Sans SC",
                    "Noto Sans SC Black",
                    "Noto Sans SC Bold",
                    "Arial",
                    "No Such Font",
                ],
            )

        self.assertEqual(
            verified,
            ["Noto Sans SC", "Noto Sans SC Bold"],
        )
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.kwargs["timeout"], 60)
        command = run.call_args.args[0]
        self.assertIn("-loglevel", command)
        self.assertIn("debug", command)

    def test_invalid_saved_font_falls_back_to_a_verified_font(self):
        selected = _preferred_verified_font(
            ["Arial", "Noto Sans SC"],
            preferred_font="Noto Sans SC Black",
            current_font="Noto Sans SC Black",
        )

        self.assertEqual(selected, "Arial")

    def test_verified_saved_font_remains_selected(self):
        selected = _preferred_verified_font(
            ["Arial", "Noto Sans SC"],
            preferred_font="Noto Sans SC",
            current_font="Arial",
        )

        self.assertEqual(selected, "Noto Sans SC")


class SubtitlePreviewFontScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_small_font_steps_are_visible_in_scaled_preview(self):
        canvas = SubtitlePreviewCanvas()
        canvas.resize(320, 180)
        frame = QImage(1280, 720, QImage.Format.Format_RGB32)
        frame.fill(QColor("white"))
        canvas.set_frame(frame)
        cue = SubtitleCue(
            0,
            1,
            "Test\nTest",
            font_name="Arial",
            font_size=40,
            color="#a94824",
        )
        document = SubtitleDocument(
            play_res_y=1080,
            font_name="Arial",
            cues=[cue],
        )
        canvas.set_document(document)
        canvas.set_position(0.5)
        canvas.show()
        self.app.processEvents()
        content = canvas._content_rect()

        font, first_size = canvas._cue_font(cue, content)
        self.assertGreater(
            canvas._cue_path(cue, font, first_size).boundingRect().height(),
            first_size,
        )
        first_frame = canvas.grab().toImage().convertToFormat(
            QImage.Format.Format_RGB32
        )
        cue.font_size += 1
        font, second_size = canvas._cue_font(cue, content)
        canvas.set_document(document)
        self.app.processEvents()
        second_frame = canvas.grab().toImage().convertToFormat(
            QImage.Format.Format_RGB32
        )

        self.assertAlmostEqual(first_size, 40 * 720 / 1080 * 0.25)
        self.assertAlmostEqual(second_size, 41 * 720 / 1080 * 0.25)
        self.assertGreater(second_size, first_size)
        self.assertEqual(font.pixelSize(), 100)
        changed_pixels = sum(
            first_frame.pixel(x, y) != second_frame.pixel(x, y)
            for y in range(180)
            for x in range(320)
        )
        self.assertGreater(changed_pixels, 0)
        canvas.close()

    def test_export_font_size_uses_qt_font_line_height_scale(self):
        document = SubtitleDocument(
            play_res_y=1080,
            cues=[
                SubtitleCue(
                    0,
                    1,
                    "Export size",
                    font_name="Arial",
                    font_size=48,
                )
            ],
        )
        font = QFont("Arial")
        font.setWeight(QFont.Weight(400))
        font.setPixelSize(100)
        expected_size = (
            48 * 720 / 1080
            * QFontMetricsF(font).lineSpacing() / 100
        )

        dialogue = next(
            line
            for line in document.to_ass(1280, 720).splitlines()
            if line.startswith("Dialogue:")
        )
        exported_size = float(re.search(r"\\fs([\d.]+)", dialogue).group(1))

        self.assertAlmostEqual(exported_size, expected_size, places=2)


class SubtitleMergePixelSizeTests(unittest.TestCase):
    def test_new_pixel_sized_cues_use_video_frame_height_as_reference(self):
        document = SubtitleDocument(
            cues=[SubtitleCue(0, 1, "Detected", font_size=48)],
        )

        _sync_new_document_pixel_reference(document, "", 1280, 720)

        self.assertEqual(document.play_res_x, 1280)
        self.assertEqual(document.play_res_y, 720)

    def test_imported_ass_keeps_its_declared_resolution_reference(self):
        document = SubtitleDocument(
            play_res_x=1920,
            play_res_y=1080,
            cues=[SubtitleCue(0, 1, "Imported")],
        )

        _sync_new_document_pixel_reference(
            document,
            "imported.ass",
            1280,
            720,
        )

        self.assertEqual(document.play_res_x, 1920)
        self.assertEqual(document.play_res_y, 1080)


if __name__ == "__main__":
    unittest.main()
