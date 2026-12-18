from dataclasses import asdict
import unittest
from unittest.mock import patch

from PySide6.QtCore import QRect
from PySide6.QtGui import QColor, QImage, QPainter

from manual_video_trans.models import OverlayBox
from manual_video_trans.tasks import OCRTranslateTask


def _ocr_item(text: str, x: int, y: int, height: int = 12, confidence: float = 0.9):
    return [
        [
            [x, y],
            [x + 28, y],
            [x + 28, y + height],
            [x, y + height],
        ],
        text,
        confidence,
    ]


class ManualOcrFilterTests(unittest.TestCase):
    def setUp(self):
        self.frame = QImage(120, 100, QImage.Format.Format_RGB32)
        self.frame.fill(QColor("black"))
        painter = QPainter(self.frame)
        for rect in (
            QRect(10, 10, 28, 12),
            QRect(10, 30, 28, 12),
            QRect(10, 50, 28, 5),
            QRect(50, 10, 28, 12),
            QRect(50, 30, 28, 12),
            QRect(50, 50, 28, 12),
        ):
            painter.fillRect(rect, QColor("white"))
        painter.end()

    def run_task(self, raw_result, **settings):
        task = OCRTranslateTask(
            self.frame,
            [],
            "manual",
            {},
            **settings,
        )
        results = []
        task.succeeded.connect(results.append)
        with (
            patch(
                "manual_video_trans.tasks._run_ocr",
                return_value=((raw_result, 0.0), False),
            ),
            patch("manual_video_trans.tasks.LocalStore", return_value=object()),
        ):
            task.run()
        self.assertEqual(len(results), 1)
        return results[0]

    def test_manual_translation_applies_thresholds_and_exclusions(self):
        raw_result = [
            _ocr_item("GOOD", 10, 10),
            _ocr_item("LOWCONF", 10, 30, confidence=0.4),
            _ocr_item("SHORT", 10, 50, height=5),
            _ocr_item("FLAT", 90, 10),
            _ocr_item("123", 50, 10),
            _ocr_item("A", 50, 30),
            _ocr_item("Brand", 50, 50),
        ]
        detections = self.run_task(
            raw_result,
            min_ocr_contrast=42.0,
            min_ocr_confidence_percent=50.0,
            min_ocr_text_height_px=8,
            exclude_arabic_digits=True,
            exclude_single_character=True,
            excluded_strings=["Brand"],
        )

        self.assertEqual(
            [item.source_text for item in detections],
            ["GOOD"],
        )
        self.assertEqual(detections[0].ocr_contrast, 255.0)
        self.assertEqual(detections[0].ocr_confidence_percent, 90.0)
        self.assertEqual(detections[0].ocr_text_height_px, 12)
        restored = OverlayBox.from_dict(asdict(detections[0]))
        self.assertEqual(restored.ocr_contrast, 255.0)
        self.assertEqual(restored.ocr_confidence_percent, 90.0)
        self.assertEqual(restored.ocr_text_height_px, 12)

    def test_manual_translation_respects_disabled_exclusion_options(self):
        raw_result = [
            _ocr_item("123", 10, 10),
            _ocr_item("A", 10, 30),
            _ocr_item("Brand", 10, 50),
        ]
        detections = self.run_task(
            raw_result,
            min_ocr_contrast=42.0,
            min_ocr_confidence_percent=50.0,
            min_ocr_text_height_px=8,
            exclude_arabic_digits=False,
            exclude_single_character=False,
            excluded_strings=[],
        )

        self.assertEqual(
            [item.source_text for item in detections],
            ["123", "A", "Brand"],
        )


if __name__ == "__main__":
    unittest.main()
