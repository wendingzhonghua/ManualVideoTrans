import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from manual_video_trans.tasks import _run_ocr


class FakeOcrEngine:
    def __init__(self):
        self.text_det = SimpleNamespace(
            postprocess_op=SimpleNamespace(unclip_ratio=1.6)
        )
        self.calls = []

    def __call__(self, image, **kwargs):
        self.calls.append(kwargs)
        if kwargs:
            self.text_det.postprocess_op.unclip_ratio = kwargs.get(
                "unclip_ratio",
                1.6,
            )
        return [("result", self.text_det.postprocess_op.unclip_ratio)], []


class RawDetectionGeometryTests(unittest.TestCase):
    def test_recognition_boxes_use_the_normal_rapidocr_result(self):
        engine = FakeOcrEngine()
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        with patch(
            "manual_video_trans.tasks._get_ocr_engine",
            return_value=(engine, False),
        ):
            result, using_directml = _run_ocr(
                image,
                False,
                return_word_box=True,
            )

        self.assertFalse(using_directml)
        self.assertEqual(
            engine.calls,
            [{"return_word_box": True}],
        )
        self.assertEqual(result[0][0][1], 1.6)
        self.assertEqual(engine.text_det.postprocess_op.unclip_ratio, 1.6)

    def test_regular_ocr_keeps_the_default_unclip_setting(self):
        engine = FakeOcrEngine()
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        with patch(
            "manual_video_trans.tasks._get_ocr_engine",
            return_value=(engine, False),
        ):
            _run_ocr(image, False)

        self.assertEqual(engine.calls, [{}])
        self.assertEqual(
            engine.text_det.postprocess_op.unclip_ratio,
            1.6,
        )

    def test_explicit_angle_classifier_setting_is_forwarded(self):
        engine = FakeOcrEngine()
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        with patch(
            "manual_video_trans.tasks._get_ocr_engine",
            return_value=(engine, False),
        ):
            _run_ocr(image, False, use_cls=False, return_word_box=True)

        self.assertEqual(
            engine.calls,
            [{"use_cls": False, "return_word_box": True}],
        )


if __name__ == "__main__":
    unittest.main()
