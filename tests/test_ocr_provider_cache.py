import unittest
from unittest.mock import Mock, patch

import onnxruntime

from manual_video_trans import tasks


class DirectMLProviderCacheTests(unittest.TestCase):
    def setUp(self):
        self.previous_value = tasks._DIRECTML_PROVIDER_AVAILABLE
        tasks._DIRECTML_PROVIDER_AVAILABLE = None

    def tearDown(self):
        tasks._DIRECTML_PROVIDER_AVAILABLE = self.previous_value

    def test_provider_availability_is_probed_once(self):
        with patch.object(
            onnxruntime,
            "get_available_providers",
            return_value=["CPUExecutionProvider", "DmlExecutionProvider"],
        ) as get_available_providers:
            self.assertTrue(tasks.directml_provider_available())
            self.assertTrue(tasks.directml_provider_available())

        get_available_providers.assert_called_once_with()

    def test_recognition_only_option_is_forwarded_to_engine(self):
        engine = Mock(return_value=([["TEXT", 0.98]], [0.01]))
        image = object()
        with patch.object(
            tasks, "_get_ocr_engine", return_value=(engine, False)
        ):
            result, directml = tasks._run_ocr(
                image, False, "custom-model", use_det=False, use_cls=False
            )

        engine.assert_called_once_with(image, use_det=False, use_cls=False)
        self.assertEqual(result[0], [["TEXT", 0.98]])
        self.assertFalse(directml)


if __name__ == "__main__":
    unittest.main()
