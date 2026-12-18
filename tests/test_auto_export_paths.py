import tempfile
import unittest
from pathlib import Path

from manual_video_trans.export_paths import next_processed_export_path


class AutomaticExportPathTests(unittest.TestCase):
    def test_uses_source_name_and_supported_extension(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "clip.mkv"
            source.touch()

            output = next_processed_export_path(str(source))

            self.assertEqual(output, Path(folder) / "clip Process.mkv")

    def test_increments_process_suffix_when_output_exists(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "clip.mp4"
            source.touch()
            (Path(folder) / "clip Process.mp4").touch()

            output = next_processed_export_path(str(source))

            self.assertEqual(output, Path(folder) / "clip Process1.mp4")

    def test_skips_name_when_ass_sidecar_exists(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "clip.mov"
            source.touch()
            (Path(folder) / "clip Process_original.ass").touch()

            output = next_processed_export_path(str(source))

            self.assertEqual(output, Path(folder) / "clip Process1.mov")

    def test_uses_mp4_for_unsupported_source_extension(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "clip.avi"
            source.touch()

            output = next_processed_export_path(str(source))

            self.assertEqual(output, Path(folder) / "clip Process.mp4")


if __name__ == "__main__":
    unittest.main()
