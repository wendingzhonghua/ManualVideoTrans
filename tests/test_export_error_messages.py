import os
import tempfile
import unittest

from manual_video_trans.export_errors import (
    is_output_file_write_blocked,
    output_file_write_blocker,
)


class OutputFileWriteBlockedTests(unittest.TestCase):
    def test_detects_ffmpeg_permission_denied(self):
        self.assertTrue(
            is_output_file_write_blocked(
                "Error opening output file: Permission denied"
            )
        )

    def test_detects_windows_file_sharing_conflicts(self):
        self.assertTrue(
            is_output_file_write_blocked(
                "WinError 32: file is being used by another process"
            )
        )

    def test_detects_localized_access_denial(self):
        self.assertTrue(
            is_output_file_write_blocked("拒绝访问，进程无法访问文件")
        )

    def test_does_not_misclassify_other_export_errors(self):
        self.assertFalse(
            is_output_file_write_blocked(
                "Unknown encoder 'not-an-encoder'"
            )
        )

    @unittest.skipUnless(os.name == "nt", "Windows file-sharing check")
    def test_detects_an_existing_file_held_open(self):
        with tempfile.NamedTemporaryFile(delete=False) as temporary:
            path = temporary.name
        try:
            self.assertEqual(output_file_write_blocker(path), "")
            with open(path, "r+b"):
                message = output_file_write_blocker(path)
            self.assertTrue(is_output_file_write_blocked(message))
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
