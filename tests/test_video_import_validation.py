import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QUrl

from manual_video_trans.app import MainWindow


class VideoImportValidationTests(unittest.TestCase):
    def test_unsupported_workspace_video_does_not_change_workspace_state(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            video_path = Path(temporary_dir) / "unsupported.webm"
            video_path.write_bytes(b"video")
            workspace_paths = {"merge": "existing.mp4"}
            window = SimpleNamespace(
                _workspace_video_paths=workspace_paths,
                _video_format_is_supported=lambda _path: False,
            )

            with patch("manual_video_trans.app.QMessageBox.warning") as warning:
                loaded = MainWindow._set_workspace_video(
                    window,
                    "merge",
                    str(video_path),
                )

        self.assertFalse(loaded)
        self.assertEqual(workspace_paths, {"merge": "existing.mp4"})
        self.assertEqual(warning.call_args.args[1], "格式不符合")

    def test_unsupported_player_source_keeps_current_video_loaded(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            video_path = Path(temporary_dir) / "unsupported.webm"
            video_path.write_bytes(b"video")

            class FakePlayer:
                def __init__(self):
                    self.stop_called = False

                def source(self):
                    return QUrl.fromLocalFile("existing.mp4")

                def stop(self):
                    self.stop_called = True

            player = FakePlayer()
            window = SimpleNamespace(
                player=player,
                _active_video_path="existing.mp4",
                _video_format_is_supported=lambda _path: False,
            )

            with patch("manual_video_trans.app.QMessageBox.warning") as warning:
                loaded = MainWindow._switch_player_source(
                    window,
                    str(video_path),
                )

        self.assertFalse(loaded)
        self.assertEqual(window._active_video_path, "existing.mp4")
        self.assertFalse(player.stop_called)
        self.assertEqual(warning.call_args.args[1], "格式不符合")

    def test_unsupported_batch_video_is_not_added_to_queue(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            video_path = Path(temporary_dir) / "unsupported.webm"
            video_path.write_bytes(b"video")
            queue = SimpleNamespace(add=Mock())
            window = SimpleNamespace(
                _workspace_video_paths={},
                _removal_batch=queue,
                _dialog_start_directory=lambda *_args: "",
                _video_format_is_supported=lambda _path: False,
            )

            with (
                patch(
                    "manual_video_trans.app.QFileDialog.getOpenFileNames",
                    return_value=([str(video_path)], ""),
                ),
                patch("manual_video_trans.app.QMessageBox.warning") as warning,
            ):
                MainWindow._open_workspace_video(window, "removal")

        queue.add.assert_not_called()
        self.assertEqual(warning.call_args.args[1], "格式不符合")


if __name__ == "__main__":
    unittest.main()
