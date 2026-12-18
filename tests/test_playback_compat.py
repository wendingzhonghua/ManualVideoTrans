import subprocess
import unittest
from unittest.mock import patch

from manual_video_trans.playback_compat import (
    probe_video_codec,
    probe_video_codec_with_ffmpeg,
    video_format_supported,
)


class PlaybackCompatibilityTests(unittest.TestCase):
    def test_probe_video_codec_reads_av1_without_scanning_duration(self):
        result = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout='{"streams":[{"codec_name":"av1"}]}',
            stderr="",
        )
        with patch(
            "manual_video_trans.playback_compat.subprocess.run",
            return_value=result,
        ) as run:
            codec = probe_video_codec("ffprobe.exe", "Engine.webm")

        self.assertEqual(codec, "av1")
        self.assertIn("Engine.webm", run.call_args.args[0])
        self.assertIn("5M", run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["timeout"], 3)

    def test_probe_video_codec_handles_missing_video_stream(self):
        result = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout='{"streams":[]}',
            stderr="",
        )
        with patch(
            "manual_video_trans.playback_compat.subprocess.run",
            return_value=result,
        ):
            self.assertEqual(
                probe_video_codec("ffprobe.exe", "audio-only.webm"),
                "",
            )

    def test_ffmpeg_probe_reads_stream_info_without_an_output_target(self):
        result = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr=(
                "Input #0, matroska,webm, from 'Engine.webm':\n"
                "  Stream #0:0: Video: av1 (Main), yuv420p, 1920x1080\n"
                "At least one output file must be specified\n"
            ),
        )
        with patch(
            "manual_video_trans.playback_compat.subprocess.run",
            return_value=result,
        ) as run:
            codec = probe_video_codec_with_ffmpeg("ffmpeg.exe", "Engine.webm")

        self.assertEqual(codec, "av1")
        command = run.call_args.args[0]
        self.assertEqual(command[-2:], ["-i", "Engine.webm"])
        self.assertNotIn("-f", command)
        self.assertIn("5M", command)
        self.assertEqual(run.call_args.kwargs["timeout"], 3)

    def test_video_format_check_rejects_unsupported_codec_or_container(self):
        supported_codecs = {"h264", "h265"}
        supported_formats = {"mpeg4", "matroska", "avi"}

        self.assertTrue(
            video_format_supported(
                "h264",
                "video.mp4",
                supported_codecs,
                supported_formats,
            )
        )
        self.assertFalse(
            video_format_supported(
                "av1",
                "video.webm",
                supported_codecs,
                supported_formats,
            )
        )
        self.assertFalse(
            video_format_supported(
                "h264",
                "video.unknown",
                supported_codecs,
                supported_formats,
            )
        )
        self.assertFalse(
            video_format_supported(
                "",
                "video.mp4",
                supported_codecs,
                supported_formats,
            )
        )


if __name__ == "__main__":
    unittest.main()
