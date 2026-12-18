import subprocess
import tempfile
import unittest
from pathlib import Path

from manual_video_trans.exporter import find_ffmpeg
from manual_video_trans.subtitle import SubtitleDocument, SubtitleExportTask


class SubtitleAudioExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffmpeg = find_ffmpeg()
        if not cls.ffmpeg:
            raise unittest.SkipTest("FFmpeg is not available")
        cls.temp_dir = tempfile.TemporaryDirectory(prefix="mvt_subtitle_audio_")
        cls.folder = Path(cls.temp_dir.name)
        cls.video_with_audio = cls.folder / "with-audio.mkv"
        cls.video_without_audio = cls.folder / "without-audio.mkv"
        cls.audio = cls.folder / "music.wav"

        subprocess.run(
            [
                cls.ffmpeg, "-v", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:r=2:d=1",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                "-c:v", "ffv1", "-c:a", "pcm_s16le",
                str(cls.video_with_audio),
            ],
            check=True, capture_output=True, timeout=30,
        )
        subprocess.run(
            [
                cls.ffmpeg, "-v", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:r=2:d=1",
                "-c:v", "ffv1", str(cls.video_without_audio),
            ],
            check=True, capture_output=True, timeout=30,
        )
        subprocess.run(
            [
                cls.ffmpeg, "-v", "error", "-y",
                "-f", "lavfi", "-i", "sine=frequency=660:duration=1",
                str(cls.audio),
            ],
            check=True, capture_output=True, timeout=30,
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "temp_dir"):
            cls.temp_dir.cleanup()

    def _task(self, video_path, *, mute=False, audio_path=""):
        return SubtitleExportTask(
            self.ffmpeg,
            str(video_path),
            str(self.folder / "captions.ass"),
            str(self.folder / "output.mkv"),
            "burn",
            audio_path=str(audio_path),
            mute_original_audio=mute,
        )

    def test_ffmpeg_fallback_detects_source_audio_stream(self):
        self.assertTrue(
            self._task(self.video_with_audio)._source_has_audio()
        )
        self.assertFalse(
            self._task(self.video_without_audio)._source_has_audio()
        )

    def test_imported_audio_mixes_with_source_by_default(self):
        command = self._task(
            self.video_with_audio,
            audio_path=self.audio,
        )._build_command(".mkv", 1.0)

        self.assertIn("amix=inputs=2", " ".join(command))
        self.assertIn("[aout]", command)

    def test_mute_source_keeps_imported_audio_only(self):
        command = self._task(
            self.video_with_audio,
            mute=True,
            audio_path=self.audio,
        )._build_command(".mkv", 1.0)
        filter_graph = command[command.index("-filter_complex") + 1]

        self.assertIn("[1:a:0]", filter_graph)
        self.assertNotIn("amix", filter_graph)

    def test_imported_audio_works_without_source_audio(self):
        command = self._task(
            self.video_without_audio,
            audio_path=self.audio,
        )._build_command(".mkv", 1.0)
        filter_graph = command[command.index("-filter_complex") + 1]

        self.assertIn("[1:a:0]", filter_graph)
        self.assertNotIn("[0:a:0]", filter_graph)

    def test_muting_source_without_imported_audio_disables_audio(self):
        command = self._task(
            self.video_with_audio,
            mute=True,
        )._build_command(".mkv", 1.0)

        self.assertIn("-an", command)

    def test_mixed_audio_export_produces_decodable_audio(self):
        ass_path = self.folder / "captions.ass"
        ass_path.write_text(
            SubtitleDocument().to_ass(64, 64),
            encoding="utf-8",
        )
        task = SubtitleExportTask(
            self.ffmpeg,
            str(self.video_with_audio),
            str(ass_path),
            str(self.folder / "mixed-output.mkv"),
            "soft",
            audio_path=str(self.audio),
        )
        result = subprocess.run(
            task._build_command(".mkv", 1.0),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        subprocess.run(
            [
                self.ffmpeg, "-v", "error",
                "-i", str(self.folder / "mixed-output.mkv"),
                "-map", "0:a:0", "-f", "null", "-",
            ],
            check=True, capture_output=True, timeout=30,
        )


if __name__ == "__main__":
    unittest.main()
