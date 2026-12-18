from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
import shutil
import subprocess

from PySide6.QtMultimedia import QMediaFormat


FFMPEG_TO_QT_VIDEO_CODEC = {
    "av1": "AV1",
    "h264": "H264",
    "hevc": "H265",
    "mpeg1video": "MPEG1",
    "mpeg2video": "MPEG2",
    "mpeg4": "MPEG4",
    "mjpeg": "MotionJPEG",
    "theora": "Theora",
    "vc1": "WMV",
    "vp8": "VP8",
    "vp9": "VP9",
    "wmv1": "WMV",
    "wmv2": "WMV",
    "wmv3": "WMV",
}

VIDEO_SUFFIX_TO_QT_FORMAT = {
    ".avi": "AVI",
    ".m4v": "MPEG4",
    ".mkv": "Matroska",
    ".mov": "QuickTime",
    ".mp4": "MPEG4",
    ".ogg": "Ogg",
    ".ogv": "Ogg",
    ".webm": "Matroska",
    ".wmv": "WMV",
}


@lru_cache(maxsize=1)
def supported_decode_video_codecs() -> frozenset[str]:
    media_format = QMediaFormat()
    return frozenset(
        codec.name.casefold()
        for codec in media_format.supportedVideoCodecs(
            QMediaFormat.ConversionMode.Decode
        )
    )


@lru_cache(maxsize=1)
def supported_decode_file_formats() -> frozenset[str]:
    media_format = QMediaFormat()
    return frozenset(
        file_format.name.casefold()
        for file_format in media_format.supportedFileFormats(
            QMediaFormat.ConversionMode.Decode
        )
    )


def video_format_supported(
    codec_name: str,
    file_path: str,
    supported_codecs: set[str] | frozenset[str],
    supported_formats: set[str] | frozenset[str],
) -> bool:
    qt_codec = FFMPEG_TO_QT_VIDEO_CODEC.get(codec_name.strip().casefold())
    qt_format = VIDEO_SUFFIX_TO_QT_FORMAT.get(
        Path(file_path).suffix.casefold()
    )
    return bool(
        qt_codec
        and qt_format
        and qt_codec.casefold() in supported_codecs
        and qt_format.casefold() in supported_formats
    )


def find_ffprobe(ffmpeg_path: str) -> str:
    candidates = []
    if ffmpeg_path:
        ffmpeg = Path(ffmpeg_path)
        candidates.append(ffmpeg.with_name("ffprobe.exe"))
        candidates.append(ffmpeg.with_name("ffprobe"))
    found = shutil.which("ffprobe")
    if found:
        candidates.append(Path(found))
    return next((str(path) for path in candidates if path.is_file()), "")


def probe_video_codec(ffprobe_path: str, video_path: str) -> str:
    if not ffprobe_path:
        return ""
    result = subprocess.run(
        [
            ffprobe_path,
            "-v",
            "error",
            "-probesize",
            "5M",
            "-analyzeduration",
            "1000000",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "json",
            video_path,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=True,
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams") or []
    if not streams:
        return ""
    return str(streams[0].get("codec_name", "")).strip().lower()


def probe_video_codec_with_ffmpeg(
    ffmpeg_path: str,
    video_path: str,
) -> str:
    result = subprocess.run(
        [
            ffmpeg_path,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "info",
            "-probesize",
            "5M",
            "-analyzeduration",
            "1000000",
            "-i",
            video_path,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=False,
    )
    output = f"{result.stdout}\n{result.stderr}"
    video_match = re.search(r"\bVideo:\s*([a-zA-Z0-9_]+)", output)
    if not video_match:
        return ""
    return video_match.group(1).casefold()
