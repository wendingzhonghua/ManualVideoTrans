from __future__ import annotations

import csv
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QFontMetricsF,
    QFontInfo,
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QTransform,
)
from PySide6.QtWidgets import QMenu, QSizePolicy, QWidget

from .background_repair import GLYPH_MASK, LOCAL_REPAIR, repair_frame
from .models import OverlayBox


def _ass_time_to_seconds(value: str) -> float:
    hours, minutes, seconds = value.strip().split(":")
    whole, _, fraction = seconds.partition(".")
    return int(hours) * 3600 + int(minutes) * 60 + int(whole) + (
        int((fraction + "00")[:2]) / 100
    )


def _seconds_to_ass_time(value: float) -> str:
    centiseconds = max(0, round(value * 100))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    seconds, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02}:{seconds:02}.{centiseconds:02}"


def _ass_color(value: str, fallback: str = "#ffffff") -> str:
    match = re.search(r"&H(?:[0-9A-Fa-f]{2})?([0-9A-Fa-f]{6})", value)
    if not match:
        return fallback
    bgr = match.group(1)
    return f"#{bgr[4:6]}{bgr[2:4]}{bgr[0:2]}"


def _to_ass_color(value: str) -> str:
    color = QColor(value)
    if not color.isValid():
        color = QColor("#ffffff")
    return f"&H00{color.blue():02X}{color.green():02X}{color.red():02X}"


def _scaled_ass_font_size(font_size: float, ratio: float) -> str:
    scaled_size = max(1.0, font_size * ratio)
    return f"{scaled_size:.2f}".rstrip("0").rstrip(".")


def _strip_ass_font_overrides(value: str) -> str:
    def clean_override(match: re.Match) -> str:
        tags = re.sub(r"\\fn[^\\}]*", "", match.group(1), flags=re.IGNORECASE)
        return "{" + tags + "}" if tags.strip("\\") else ""

    return re.sub(r"\{([^{}]*)\}", clean_override, value)


_ASS_FONT_STYLE_WEIGHTS = {
    "thin": 100,
    "extralight": 200,
    "ultralight": 200,
    "light": 300,
    "regular": 400,
    "medium": 500,
    "semibold": 600,
    "demibold": 600,
    "bold": 700,
    "extrabold": 800,
    "ultrabold": 800,
    "black": 900,
    "heavy": 900,
}
DEFAULT_GLOBAL_BOLD_STROKE_PX = 0.75
MAX_GLOBAL_BOLD_STROKE_PX = 10.0
_PREVIEW_FONT_BASE_PIXEL_SIZE = 100


def normalize_global_bold_stroke_px(value, default: float = 0.0) -> float:
    try:
        thickness = float(value)
    except (TypeError, ValueError):
        thickness = default
    if not math.isfinite(thickness):
        thickness = default
    return min(MAX_GLOBAL_BOLD_STROKE_PX, max(0.0, thickness))


def _ass_font_request(font_name: str, bold: bool = False) -> tuple[str, int]:
    family = font_name.strip()
    weight = 700 if bold else 400
    # Qt exposes some Noto faces as separate family names; libass expects a
    # shared family name with the requested weight.
    prefix = "Noto Sans SC "
    if family.casefold().startswith(prefix.casefold()):
        style = family[len(prefix):].replace(" ", "").casefold()
        if style in _ASS_FONT_STYLE_WEIGHTS:
            family = "Noto Sans SC"
            weight = max(weight, _ASS_FONT_STYLE_WEIGHTS[style])
    return family, weight


def subtitle_font_display_spec(font_name: str) -> tuple[str, int]:
    """Return the family and weight used to render a selector sample."""
    family, weight = _ass_font_request(font_name)
    if family != font_name.strip():
        return family, weight
    for style, style_weight in _ASS_FONT_STYLE_WEIGHTS.items():
        suffix = f" {style}"
        if font_name.casefold().endswith(suffix):
            base_family = font_name[: -len(suffix)].strip()
            if base_family:
                return base_family, max(weight, style_weight)
    return family, weight


def _ass_font_size_scale(
    font_name: str,
    bold: bool = False,
    italic: bool = False,
) -> float:
    if QGuiApplication.instance() is None:
        return 1.0
    family, weight = subtitle_font_display_spec(font_name)
    font = QFont(family)
    font.setWeight(QFont.Weight(max(weight, 700 if bold else 400)))
    font.setPixelSize(_PREVIEW_FONT_BASE_PIXEL_SIZE)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    font.setItalic(italic)
    line_spacing = QFontMetricsF(font).lineSpacing()
    if line_spacing <= 0:
        return 1.0
    return line_spacing / _PREVIEW_FONT_BASE_PIXEL_SIZE


@dataclass
class SubtitleCue:
    start: float
    end: float
    text: str
    x: float = 0.5
    y: float = 0.9
    font_name: str = "Arial"
    font_size: float = 48.0
    color: str = "#ffffff"
    bold: bool = False
    italic: bool = False
    cue_id: str = field(default_factory=lambda: uuid4().hex)
    manual_overlay: bool = False
    source_box: tuple[float, float, float, float] | None = None
    repair_seed_mask: str = ""
    uses_global_font_family: bool = False
    uses_global_font_size: bool = False
    uses_global_color: bool = False

    def plain_text(self) -> str:
        return re.sub(r"\{[^}]*\}", "", self.text).replace(r"\N", "\n")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "SubtitleCue":
        raw_box = value.get("source_box")
        source_box = None
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            try:
                source_box = tuple(float(part) for part in raw_box)
            except (TypeError, ValueError, OverflowError):
                source_box = None
        return cls(
            start=float(value.get("start", 0.0)),
            end=float(value.get("end", 0.0)),
            text=str(value.get("text", "")),
            x=float(value.get("x", 0.5)),
            y=float(value.get("y", 0.9)),
            font_name=str(value.get("font_name", "Arial")),
            font_size=float(value.get("font_size", 48.0)),
            color=str(value.get("color", "#ffffff")),
            bold=bool(value.get("bold", False)),
            italic=bool(value.get("italic", False)),
            cue_id=str(value.get("cue_id") or uuid4().hex),
            manual_overlay=bool(value.get("manual_overlay", False)),
            source_box=source_box,
            repair_seed_mask=str(value.get("repair_seed_mask", "")),
            uses_global_font_family=bool(
                value.get("uses_global_font_family", False)
            ),
            uses_global_font_size=bool(
                value.get("uses_global_font_size", False)
            ),
            uses_global_color=bool(value.get("uses_global_color", False)),
        )


@dataclass
class SubtitleDocument:
    cues: list[SubtitleCue] = field(default_factory=list)
    play_res_x: int = 1920
    play_res_y: int = 1080
    font_name: str = "Arial"
    font_size: float = 48.0
    color: str = "#ffffff"
    bold_stroke_px: float = 0.0

    def set_global_font(self, font_name: str) -> None:
        if not font_name:
            return
        self.font_name = font_name
        for cue in self.cues:
            if not cue.manual_overlay:
                cue.font_name = font_name

    def to_dict(self) -> dict:
        return {
            "cues": [cue.to_dict() for cue in self.cues],
            "play_res_x": self.play_res_x,
            "play_res_y": self.play_res_y,
            "font_name": self.font_name,
            "font_size": self.font_size,
            "color": self.color,
            "bold_stroke_px": normalize_global_bold_stroke_px(
                self.bold_stroke_px
            ),
        }

    @classmethod
    def from_dict(cls, value: dict | None) -> "SubtitleDocument":
        if not isinstance(value, dict):
            return cls()
        return cls(
            cues=[
                SubtitleCue.from_dict(item)
                for item in value.get("cues", [])
                if isinstance(item, dict)
            ],
            play_res_x=max(1, int(value.get("play_res_x", 1920))),
            play_res_y=max(1, int(value.get("play_res_y", 1080))),
            font_name=str(value.get("font_name", "Arial")),
            font_size=float(value.get("font_size", 48.0)),
            color=str(value.get("color", "#ffffff")),
            bold_stroke_px=normalize_global_bold_stroke_px(
                value.get(
                    "bold_stroke_px",
                    DEFAULT_GLOBAL_BOLD_STROKE_PX
                    if bool(value.get("bold", False))
                    else 0.0,
                )
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> "SubtitleDocument":
        file_path = Path(path)
        raw = file_path.read_bytes()
        text = None
        for encoding in ("utf-8-sig", "utf-8", "gb18030", "cp1252"):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ValueError("无法识别 ASS 文件编码。")

        document = cls()
        section = ""
        style_format: list[str] = []
        event_format: list[str] = []
        styles: dict[str, dict] = {}
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if line.startswith("[") and line.endswith("]"):
                section = line.casefold()
                continue
            if not line or line.startswith(";"):
                continue
            if section == "[script info]":
                key, separator, value = line.partition(":")
                if separator and key.casefold() == "playresx":
                    document.play_res_x = max(1, int(value.strip()))
                elif separator and key.casefold() == "playresy":
                    document.play_res_y = max(1, int(value.strip()))
                continue
            if section == "[v4+ styles]":
                if line.casefold().startswith("format:"):
                    style_format = [
                        item.strip().casefold()
                        for item in line.split(":", 1)[1].split(",")
                    ]
                elif line.casefold().startswith("style:") and style_format:
                    values = next(csv.reader([line.split(":", 1)[1]]))
                    style = dict(zip(style_format, values))
                    name = style.get("name", "Default").strip()
                    styles[name] = style
                    if name.casefold() == "default":
                        document.font_name = style.get("fontname", "Arial")
                        document.font_size = float(style.get("fontsize", 48))
                        document.color = _ass_color(
                            style.get("primarycolour", "&H00FFFFFF")
                        )
                continue
            if section != "[events]":
                continue
            if line.casefold().startswith("format:"):
                event_format = [
                    item.strip().casefold()
                    for item in line.split(":", 1)[1].split(",")
                ]
                continue
            if not line.casefold().startswith("dialogue:") or not event_format:
                continue
            values = line.split(":", 1)[1].lstrip().split(
                ",",
                max(0, len(event_format) - 1),
            )
            fields = dict(zip(event_format, values))
            style = styles.get(fields.get("style", "Default"), {})
            raw_text = fields.get("text", "")
            pos_match = re.search(r"\\pos\(\s*([\d.-]+)\s*,\s*([\d.-]+)\s*\)", raw_text)
            font_size_match = re.search(r"\\fs([\d.]+)", raw_text)
            font_name_match = re.search(r"\\fn([^\\}]+)", raw_text)
            color_match = re.search(r"\\(?:1c|c)(&H[0-9A-Fa-f]+)", raw_text)
            if pos_match:
                x = float(pos_match.group(1)) / document.play_res_x
                y = float(pos_match.group(2)) / document.play_res_y
            else:
                x, y = 0.5, 0.9
            try:
                start = _ass_time_to_seconds(fields.get("start", "0:00:00.00"))
                end = _ass_time_to_seconds(fields.get("end", "0:00:00.00"))
            except (ValueError, TypeError):
                continue
            if end <= start:
                continue
            document.cues.append(
                SubtitleCue(
                    start=start,
                    end=end,
                    text=raw_text,
                    x=x,
                    y=y,
                    font_name=(
                        font_name_match.group(1).strip()
                        if font_name_match
                        else style.get("fontname", document.font_name)
                    ),
                    font_size=(
                        float(font_size_match.group(1))
                        if font_size_match
                        else float(style.get("fontsize", document.font_size))
                    ),
                    color=(
                        _ass_color(color_match.group(1))
                        if color_match
                        else _ass_color(
                            style.get("primarycolour", "&H00FFFFFF"),
                            document.color,
                        )
                    ),
                    bold=style.get("bold", "0").strip() not in {"0", ""},
                    italic=style.get("italic", "0").strip() not in {"0", ""},
                )
            )
        document.cues.sort(key=lambda cue: (cue.start, cue.end))
        return document

    def to_ass(self, width: int, height: int) -> str:
        play_res_x = max(1, int(width))
        play_res_y = max(1, int(height))
        ratio = play_res_y / max(1, self.play_res_y)
        style_font, style_weight = _ass_font_request(self.font_name)
        default_size = _scaled_ass_font_size(
            self.font_size
            * _ass_font_size_scale(
                self.font_name,
                bold=style_weight >= 600,
            ),
            ratio,
        )
        lines = [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {play_res_x}",
            f"PlayResY: {play_res_y}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 2",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Default,{style_font},{default_size},"
            f"{_to_ass_color(self.color)},&H000000FF,&H00000000,&H64000000,"
            f"{1 if style_weight >= 600 else 0},"
            "0,0,0,100,100,0,0,1,0,0,5,20,20,20,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
            "MarginV, Effect, Text",
        ]
        for cue in self.cues:
            cue_font_name = (
                self.font_name
                if cue.manual_overlay and cue.uses_global_font_family
                else cue.font_name or self.font_name
            )
            cue_font_size = (
                self.font_size
                if cue.manual_overlay and cue.uses_global_font_size
                else cue.font_size
            )
            cue_color = (
                self.color
                if cue.manual_overlay and cue.uses_global_color
                else cue.color
            )
            size = _scaled_ass_font_size(
                cue_font_size
                * _ass_font_size_scale(
                    cue_font_name,
                    bold=cue.bold,
                    italic=cue.italic,
                ),
                ratio,
            )
            x = round(cue.x * play_res_x)
            y = round(cue.y * play_res_y)
            cue_font, cue_weight = _ass_font_request(
                cue_font_name,
                cue.bold,
            )
            cue_ass_color = _to_ass_color(cue_color)
            outline = normalize_global_bold_stroke_px(
                self.bold_stroke_px
            )
            override = (
                f"{{\\an5\\pos({x},{y})\\fs{size}\\fn{cue_font}"
                f"\\c{cue_ass_color}\\3c{cue_ass_color}"
                f"\\b{cue_weight}\\i{1 if cue.italic else 0}"
                f"\\bord{outline}\\shad0}}"
            )
            text = cue.text.replace("\r\n", r"\N").replace("\n", r"\N")
            text = _strip_ass_font_overrides(text)
            text = re.sub(r"^\{[^}]*\}", "", text)
            lines.append(
                "Dialogue: 0,"
                f"{_seconds_to_ass_time(cue.start)},"
                f"{_seconds_to_ass_time(cue.end)},Default,,0,0,0,,"
                f"{override}{text}"
            )
        return "\n".join(lines) + "\n"


def enumerate_subtitle_font_candidates() -> list[str]:
    candidates: set[str] = set()
    if QGuiApplication.instance() is not None:
        try:
            candidates.update(
                str(family).strip()
                for family in QFontDatabase.families()
                if str(family).strip()
            )
        except Exception:
            pass

    candidates.update(
        family for family, _path in _windows_font_registry_entries()
    )

    return sorted(candidates, key=str.casefold)


def _windows_font_registry_entries() -> list[tuple[str, Path]]:
    try:
        import winreg
    except ImportError:
        return []

    entries: list[tuple[str, Path]] = []
    registry_path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"
    windows_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(root, registry_path) as key:
                value_count = winreg.QueryInfoKey(key)[1]
                for index in range(value_count):
                    display_name, filename, _ = winreg.EnumValue(key, index)
                    family = re.sub(
                        r"\s+\((?:TrueType|OpenType|Type\s*1)\)$",
                        "",
                        str(display_name),
                        flags=re.IGNORECASE,
                    ).strip()
                    filename = os.path.expandvars(str(filename))
                    font_path = Path(filename)
                    if not font_path.is_absolute():
                        font_path = windows_fonts / font_path
                    if family:
                        entries.append((family, font_path))
        except OSError:
            continue
    return entries


_REGISTERED_SUBTITLE_FONT_FILES: set[str] = set()


def load_subtitle_preview_fonts(font_names: list[str]) -> list[str]:
    """Load installed font faces into Qt and drop faces Qt would substitute."""
    if QGuiApplication.instance() is None:
        return []

    entries = _windows_font_registry_entries()
    entry_keys = [
        (
            re.sub(r"[^a-z0-9]", "", family.casefold()),
            path,
        )
        for family, path in entries
    ]
    for font_name in font_names:
        family, weight = subtitle_font_display_spec(font_name)
        expected_family = re.sub(r"[^a-z0-9]", "", family.casefold())
        if _qt_font_resolves(family, weight):
            if family == font_name and weight == 400:
                continue

        name_keys = {
            re.sub(r"[^a-z0-9]", "", font_name.casefold()),
            expected_family,
        }
        matching_paths = [
            path
            for entry_name, path in entry_keys
            if entry_name in name_keys
        ]
        if not matching_paths:
            matching_paths = [
                path
                for entry_name, path in entry_keys
                if any(
                    len(key) >= 8 and key in entry_name
                    for key in name_keys
                )
            ]

        for path in matching_paths:
            if not path.is_file():
                continue
            cache_key = str(path.resolve()).casefold()
            if cache_key in _REGISTERED_SUBTITLE_FONT_FILES:
                continue
            font_id = QFontDatabase.addApplicationFont(str(path))
            if font_id >= 0:
                _REGISTERED_SUBTITLE_FONT_FILES.add(cache_key)

    available: list[str] = []
    for font_name in font_names:
        family, weight = subtitle_font_display_spec(font_name)
        if _qt_font_resolves(family, weight):
            available.append(font_name)
    return available


def _qt_font_resolves(family: str, weight: int) -> bool:
    font = QFont(family)
    font.setWeight(QFont.Weight(weight))
    info = QFontInfo(font)
    resolved_family = re.sub(r"[^a-z0-9]", "", info.family().casefold())
    expected_family = re.sub(r"[^a-z0-9]", "", family.casefold())
    resolved_base, _style = _split_font_style_suffix(info.family())
    if resolved_family != expected_family and resolved_base != expected_family:
        return False

    style_name = re.sub(r"[^a-z]", "", info.styleName().casefold())
    actual_style_weight = _ASS_FONT_STYLE_WEIGHTS.get(style_name)
    if actual_style_weight is not None:
        return actual_style_weight == weight
    return int(info.weight()) == weight


def _font_request_key(font_name: str, weight: int, italic: int) -> tuple[str, int, int]:
    return (
        re.sub(r"[^a-z0-9]", "", font_name.casefold()),
        int(weight),
        int(italic),
    )


def _split_font_style_suffix(font_name: str) -> tuple[str, str]:
    normalized = re.sub(r"[^a-z0-9]", "", font_name.casefold())
    suffixes = sorted(
        {
            "ultralight",
            "extralight",
            "semibold",
            "demibold",
            "extrabold",
            "ultrabold",
            "regular",
            "normal",
            "medium",
            "heavy",
            "black",
            "bold",
            "light",
            "thin",
        },
        key=len,
        reverse=True,
    )
    for suffix in suffixes:
        if normalized.endswith(suffix) and len(normalized) > len(suffix):
            return normalized[: -len(suffix)], suffix
    return normalized, ""


def _font_match_is_exact(font_name: str, weight: int, actual_name: str) -> bool:
    requested_family, _ = _ass_font_request(font_name)
    requested = re.sub(r"[^a-z0-9]", "", requested_family.casefold())
    actual = re.sub(r"[^a-z0-9]", "", actual_name.casefold())
    if requested == actual:
        return True

    actual_base, actual_style = _split_font_style_suffix(actual_name)
    if requested != actual_base:
        return False
    if not actual_style:
        return True

    expected_styles = {
        100: {"thin"},
        200: {"extralight", "ultralight"},
        300: {"light"},
        400: {"regular", "normal"},
        500: {"medium"},
        600: {"semibold", "demibold"},
        700: {"bold"},
        800: {"extrabold", "ultrabold"},
        900: {"black", "heavy"},
    }
    return actual_style in expected_styles.get(weight, set())


def probe_subtitle_fonts(
    ffmpeg: str,
    font_names: list[str],
) -> list[str]:
    """Return only font names that FFmpeg resolves to their requested face."""
    names = list(dict.fromkeys(name.strip() for name in font_names if name.strip()))
    if not names:
        return []

    cues = [
        SubtitleCue(
            start=0,
            end=1,
            text="Aa 123",
            x=0.5,
            y=0.9,
            font_name=name,
            font_size=24,
        )
        for name in names
    ]
    probe_document = SubtitleDocument(font_name=names[0], cues=cues)
    with tempfile.TemporaryDirectory(prefix="mvt_fonts_probe_") as folder:
        ass_path = Path(folder) / "fonts_probe.ass"
        ass_path.write_text(
            probe_document.to_ass(640, 360),
            encoding="utf-8",
        )
        filter_path = str(ass_path.resolve()).replace("\\", "/")
        filter_path = filter_path.replace(":", r"\:").replace("'", r"\'")
        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "debug",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=640x360:d=1",
                "-vf",
                f"ass=filename='{filter_path}'",
                "-frames:v",
                "1",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )

    if result.returncode:
        details = (result.stderr or "").strip().splitlines()
        raise RuntimeError(details[-1] if details else "FFmpeg 字体检测失败。")

    matches = re.findall(
        r"fontselect:\s*\(([^,]+),\s*(\d+),\s*(\d+)\)\s*->"
        r"\s*[^,\r\n]+,\s*\d+,\s*([^\r\n]+)",
        result.stderr or "",
        flags=re.IGNORECASE,
    )
    if not matches:
        raise RuntimeError("FFmpeg 没有返回字体匹配信息。")

    actual_by_request = {
        _font_request_key(request, int(weight), int(italic)): actual.strip()
        for request, weight, italic, actual in matches
    }
    verified: list[str] = []
    for name in names:
        family, weight = _ass_font_request(name)
        actual = actual_by_request.get(
            _font_request_key(family, weight, 0)
        )
        if actual and _font_match_is_exact(name, weight, actual):
            verified.append(name)
    return verified


class SubtitleFontDiscoveryTask(QThread):
    result_ready = Signal(list)
    failed = Signal(str)

    def __init__(self, ffmpeg: str, font_names: list[str], parent=None) -> None:
        super().__init__(parent)
        self.ffmpeg = ffmpeg
        self.font_names = font_names

    def run(self) -> None:
        try:
            self.result_ready.emit(
                probe_subtitle_fonts(self.ffmpeg, self.font_names)
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class SubtitlePreviewCanvas(QWidget):
    cue_selected = Signal(str)
    cue_move_started = Signal()
    cue_moved = Signal(str, float, float)
    cue_move_finished = Signal()
    cue_double_clicked = Signal(str)
    delete_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(300, 169)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip(
            "单击字幕选择，双击编辑，拖动移动；选中后按 Delete 或右键删除"
        )
        self.frame = QImage()
        self.document = SubtitleDocument()
        self.position = 0.0
        self.selected_id = ""
        self._drag_id = ""
        self._drag_offset = QPointF()
        self.manual_repair_overlays: list[OverlayBox] = []
        self._processed_frame_key = None
        self._processed_frame = QImage()
        self.setMouseTracking(True)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return round(width * 9 / 16)

    def set_frame(self, frame: QImage) -> None:
        self.frame = frame.copy()
        self._processed_frame_key = None
        self.update()

    def clear_frame(self) -> None:
        self.frame = QImage()
        self.selected_id = ""
        self._drag_id = ""
        self._drag_offset = QPointF()
        self.manual_repair_overlays = []
        self._processed_frame_key = None
        self.update()

    def set_document(self, document: SubtitleDocument) -> None:
        self.document = document
        self.update()

    def set_manual_repair_overlays(
        self,
        overlays: list[OverlayBox],
    ) -> None:
        signature = tuple(
            (
                item.overlay_id,
                item.start_time,
                item.end_time,
                repr(item.source_mask_contours),
            )
            for item in overlays
        )
        current = tuple(
            (
                item.overlay_id,
                item.start_time,
                item.end_time,
                repr(item.source_mask_contours),
            )
            for item in self.manual_repair_overlays
        )
        if signature == current:
            return
        self.manual_repair_overlays = list(overlays)
        self._processed_frame_key = None
        self.update()

    def _display_frame(self) -> QImage:
        active = [
            item
            for item in self.manual_repair_overlays
            if (item.start_time is None or item.start_time <= self.position)
            and (item.end_time is None or self.position < item.end_time)
        ]
        key = (
            self.frame.cacheKey(),
            self.position,
            tuple(
                (
                    item.overlay_id,
                    item.source_rect,
                    repr(item.source_mask_contours),
                )
                for item in active
            ),
        )
        if key == self._processed_frame_key:
            return self._processed_frame
        if not active or self.frame.isNull():
            self._processed_frame = self.frame
            self._processed_frame_key = key
            return self.frame
        rgb = self.frame.convertToFormat(QImage.Format.Format_RGB888)
        height, width = rgb.height(), rgb.width()
        stride = rgb.bytesPerLine()
        pixels = np.frombuffer(
            rgb.constBits(),
            dtype=np.uint8,
            count=height * stride,
        ).reshape((height, stride))[:, :width * 3].reshape(
            (height, width, 3)
        )
        frame_bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        repaired = repair_frame(
            frame_bgr,
            active,
            LOCAL_REPAIR,
            mask_mode=GLYPH_MASK,
            context_overlays=active,
        )
        repaired_rgb = cv2.cvtColor(repaired, cv2.COLOR_BGR2RGB)
        self._processed_frame = QImage(
            repaired_rgb.data,
            width,
            height,
            repaired_rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        self._processed_frame_key = key
        return self._processed_frame

    def set_position(self, position: float) -> None:
        self.position = max(0.0, position)
        self.update()

    def _content_rect(self) -> QRectF:
        if self.frame.isNull():
            return QRectF()
        scale = min(
            self.width() / self.frame.width(),
            self.height() / self.frame.height(),
        )
        width = self.frame.width() * scale
        height = self.frame.height() * scale
        return QRectF(
            (self.width() - width) / 2,
            (self.height() - height) / 2,
            width,
            height,
        )

    def _cue_font(
        self,
        cue: SubtitleCue,
        content: QRectF,
    ) -> tuple[QFont, float]:
        scale = content.width() / max(1, self.frame.width())
        font_size = (
            self.document.font_size
            if cue.manual_overlay and cue.uses_global_font_size
            else cue.font_size
        )
        pixel_size = max(
            0.1,
            font_size
            * self.frame.height()
            / max(1, self.document.play_res_y)
            * scale,
        )
        display_family, display_weight = subtitle_font_display_spec(
            (
                self.document.font_name
                if cue.manual_overlay and cue.uses_global_font_family
                else cue.font_name or self.document.font_name
            )
        )
        font = QFont(display_family)
        font.setWeight(
            QFont.Weight(
                max(
                    display_weight,
                    700 if cue.bold else 400,
                )
            )
        )
        font.setPixelSize(_PREVIEW_FONT_BASE_PIXEL_SIZE)
        font.setHintingPreference(
            QFont.HintingPreference.PreferNoHinting
        )
        font.setItalic(cue.italic)
        return font, pixel_size

    def _cue_path(
        self,
        cue: SubtitleCue,
        font: QFont,
        pixel_size: float,
    ) -> QPainterPath:
        path = QPainterPath()
        metrics = QFontMetricsF(font, self)
        for line_number, line in enumerate(cue.plain_text().split("\n")):
            path.addText(
                QPointF(0, line_number * metrics.lineSpacing()),
                font,
                line,
            )
        scale = pixel_size / _PREVIEW_FONT_BASE_PIXEL_SIZE
        transform = QTransform()
        transform.scale(scale, scale)
        return transform.map(path)

    def _cue_rect(self, cue: SubtitleCue, content: QRectF) -> QRectF:
        if cue.manual_overlay and cue.source_box is not None:
            x, y, width, height = cue.source_box
            return QRectF(
                content.left() + x * content.width(),
                content.top() + y * content.height(),
                width * content.width(),
                height * content.height(),
            )
        font, pixel_size = self._cue_font(cue, content)
        bounds = self._cue_path(cue, font, pixel_size).boundingRect()
        center_x = content.left() + cue.x * content.width()
        center_y = content.top() + cue.y * content.height()
        return QRectF(
            center_x - max(bounds.width(), 40) / 2 - 8,
            center_y - max(bounds.height(), pixel_size) / 2 - 6,
            max(bounds.width(), 40) + 16,
            max(bounds.height(), pixel_size) + 12,
        )

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            True,
        )
        painter.fillRect(self.rect(), QColor("#39424e"))
        if self.frame.isNull():
            painter.setPen(QColor("#8794a7"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "打开视频后预览字幕")
            return
        content = self._content_rect()
        painter.drawImage(content, self._display_frame())
        for cue in self.document.cues:
            if not cue.start <= self.position < cue.end:
                continue
            rect = self._cue_rect(cue, content)
            if cue.cue_id == self.selected_id:
                painter.setPen(QPen(QColor("#45c9b6"), 1, Qt.PenStyle.DashLine))
                painter.drawRect(rect)
            font, pixel_size = self._cue_font(cue, content)
            text_rect = rect.adjusted(8, 6, -8, -6)
            path = self._cue_path(cue, font, pixel_size)
            bounds = path.boundingRect()
            path.translate(
                text_rect.center().x() - bounds.center().x(),
                text_rect.center().y() - bounds.center().y(),
            )
            color = QColor(
                self.document.color
                if cue.manual_overlay and cue.uses_global_color
                else cue.color
            )
            stroke_px = normalize_global_bold_stroke_px(
                self.document.bold_stroke_px
            )
            if stroke_px > 0:
                scale = content.width() / max(1, self.frame.width())
                stroker = QPainterPathStroker()
                stroker.setWidth(stroke_px * scale)
                painter.fillPath(stroker.createStroke(path), color)
            painter.fillPath(path, color)

    def _hit_cue(self, position: QPointF) -> SubtitleCue | None:
        if self.frame.isNull():
            return None
        content = self._content_rect()
        for cue in reversed(self.document.cues):
            if cue.start <= self.position < cue.end and self._cue_rect(
                cue, content
            ).contains(position):
                return cue
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self.frame.isNull():
            return
        cue = self._hit_cue(event.position())
        if cue is None:
            self.selected_id = ""
            self.update()
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.selected_id = cue.cue_id
        self._drag_id = cue.cue_id
        content = self._content_rect()
        center = QPointF(
            content.left() + cue.x * content.width(),
            content.top() + cue.y * content.height(),
        )
        self._drag_offset = event.position() - center
        self.cue_selected.emit(cue.cue_id)
        self.cue_move_started.emit()
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        cue = self._hit_cue(event.position())
        if cue is None:
            return
        self.selected_id = cue.cue_id
        self.cue_double_clicked.emit(cue.cue_id)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if not self._drag_id or self.frame.isNull():
            return
        content = self._content_rect()
        center = event.position() - self._drag_offset
        x = (center.x() - content.left()) / max(1, content.width())
        y = (center.y() - content.top()) / max(1, content.height())
        self.cue_moved.emit(self._drag_id, x, y)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_id:
            self._drag_id = ""
            self.cue_move_finished.emit()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Delete and self.selected_id:
            self.delete_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event) -> None:
        cue = self._hit_cue(event.pos())
        if cue is None:
            return
        self.selected_id = cue.cue_id
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.cue_selected.emit(cue.cue_id)
        self.update()
        menu = QMenu(self)
        delete_action = menu.addAction("删除字幕")
        delete_action.triggered.connect(
            lambda: self.delete_requested.emit()
        )
        menu.exec(event.globalPos())
        event.accept()


class SubtitleExportTask(QThread):
    progress = Signal(int)
    status = Signal(str)
    succeeded = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        ffmpeg: str,
        video_path: str,
        ass_path: str,
        output_path: str,
        mode: str,
        parent=None,
        audio_path: str = "",
        mute_original_audio: bool = False,
        repair_overlays: list[OverlayBox] | None = None,
    ) -> None:
        super().__init__(parent)
        self.ffmpeg = ffmpeg
        self.video_path = video_path
        self.ass_path = ass_path
        self.output_path = output_path
        self.mode = mode
        self.audio_path = audio_path
        self.mute_original_audio = mute_original_audio
        self.repair_overlays = list(repair_overlays or ())
        self._cancel_event = threading.Event()
        self._process: subprocess.Popen | None = None
        self._repair_video_path = ""

    def cancel(self) -> None:
        self._cancel_event.set()
        if self._process and self._process.poll() is None:
            self._process.terminate()

    def _ffprobe_path(self) -> str:
        ffmpeg_path = Path(self.ffmpeg)
        candidate = ffmpeg_path.with_name(
            "ffprobe.exe" if ffmpeg_path.suffix.casefold() == ".exe" else "ffprobe"
        )
        if candidate.is_file():
            return str(candidate)
        return shutil.which("ffprobe") or ""

    def _source_has_audio(self) -> bool:
        ffprobe = self._ffprobe_path()
        if ffprobe:
            result = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=index",
                    "-of",
                    "csv=p=0",
                    self.video_path,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(
                    result.stderr.strip() or "无法读取原视频音轨信息。"
                )
            return bool(result.stdout.strip())

        result = subprocess.run(
            [self.ffmpeg, "-hide_banner", "-i", self.video_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
        stream_info = result.stderr
        if not stream_info:
            raise RuntimeError("无法读取原视频音轨信息。")
        return bool(re.search(r"Stream #\d+:\d+.*\bAudio:", stream_info))

    def _prepare_repaired_video(
        self,
        fps: float,
        frame_count: int,
        width: int,
        height: int,
    ) -> str:
        capture = cv2.VideoCapture(self.video_path)
        if not capture.isOpened():
            raise RuntimeError("无法读取需要修复的原视频。")
        writer = None
        temp_path = ""
        for codec, suffix in (
            ("FFV1", ".mkv"),
            ("HFYU", ".avi"),
        ):
            handle, candidate = tempfile.mkstemp(
                prefix="mvt_repaired_video_",
                suffix=suffix,
            )
            os.close(handle)
            Path(candidate).unlink(missing_ok=True)
            candidate_writer = cv2.VideoWriter(
                candidate,
                cv2.VideoWriter_fourcc(*codec),
                fps,
                (width, height),
            )
            if candidate_writer.isOpened():
                writer = candidate_writer
                temp_path = candidate
                break
            candidate_writer.release()
            Path(candidate).unlink(missing_ok=True)
        if writer is None:
            capture.release()
            raise RuntimeError("当前 OpenCV 没有可用的无损中间视频编码器。")

        processed = 0
        try:
            while True:
                if self._cancel_event.is_set():
                    break
                success, frame = capture.read()
                if not success or frame is None:
                    break
                timestamp = processed / fps
                active = [
                    item
                    for item in self.repair_overlays
                    if (
                        item.start_time is None
                        or item.start_time <= timestamp
                    )
                    and (
                        item.end_time is None
                        or timestamp < item.end_time
                    )
                ]
                if active:
                    frame = repair_frame(
                        frame,
                        active,
                        LOCAL_REPAIR,
                        mask_mode=GLYPH_MASK,
                        context_overlays=active,
                    )
                writer.write(frame)
                processed += 1
                if frame_count > 0 and processed % 4 == 0:
                    self.progress.emit(
                        min(20, round(processed / frame_count * 20))
                    )
        except Exception:
            Path(temp_path).unlink(missing_ok=True)
            raise
        finally:
            capture.release()
            writer.release()
        if self._cancel_event.is_set():
            Path(temp_path).unlink(missing_ok=True)
            return ""
        if processed == 0:
            Path(temp_path).unlink(missing_ok=True)
            raise RuntimeError("修复处理未能读取任何视频帧。")
        return temp_path

    def _build_command(self, extension: str, duration: float) -> list[str]:
        repaired = bool(self._repair_video_path)
        command = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostats",
            "-progress",
            "pipe:1",
            "-i",
            self._repair_video_path or self.video_path,
        ]
        has_external_audio = bool(self.audio_path)
        source_audio_index = 1 if repaired else 0
        audio_input_index = 2 if repaired else 1
        if repaired:
            command.extend(["-i", self.video_path])
        if has_external_audio:
            command.extend(["-i", self.audio_path])
        if self.mode == "burn":
            filter_path = str(Path(self.ass_path).resolve()).replace("\\", "/")
            filter_path = filter_path.replace(":", r"\:").replace("'", r"\'")
            command.extend(
                [
                    "-map",
                    "0:v:0",
                    "-vf",
                    f"ass=filename='{filter_path}'",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                ]
            )
        else:
            subtitle_input_index = (
                1 + int(has_external_audio) + int(repaired)
            )
            video_codec_options = (
                ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
                if repaired
                else ["-c:v", "copy"]
            )
            command.extend(
                [
                    "-i",
                    self.ass_path,
                    "-map",
                    "0:v:0",
                    "-map",
                    f"{subtitle_input_index}:0",
                    *video_codec_options,
                    "-c:s",
                    "mov_text" if extension in {".mp4", ".mov"} else "ass",
                ]
            )

        audio_filter = ""
        if has_external_audio:
            if self.mute_original_audio:
                audio_filter = (
                    f"[{audio_input_index}:a:0]apad,"
                    f"atrim=duration={duration:.6f},"
                    "asetpts=PTS-STARTPTS[aout]"
                )
            else:
                source_has_audio = self._source_has_audio()
                if source_has_audio:
                    audio_filter = (
                        f"[{source_audio_index}:a:0]"
                        f"[{audio_input_index}:a:0]"
                        "amix=inputs=2:duration=longest:"
                        "dropout_transition=0,apad,"
                        f"atrim=duration={duration:.6f},"
                        "asetpts=PTS-STARTPTS[aout]"
                    )
                else:
                    audio_filter = (
                        f"[{audio_input_index}:a:0]apad,"
                        f"atrim=duration={duration:.6f},"
                        "asetpts=PTS-STARTPTS[aout]"
                    )
        if audio_filter:
            command.extend(["-filter_complex", audio_filter, "-map", "[aout]"])
            command.extend(["-c:a", "aac", "-b:a", "192k"])
        elif self.mute_original_audio:
            command.append("-an")
        elif repaired:
            command.extend(
                ["-map", f"{source_audio_index}:a?", "-c:a", "copy"]
            )
        else:
            command.extend(["-map", "0:a?", "-c:a", "copy"])

        if extension in {".mp4", ".mov"}:
            command.extend(["-movflags", "+faststart"])
        command.extend(["-t", f"{duration:.6f}", "-y", self.output_path])
        return command

    def run(self) -> None:
        if Path(self.output_path).resolve() == Path(self.video_path).resolve():
            self.failed.emit("导出文件不能覆盖输入视频。")
            return
        if self.audio_path:
            if not Path(self.audio_path).is_file():
                self.failed.emit("找不到已导入的音频文件。")
                return
            if Path(self.output_path).resolve() == Path(self.audio_path).resolve():
                self.failed.emit("导出文件不能覆盖已导入的音频。")
                return
        if not Path(self.ffmpeg).is_file():
            self.failed.emit("找不到 FFmpeg，请在通用设置中检查路径。")
            return
        extension = Path(self.output_path).suffix.casefold()
        capture = cv2.VideoCapture(self.video_path)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        duration = max(
            0.1,
            frame_count / max(1.0, fps),
        )
        capture.release()
        try:
            if self.repair_overlays:
                self.status.emit(
                    "正在逐帧修复手动覆盖框中的原文字…"
                )
                self._repair_video_path = self._prepare_repaired_video(
                    fps,
                    int(frame_count),
                    width,
                    height,
                )
                if self._cancel_event.is_set():
                    self.cancelled.emit()
                    return
            command = self._build_command(extension, duration)
        except Exception as exc:
            self.failed.emit(str(exc))
            if self._repair_video_path:
                Path(self._repair_video_path).unlink(missing_ok=True)
                self._repair_video_path = ""
            return
        errors: list[str] = []
        try:
            self._process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert self._process.stdout is not None
            assert self._process.stderr is not None

            def read_errors() -> None:
                assert self._process is not None and self._process.stderr is not None
                errors.extend(self._process.stderr.read().splitlines())

            error_reader = threading.Thread(target=read_errors, daemon=True)
            error_reader.start()
            for line in self._process.stdout:
                if self._cancel_event.is_set():
                    self._process.terminate()
                    break
                if line.startswith("out_time_ms="):
                    try:
                        current = int(line.split("=", 1)[1]) / 1_000_000
                        fraction = min(0.99, current / duration)
                        percent = round(
                            20 + fraction * 79
                            if self._repair_video_path
                            else fraction * 99
                        )
                        self.progress.emit(percent)
                    except ValueError:
                        pass
            code = self._process.wait()
            error_reader.join(timeout=2)
            self._process.stdout.close()
            self._process.stderr.close()
            if self._cancel_event.is_set():
                Path(self.output_path).unlink(missing_ok=True)
                self.cancelled.emit()
            elif code:
                Path(self.output_path).unlink(missing_ok=True)
                self.failed.emit("\n".join(errors[-10:]) or f"FFmpeg 退出代码：{code}")
            else:
                self.progress.emit(100)
                self.succeeded.emit(self.output_path)
        except Exception as exc:
            Path(self.output_path).unlink(missing_ok=True)
            self.failed.emit(str(exc))
        finally:
            if self._repair_video_path:
                Path(self._repair_video_path).unlink(missing_ok=True)
                self._repair_video_path = ""
