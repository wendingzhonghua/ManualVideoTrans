from dataclasses import asdict, dataclass, field
from typing import Optional
from uuid import uuid4


@dataclass
class OverlayBox:
    x: float
    y: float
    width: float
    height: float
    source_text: str = ""
    translated_text: str = ""
    fill: tuple[int, int, int] = (0, 0, 0)
    font_size: int = 28
    font_family: str = ""
    text_color: tuple[int, int, int] | None = None
    manual_overlay: bool = False
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    overlay_id: str = field(default_factory=lambda: uuid4().hex)
    source_x: float | None = None
    source_y: float | None = None
    source_width: float | None = None
    source_height: float | None = None
    ocr_match_rect: tuple[float, float, float, float] | None = None
    repair_mode: str = ""
    removal_mask_mode: str = ""
    text_processing_mode: str = ""
    source_fill: tuple[int, int, int] | None = None
    ocr_contrast: float | None = None
    ocr_confidence_percent: float | None = None
    ocr_text_height_px: int | None = None
    ocr_heartbeat: int = 1
    ocr_contrast_passed: bool | None = None
    ocr_confidence_passed: bool | None = None
    ocr_height_passed: bool | None = None
    source_mask_contours: list[dict] | None = None
    text_color_duration_votes: dict[str, float] = field(default_factory=dict)
    text_color_bucket_colors: dict[str, tuple[int, int, int]] = field(
        default_factory=dict
    )
    text_color_last_sample_time: float | None = None

    def __post_init__(self) -> None:
        if self.source_x is None:
            self.source_x = self.x
        if self.source_y is None:
            self.source_y = self.y
        if self.source_width is None:
            self.source_width = self.width
        if self.source_height is None:
            self.source_height = self.height

    @property
    def translated_font_size(self) -> int:
        return min(256, max(1, self.font_size))

    @property
    def source_rect(self) -> tuple[float, float, float, float]:
        return (
            float(self.source_x),
            float(self.source_y),
            float(self.source_width),
            float(self.source_height),
        )

    @property
    def source_fill_color(self) -> tuple[int, int, int]:
        return self.fill if self.source_fill is None else self.source_fill

    @classmethod
    def from_dict(cls, value: dict) -> "OverlayBox":
        text_color = value.get("text_color")
        if not isinstance(text_color, (list, tuple)) or len(text_color) < 3:
            text_color = None
        raw_color_votes = value.get("text_color_duration_votes", {})
        color_votes = {}
        if isinstance(raw_color_votes, dict):
            for key, duration in raw_color_votes.items():
                try:
                    color_votes[str(key)] = max(0.0, float(duration))
                except (TypeError, ValueError):
                    continue
        raw_bucket_colors = value.get("text_color_bucket_colors", {})
        bucket_colors = {}
        if isinstance(raw_bucket_colors, dict):
            for key, color in raw_bucket_colors.items():
                if not isinstance(color, (list, tuple)) or len(color) < 3:
                    continue
                bucket_colors[str(key)] = tuple(
                    max(0, min(255, int(channel)))
                    for channel in color[:3]
                )
        raw_mask_contours = value.get("source_mask_contours")
        mask_contours = None
        if isinstance(raw_mask_contours, list):
            mask_contours = []
            for contour in raw_mask_contours:
                if not isinstance(contour, dict):
                    continue
                if contour.get("ocr_exclusion"):
                    continue
                points = contour.get("points")
                parsed_points = []
                if isinstance(points, list):
                    for point in points:
                        if not isinstance(point, (list, tuple)) or len(point) < 2:
                            continue
                        try:
                            x, y = float(point[0]), float(point[1])
                        except (TypeError, ValueError, OverflowError):
                            continue
                        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                            continue
                        parsed_points.append((x, y))

                pixel_values = []
                raw_pixel_values = contour.get("pixel_values")
                if isinstance(raw_pixel_values, list):
                    for pixel in raw_pixel_values:
                        if not isinstance(pixel, (list, tuple)) or len(pixel) < 3:
                            continue
                        try:
                            x, y = float(pixel[0]), float(pixel[1])
                            pixel_value = 255 if int(pixel[2]) > 0 else 0
                        except (TypeError, ValueError, OverflowError):
                            continue
                        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                            pixel_values.append((x, y, pixel_value))

                if len(parsed_points) >= 3 or pixel_values:
                    parsed_contour = {
                        "is_hole": bool(contour.get("is_hole", False)),
                    }
                    if len(parsed_points) >= 3:
                        parsed_contour["points"] = parsed_points
                    if pixel_values:
                        parsed_contour["pixel_values"] = pixel_values
                    mask_contours.append(
                        parsed_contour
                    )
        raw_match_rect = value.get("ocr_match_rect")
        match_rect = None
        if isinstance(raw_match_rect, (list, tuple)) and len(raw_match_rect) == 4:
            try:
                match_rect = tuple(float(part) for part in raw_match_rect)
            except (TypeError, ValueError, OverflowError):
                match_rect = None
        return cls(
            x=float(value.get("x", 0)),
            y=float(value.get("y", 0)),
            width=float(value.get("width", 0)),
            height=float(value.get("height", 0)),
            source_text=str(value.get("source_text", "")),
            translated_text=str(value.get("translated_text", "")),
            fill=tuple(int(c) for c in value.get("fill", (0, 0, 0))),
            font_size=int(value.get("font_size", 28)),
            font_family=str(value.get("font_family", "")),
            text_color=(
                None
                if text_color is None
                else tuple(max(0, min(255, int(c))) for c in text_color[:3])
            ),
            manual_overlay=bool(value.get("manual_overlay", False)),
            start_time=(
                None
                if value.get("start_time") is None
                else float(value["start_time"])
            ),
            end_time=(
                None
                if value.get("end_time") is None
                else float(value["end_time"])
            ),
            overlay_id=str(value.get("overlay_id") or uuid4().hex),
            source_x=(
                None
                if value.get("source_x") is None
                else float(value["source_x"])
            ),
            source_y=(
                None
                if value.get("source_y") is None
                else float(value["source_y"])
            ),
            source_width=(
                None
                if value.get("source_width") is None
                else float(value["source_width"])
            ),
            source_height=(
                None
                if value.get("source_height") is None
                else float(value["source_height"])
            ),
            ocr_match_rect=match_rect,
            repair_mode=str(value.get("repair_mode", "")),
            removal_mask_mode=str(value.get("removal_mask_mode", "")),
            text_processing_mode=str(value.get("text_processing_mode", "")),
            source_fill=(
                None
                if not isinstance(value.get("source_fill"), (list, tuple))
                or len(value["source_fill"]) < 3
                else tuple(
                    max(0, min(255, int(c)))
                    for c in value["source_fill"][:3]
                )
            ),
            ocr_contrast=(
                None
                if value.get("ocr_contrast") is None
                else float(value["ocr_contrast"])
            ),
            ocr_confidence_percent=(
                None
                if value.get("ocr_confidence_percent") is None
                else float(value["ocr_confidence_percent"])
            ),
            ocr_text_height_px=(
                None
                if value.get("ocr_text_height_px") is None
                else int(value["ocr_text_height_px"])
            ),
            ocr_heartbeat=max(
                1,
                min(255, int(value.get("ocr_heartbeat", 1))),
            ),
            ocr_contrast_passed=(
                None
                if value.get("ocr_contrast_passed") is None
                else bool(value["ocr_contrast_passed"])
            ),
            ocr_confidence_passed=(
                None
                if value.get("ocr_confidence_passed") is None
                else bool(value["ocr_confidence_passed"])
            ),
            ocr_height_passed=(
                None
                if value.get("ocr_height_passed") is None
                else bool(value["ocr_height_passed"])
            ),
            source_mask_contours=mask_contours,
            text_color_duration_votes=color_votes,
            text_color_bucket_colors=bucket_colors,
            text_color_last_sample_time=(
                None
                if value.get("text_color_last_sample_time") is None
                else float(value["text_color_last_sample_time"])
            ),
        )


@dataclass
class TranslationSegment:
    start: float
    end: Optional[float] = None
    overlays: list[OverlayBox] = field(default_factory=list)
    repair_mode: str = ""
    removal_mask_mode: str = ""
    text_processing_mode: str = ""
    exclusions: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, value: dict) -> "TranslationSegment":
        end = value.get("end")
        return cls(
            start=float(value.get("start", 0)),
            end=None if end is None else float(end),
            overlays=[OverlayBox.from_dict(item) for item in value.get("overlays", [])],
            repair_mode=str(value.get("repair_mode", "")),
            removal_mask_mode=str(value.get("removal_mask_mode", "")),
            text_processing_mode=str(value.get("text_processing_mode", "")),
            exclusions=list(value.get("exclusions", [])),
        )

    def to_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "overlays": [asdict(item) for item in self.overlays],
            "repair_mode": self.repair_mode,
            "removal_mask_mode": self.removal_mask_mode,
            "text_processing_mode": self.text_processing_mode,
            "exclusions": self.exclusions,
        }


@dataclass
class WorkspaceDraft:
    """One workspace's persisted draft.

    This is a deliberately empty scaffold for now: ``video_path`` keeps the
    workspace's own video, and ``data`` is an opaque JSON object where each
    feature's content will be added later without changing the file format.
    """

    video_path: str = ""
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "video_path": self.video_path,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, value: dict | None) -> "WorkspaceDraft":
        if not isinstance(value, dict):
            return cls()
        return cls(
            video_path=str(value.get("video_path", "")),
            data=dict(value.get("data", {})),
        )


@dataclass
class Project:
    # ``manual`` workspace keeps the legacy flat fields below for
    # backward compatibility with version-1 .mvtproj files.
    video_path: str = ""
    exclusions: list[dict] = field(default_factory=list)
    segments: list[TranslationSegment] = field(default_factory=list)

    # ``removal`` and ``merge`` drafts live in the same project file.
    # Their contents are added later; the slots are reserved now.
    removal: WorkspaceDraft = field(default_factory=WorkspaceDraft)
    merge: WorkspaceDraft = field(default_factory=WorkspaceDraft)

    def to_dict(self) -> dict:
        return {
            "version": 2,
            "video_path": self.video_path,
            "exclusions": self.exclusions,
            "segments": [item.to_dict() for item in self.segments],
            "removal": self.removal.to_dict(),
            "merge": self.merge.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict) -> "Project":
        return cls(
            video_path=str(value.get("video_path", "")),
            exclusions=list(value.get("exclusions", [])),
            segments=[
                TranslationSegment.from_dict(item)
                for item in value.get("segments", [])
            ],
            removal=WorkspaceDraft.from_dict(value.get("removal")),
            merge=WorkspaceDraft.from_dict(value.get("merge")),
        )
