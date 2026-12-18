from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import cv2
import numpy as np

from .image_similarity import (
    ImageSimilaritySettings,
    compare_images,
    settings_from_legacy_thresholds,
)
from .models import OverlayBox, TranslationSegment
from .ocr_filters import (
    nearest_palette_color_distances,
    sample_ocr_background_pixels,
    sampled_color_palette,
)


LOCAL_REPAIR = "local"
SCENE_FRAME_REPAIR = "scene_frame"
TEXTBOX_FILL = "textbox_fill"
DEFAULT_REPAIR_EXPANSION_PIXELS = 2
MAX_REPAIR_EXPANSION_PIXELS = 64
MASK_ANTIALIAS_RADIUS = 2
LOCAL_REPAIR_CONTEXT_GAP_PIXELS = 6
LOCAL_REPAIR_SOURCE_PAD_PIXELS = 8
MIN_LOCAL_INPAINT_SOURCE_PIXELS = 32
MIN_LOCAL_INPAINT_BOUNDARY_COVERAGE = 0.85
DEFAULT_BEFORE_REFERENCE_CANDIDATES = 8
DEFAULT_AFTER_REFERENCE_CANDIDATES = 8
DEFAULT_REFERENCE_AGREEMENT_PERCENT = 99.5
DEFAULT_REFERENCE_PIXEL_DELTA = 12
REFERENCE_NOISE_BASE_AREA = 9
REFERENCE_NOISE_BASE_FRAME_PIXELS = 1920 * 1080
MIN_REFERENCE_CANDIDATES = 0
MAX_REFERENCE_CANDIDATES = 30
_REFERENCE_CANDIDATE_OFFSETS_SECONDS = (
    0.12,
    0.25,
    0.45,
    0.8,
    1.3,
    2.0,
    3.0,
    4.0,
    5.0,
    6.5,
    8.0,
    10.0,
    12.0,
    15.0,
    18.0,
    22.0,
    26.0,
    31.0,
    37.0,
    44.0,
    52.0,
    61.0,
    71.0,
    82.0,
    94.0,
    107.0,
    121.0,
    136.0,
    152.0,
)
RECTANGLE_MASK = "rectangle"
GLYPH_MASK = "glyph"
TEXTBOX_MODE = "textbox"
WORD_BLOCK_MODE = "word_block"
CHARACTER_MODE = "character"


def infer_text_processing_mode(
    processing_mode: str = "",
    repair_mode: str = "",
    mask_mode: str = "",
) -> str:
    if processing_mode in (WORD_BLOCK_MODE, CHARACTER_MODE):
        return processing_mode
    if processing_mode == TEXTBOX_MODE:
        return WORD_BLOCK_MODE
    if mask_mode == GLYPH_MASK:
        return CHARACTER_MODE
    return WORD_BLOCK_MODE


def normalize_repair_algorithm(
    mode: str,
    fallback: str = LOCAL_REPAIR,
) -> str:
    if mode in (LOCAL_REPAIR, SCENE_FRAME_REPAIR, TEXTBOX_FILL):
        return mode
    if fallback in (LOCAL_REPAIR, SCENE_FRAME_REPAIR, TEXTBOX_FILL):
        return fallback
    return LOCAL_REPAIR


def resolve_repair_options(
    processing_mode: str,
    repair_mode: str,
    mask_mode: str = RECTANGLE_MASK,
    fallback_algorithm: str = LOCAL_REPAIR,
) -> tuple[str, str]:
    selected_mode = infer_text_processing_mode(
        processing_mode,
        repair_mode,
        mask_mode,
    )
    algorithm = normalize_repair_algorithm(repair_mode, fallback_algorithm)
    selected_mask = (
        GLYPH_MASK if selected_mode == CHARACTER_MODE else RECTANGLE_MASK
    )
    return algorithm, selected_mask


def resolve_overlay_repair_options(
    box: OverlayBox,
    segment: TranslationSegment,
    fallback_repair_mode: str,
    fallback_mask_mode: str = RECTANGLE_MASK,
) -> tuple[str, str]:
    return resolve_repair_options(
        box.text_processing_mode or segment.text_processing_mode,
        box.repair_mode or segment.repair_mode or fallback_repair_mode,
        box.removal_mask_mode
        or segment.removal_mask_mode
        or fallback_mask_mode,
        fallback_repair_mode,
    )


@dataclass
class FrameReference:
    left: int
    top: int
    image: np.ndarray
    comparison_mask: np.ndarray | None = None
    timestamp: float | None = None
    phase: str = ""


def estimate_text_style(
    image_bgr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    exclude_rects: tuple[tuple[int, int, int, int], ...] = (),
) -> tuple[tuple[int, int, int] | None, int]:
    height, width = image_bgr.shape[:2]
    x0, x1 = max(0, x0), min(width, x1)
    y0, y1 = max(0, y0), min(height, y1)
    if x1 <= x0 or y1 <= y0:
        return (255, 255, 255), 18

    crop = image_bgr[y0:y1, x0:x1]
    valid_crop = np.ones(crop.shape[:2], dtype=bool)
    for nx0, ny0, nx1, ny1 in exclude_rects:
        if (nx0, ny0, nx1, ny1) == (x0, y0, x1, y1):
            continue
        ix0, iy0 = max(x0, nx0), max(y0, ny0)
        ix1, iy1 = min(x1, nx1), min(y1, ny1)
        if ix0 < ix1 and iy0 < iy1:
            valid_crop[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = False
    if not np.any(valid_crop):
        return None, max(10, min(256, y1 - y0))

    border_pixels = sample_ocr_background_pixels(
        image_bgr,
        (x0, y0, x1, y1),
        neighbor_rects=exclude_rects,
        excluded_sides=("top",),
    )

    if border_pixels.size:
        background = np.median(border_pixels, axis=0)
        background_palette = sampled_color_palette(border_pixels)
        distance = nearest_palette_color_distances(
            crop,
            background_palette,
        )
    else:
        background = np.median(crop[valid_crop], axis=0)
        distance = np.linalg.norm(
            crop.astype(np.float32) - background,
            axis=2,
        )
    valid_distances = distance[valid_crop]
    foreground = valid_crop & (
        distance
        >= max(28.0, float(np.percentile(valid_distances, 65)))
    )
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    background_hsv = cv2.cvtColor(
        np.asarray(background, dtype=np.uint8).reshape(1, 1, 3),
        cv2.COLOR_BGR2HSV,
    )
    background_saturation = float(background_hsv[0, 0, 1])
    chromatic_foreground = hsv[:, :, 1] >= max(
        70.0,
        background_saturation + 30.0,
    )
    chromatic_count = int(chromatic_foreground.sum())
    chromatic_candidates_present = (
        chromatic_count >= max(4, crop.shape[0] * crop.shape[1] // 100)
        and chromatic_count < crop.shape[0] * crop.shape[1] * 0.75
    )
    if int(foreground.sum()) < max(4, crop.shape[0] * crop.shape[1] // 100):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, threshold = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        foreground = threshold > 0
        if foreground.mean() > 0.7:
            foreground = ~foreground
        foreground &= valid_crop

    contrast_foreground_count = int(foreground.sum())
    pixels = crop[foreground]
    candidate_pixels = pixels
    core_pixel_count = 0
    if len(pixels):
        foreground_distances = distance[foreground]
        core_threshold = float(np.percentile(foreground_distances, 75))
        core_mask = foreground & (distance >= core_threshold)
        minimum_core_pixels = max(4, int(foreground.sum() * 0.1))
        if int(core_mask.sum()) >= minimum_core_pixels:
            pixels = crop[core_mask]
            candidate_pixels = pixels
            core_pixel_count = int(core_mask.sum())
    if len(pixels):
        color_bgr = np.median(pixels, axis=0).astype(int)
        selected_pixels = pixels
        text_color = tuple(int(channel) for channel in color_bgr[::-1])

        rows = foreground.sum(axis=1)
        active_rows = np.flatnonzero(rows >= max(1, crop.shape[1] * 0.01))
        glyph_height = (
            int(active_rows[-1] - active_rows[0] + 1)
            if len(active_rows)
            else crop.shape[0]
        )
    else:
        selected_pixels = pixels
        text_color = tuple(int(channel) for channel in background[::-1])
        glyph_height = crop.shape[0]

    font_size = max(10, min(256, glyph_height))
    return text_color, font_size


def _pixel_rect(
    box: OverlayBox,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    source_x, source_y, source_width, source_height = box.source_rect
    x0 = max(0, min(frame_width - 1, round(source_x * frame_width)))
    y0 = max(0, min(frame_height - 1, round(source_y * frame_height)))
    x1 = max(
        x0 + 1,
        min(frame_width, round((source_x + source_width) * frame_width)),
    )
    y1 = max(
        y0 + 1,
        min(frame_height, round((source_y + source_height) * frame_height)),
    )
    return x0, y0, x1, y1


def normalize_repair_expansion_pixels(value: object) -> int:
    try:
        pixels = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        pixels = DEFAULT_REPAIR_EXPANSION_PIXELS
    return max(0, min(MAX_REPAIR_EXPANSION_PIXELS, pixels))


def normalize_reference_candidate_count(
    value: object,
    fallback: int = DEFAULT_BEFORE_REFERENCE_CANDIDATES,
) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        count = fallback
    return max(
        MIN_REFERENCE_CANDIDATES,
        min(MAX_REFERENCE_CANDIDATES, count),
    )


def normalize_reference_agreement_percent(value: object) -> float:
    try:
        percent = float(value)
    except (TypeError, ValueError, OverflowError):
        percent = DEFAULT_REFERENCE_AGREEMENT_PERCENT
    return max(0.0, min(100.0, percent))


def normalize_reference_pixel_delta(value: object) -> int:
    try:
        delta = int(value)
    except (TypeError, ValueError, OverflowError):
        delta = DEFAULT_REFERENCE_PIXEL_DELTA
    return max(0, min(255, delta))


def _reference_candidate_offsets(
    candidate_count: int,
    fps: float,
) -> tuple[float, ...]:
    count = normalize_reference_candidate_count(candidate_count)
    if count == 0:
        return ()
    fps = max(1.0, fps)
    offsets = [1 / fps]
    offsets.extend(_REFERENCE_CANDIDATE_OFFSETS_SECONDS[:count - 1])
    frame_offsets = []
    previous_frame = 0
    for offset in offsets:
        frame_offset = max(previous_frame + 1, round(offset * fps))
        frame_offsets.append(frame_offset / fps)
        previous_frame = frame_offset
    return tuple(frame_offsets)


def _repair_margins_pixels(
    expansion_pixels: int,
) -> tuple[int, int]:
    pixels = normalize_repair_expansion_pixels(expansion_pixels)
    return pixels, pixels


def mask_from_saved_contours(
    rect: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    saved_contours: list[dict] | None,
) -> np.ndarray:
    x0, y0, x1, y1 = (int(value) for value in rect)
    width, height = max(0, x1 - x0), max(0, y1 - y0)
    mask = np.zeros((height, width), dtype=np.uint8)
    if width == 0 or height == 0 or frame_width <= 0 or frame_height <= 0:
        return mask

    outer_contours = []
    hole_contours = []
    pixel_values = []
    for contour in saved_contours or ():
        if not isinstance(contour, dict):
            continue
        try:
            points = np.asarray(contour.get("points"), dtype=np.float32)
            points = points.reshape(-1, 2)
        except (TypeError, ValueError):
            points = np.empty((0, 2), dtype=np.float32)
        if len(points) >= 3 and np.isfinite(points).all():
            pixels = np.empty_like(points, dtype=np.int32)
            pixels[:, 0] = np.rint(points[:, 0] * frame_width - x0)
            pixels[:, 1] = np.rint(points[:, 1] * frame_height - y0)
            target = hole_contours if contour.get("is_hole") else outer_contours
            target.append(pixels.reshape(-1, 1, 2))
        for point in contour.get("pixel_values", ()):
            if not isinstance(point, (list, tuple)) or len(point) < 3:
                continue
            try:
                px = int(round(float(point[0]) * frame_width - x0))
                py = int(round(float(point[1]) * frame_height - y0))
                value = 255 if int(point[2]) > 0 else 0
            except (TypeError, ValueError, OverflowError):
                continue
            if 0 <= px < width and 0 <= py < height:
                pixel_values.append((px, py, value))

    if outer_contours:
        cv2.drawContours(mask, outer_contours, -1, 255, cv2.FILLED)
    if hole_contours:
        cv2.drawContours(mask, hole_contours, -1, 0, cv2.FILLED)
        cv2.drawContours(mask, hole_contours, -1, 255, 1)
    for px, py, value in pixel_values:
        mask[py, px] = value
    return mask


def _saved_contours_cache_key(
    saved_contours: list[dict] | None,
) -> tuple:
    key = []
    for contour in saved_contours or ():
        if not isinstance(contour, dict):
            continue
        points = []
        for point in contour.get("points", ()):
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                points.append((float(point[0]), float(point[1])))
            except (TypeError, ValueError, OverflowError):
                continue
        pixel_values = []
        for point in contour.get("pixel_values", ()):
            if not isinstance(point, (list, tuple)) or len(point) < 3:
                continue
            try:
                pixel_values.append(
                    (
                        float(point[0]),
                        float(point[1]),
                        255 if int(point[2]) > 0 else 0,
                    )
                )
            except (TypeError, ValueError, OverflowError):
                continue
        key.append(
            (
                bool(contour.get("is_hole", False)),
                tuple(points),
                tuple(pixel_values),
            )
        )
    return tuple(key)


@lru_cache(maxsize=512)
def _cached_saved_contour_mask(
    rect: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    contours_key: tuple,
) -> np.ndarray:
    saved_contours = [
        {
            "is_hole": is_hole,
            "points": points,
            "pixel_values": pixel_values,
        }
        for is_hole, points, pixel_values in contours_key
    ]
    mask = mask_from_saved_contours(
        rect,
        frame_width,
        frame_height,
        saved_contours,
    )
    mask.setflags(write=False)
    return mask


@lru_cache(maxsize=256)
def _cached_glyph_repair_mask(
    rect: tuple[int, int, int, int],
    source_rect: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    margin_x: int,
    margin_y: int,
    box_id: str,
    box_contours: tuple,
    protected_contours: tuple,
) -> np.ndarray:
    x0, y0, x1, y1 = rect
    sx0, sy0, sx1, sy1 = source_rect
    source_mask = _cached_saved_contour_mask(
        source_rect,
        frame_width,
        frame_height,
        box_contours,
    )
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    offset_x, offset_y = sx0 - x0, sy0 - y0
    mask[
        offset_y:offset_y + (sy1 - sy0),
        offset_x:offset_x + (sx1 - sx0),
    ] = source_mask
    base_mask = mask.copy()
    if margin_x or margin_y:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (margin_x * 2 + 1, margin_y * 2 + 1),
        )
        mask = cv2.dilate(mask, kernel, iterations=1)

    for neighbor_id, neighbor_rect, neighbor_contours in protected_contours:
        if neighbor_id == box_id:
            continue
        nx0, ny0, nx1, ny1 = neighbor_rect
        ix0, iy0 = max(x0, nx0), max(y0, ny0)
        ix1, iy1 = min(x1, nx1), min(y1, ny1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        neighbor_mask = _cached_saved_contour_mask(
            neighbor_rect,
            frame_width,
            frame_height,
            neighbor_contours,
        )
        target_slice = (
            slice(iy0 - y0, iy1 - y0),
            slice(ix0 - x0, ix1 - x0),
        )
        neighbor_slice = (
            slice(iy0 - ny0, iy1 - ny0),
            slice(ix0 - nx0, ix1 - nx0),
        )
        expanded_region = mask[target_slice]
        neighbor_glyphs = neighbor_mask[neighbor_slice] > 0
        current_glyphs = base_mask[target_slice] > 0
        expanded_region[neighbor_glyphs & ~current_glyphs] = 0

    mask.setflags(write=False)
    return mask


def repair_region_rect(
    box: OverlayBox,
    frame_width: int,
    frame_height: int,
    repair_mode: str,
    mask_mode: str = RECTANGLE_MASK,
    expansion_pixels: int = DEFAULT_REPAIR_EXPANSION_PIXELS,
    antialias_padding_pixels: int = 0,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = _pixel_rect(box, frame_width, frame_height)
    margin_x, margin_y = _repair_margins_pixels(expansion_pixels)
    antialias_padding_pixels = max(0, int(antialias_padding_pixels))
    return (
        max(0, x0 - margin_x - antialias_padding_pixels),
        max(0, y0 - margin_y - antialias_padding_pixels),
        min(frame_width, x1 + margin_x + antialias_padding_pixels),
        min(frame_height, y1 + margin_y + antialias_padding_pixels),
    )


def _build_overlay_mask(
    frame_bgr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    mask_mode: str,
    expected_color: tuple[int, int, int] | None = None,
    saved_contours: list[dict] | None = None,
) -> np.ndarray:
    height, width = y1 - y0, x1 - x0
    if mask_mode != GLYPH_MASK:
        return np.full((height, width), 255, dtype=np.uint8)
    if saved_contours is not None:
        return _cached_saved_contour_mask(
            (x0, y0, x1, y1),
            frame_bgr.shape[1],
            frame_bgr.shape[0],
            _saved_contours_cache_key(saved_contours),
        )

    crop = frame_bgr[y0:y1, x0:x1]
    pad = max(2, min(8, height // 5))
    border = []
    if y0 > 0:
        border.append(frame_bgr[max(0, y0 - pad):y0, x0:x1])
    if y1 < frame_bgr.shape[0]:
        border.append(frame_bgr[y1:min(frame_bgr.shape[0], y1 + pad), x0:x1])
    if x0 > 0:
        border.append(frame_bgr[y0:y1, max(0, x0 - pad):x0])
    if x1 < frame_bgr.shape[1]:
        border.append(frame_bgr[y0:y1, x1:min(frame_bgr.shape[1], x1 + pad)])
    background_pixels = (
        np.concatenate([part.reshape(-1, 3) for part in border], axis=0)
        if border
        else crop.reshape(-1, 3)
    )
    background = np.median(background_pixels, axis=0)
    distance = np.linalg.norm(crop.astype(np.float32) - background, axis=2)
    threshold = max(20.0, float(np.percentile(distance, 55)))
    mask = np.where(distance >= threshold, 255, 0).astype(np.uint8)
    if expected_color is not None:
        expected_bgr = np.asarray(expected_color[::-1], dtype=np.float32)
        text_distance = np.linalg.norm(
            crop.astype(np.float32) - expected_bgr,
            axis=2,
        )
        color_mask = np.where(text_distance <= 55.0, 255, 0).astype(
            np.uint8
        )
        color_count = int(np.count_nonzero(color_mask))
        minimum_color_pixels = max(4, crop.shape[0] * crop.shape[1] // 500)
        if (
            color_count >= minimum_color_pixels
            and color_count < crop.shape[0] * crop.shape[1] * 0.75
        ):
            mask = color_mask
    if not np.any(mask) or np.mean(mask > 0) >= 0.85:
        return np.zeros((height, width), dtype=np.uint8)
    return mask


def _exclude_neighbor_glyphs_from_expansion(
    frame_bgr: np.ndarray,
    box: OverlayBox,
    rect: tuple[int, int, int, int],
    mask: np.ndarray,
    base_mask: np.ndarray,
    protected_overlays: list[OverlayBox],
    glyph_mask_cache: dict[
        str,
        tuple[tuple[int, int, int, int], np.ndarray],
    ],
) -> np.ndarray:
    x0, y0, x1, y1 = rect
    for neighbor in protected_overlays:
        if neighbor.overlay_id == box.overlay_id:
            continue
        cached = glyph_mask_cache.get(neighbor.overlay_id)
        if cached is None:
            neighbor_rect = _pixel_rect(
                neighbor,
                frame_bgr.shape[1],
                frame_bgr.shape[0],
            )
            nx0, ny0, nx1, ny1 = neighbor_rect
            neighbor_mask = _build_overlay_mask(
                frame_bgr,
                nx0,
                ny0,
                nx1,
                ny1,
                GLYPH_MASK,
                neighbor.text_color,
                neighbor.source_mask_contours,
            )
            cached = (neighbor_rect, neighbor_mask)
            glyph_mask_cache[neighbor.overlay_id] = cached
        (nx0, ny0, nx1, ny1), neighbor_mask = cached
        ix0, iy0 = max(x0, nx0), max(y0, ny0)
        ix1, iy1 = min(x1, nx1), min(y1, ny1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue

        target_slice = (
            slice(iy0 - y0, iy1 - y0),
            slice(ix0 - x0, ix1 - x0),
        )
        neighbor_slice = (
            slice(iy0 - ny0, iy1 - ny0),
            slice(ix0 - nx0, ix1 - nx0),
        )
        expanded_region = mask[target_slice]
        neighbor_glyphs = neighbor_mask[neighbor_slice] > 0
        current_glyphs = base_mask[target_slice] > 0
        expanded_region[neighbor_glyphs & ~current_glyphs] = 0
    return mask


def overlay_repair_mask(
    frame_bgr: np.ndarray,
    box: OverlayBox,
    mask_mode: str,
    repair_mode: str = LOCAL_REPAIR,
    expansion_pixels: int = DEFAULT_REPAIR_EXPANSION_PIXELS,
    protected_overlays: list[OverlayBox] | None = None,
    glyph_mask_cache: dict[
        str,
        tuple[tuple[int, int, int, int], np.ndarray],
    ] | None = None,
    antialias_padding_pixels: int = 0,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    frame_height, frame_width = frame_bgr.shape[:2]
    rect = repair_region_rect(
        box,
        frame_width,
        frame_height,
        repair_mode,
        mask_mode,
        expansion_pixels,
        antialias_padding_pixels,
    )
    x0, y0, x1, y1 = rect
    if mask_mode == GLYPH_MASK:
        sx0, sy0, sx1, sy1 = _pixel_rect(box, frame_width, frame_height)
        if (
            box.source_mask_contours is not None
            and all(
                overlay.source_mask_contours is not None
                for overlay in protected_overlays or ()
            )
        ):
            protected_contours = tuple(
                (
                    overlay.overlay_id,
                    _pixel_rect(overlay, frame_width, frame_height),
                    _saved_contours_cache_key(
                        overlay.source_mask_contours
                    ),
                )
                for overlay in protected_overlays or ()
            )
            margin_x, margin_y = _repair_margins_pixels(
                expansion_pixels
            )
            margin_x += max(0, int(antialias_padding_pixels))
            margin_y += max(0, int(antialias_padding_pixels))
            mask = _cached_glyph_repair_mask(
                rect,
                (sx0, sy0, sx1, sy1),
                frame_width,
                frame_height,
                margin_x,
                margin_y,
                box.overlay_id,
                _saved_contours_cache_key(box.source_mask_contours),
                protected_contours,
            )
            if glyph_mask_cache is not None:
                source_mask = _cached_saved_contour_mask(
                    (sx0, sy0, sx1, sy1),
                    frame_width,
                    frame_height,
                    _saved_contours_cache_key(
                        box.source_mask_contours
                    ),
                )
                glyph_mask_cache.setdefault(
                    box.overlay_id,
                    ((sx0, sy0, sx1, sy1), source_mask),
                )
            return rect, mask
        source_mask = _build_overlay_mask(
            frame_bgr,
            sx0,
            sy0,
            sx1,
            sy1,
            mask_mode,
            box.text_color,
            box.source_mask_contours,
        )
        if glyph_mask_cache is not None:
            glyph_mask_cache.setdefault(
                box.overlay_id,
                ((sx0, sy0, sx1, sy1), source_mask),
            )
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        offset_x, offset_y = sx0 - x0, sy0 - y0
        mask[
            offset_y:offset_y + (sy1 - sy0),
            offset_x:offset_x + (sx1 - sx0),
        ] = source_mask
        base_mask = mask.copy()
        margin_x, margin_y = _repair_margins_pixels(expansion_pixels)
        margin_x += max(0, int(antialias_padding_pixels))
        margin_y += max(0, int(antialias_padding_pixels))
        if margin_x or margin_y:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (margin_x * 2 + 1, margin_y * 2 + 1),
            )
            mask = cv2.dilate(mask, kernel, iterations=1)
        if protected_overlays:
            mask = _exclude_neighbor_glyphs_from_expansion(
                frame_bgr,
                box,
                rect,
                mask,
                base_mask,
                protected_overlays,
                glyph_mask_cache if glyph_mask_cache is not None else {},
            )
    else:
        mask = _build_overlay_mask(
            frame_bgr,
            x0,
            y0,
            x1,
            y1,
            mask_mode,
            saved_contours=box.source_mask_contours,
        )
    return rect, mask


def _glyph_component_repair_masks(
    frame_bgr: np.ndarray,
    box: OverlayBox,
    rect: tuple[int, int, int, int],
    expansion_pixels: int,
    protected_overlays: list[OverlayBox],
    glyph_mask_cache: dict[
        str,
        tuple[tuple[int, int, int, int], np.ndarray],
    ],
    cancel_check: Callable[[], bool] | None = None,
    antialias_padding_pixels: int = 0,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    x0, y0, x1, y1 = rect
    cached = glyph_mask_cache.get(box.overlay_id)
    if cached is None:
        source_rect = _pixel_rect(
            box,
            frame_bgr.shape[1],
            frame_bgr.shape[0],
        )
        sx0, sy0, sx1, sy1 = source_rect
        source_mask = _build_overlay_mask(
            frame_bgr,
            sx0,
            sy0,
            sx1,
            sy1,
            GLYPH_MASK,
            box.text_color,
            box.source_mask_contours,
        )
        cached = (source_rect, source_mask)
        glyph_mask_cache[box.overlay_id] = cached

    (sx0, sy0, sx1, sy1), source_mask = cached
    source_components = cv2.connectedComponentsWithStats(
        (source_mask > 0).astype(np.uint8),
        connectivity=8,
    )[1]
    component_count = int(source_components.max())
    all_glyphs = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    source_offset_x, source_offset_y = sx0 - x0, sy0 - y0
    all_glyphs[
        source_offset_y:source_offset_y + (sy1 - sy0),
        source_offset_x:source_offset_x + (sx1 - sx0),
    ] = source_mask
    if component_count == 0:
        return [], all_glyphs

    margin_x, margin_y = _repair_margins_pixels(expansion_pixels)
    margin_x += max(0, int(antialias_padding_pixels))
    margin_y += max(0, int(antialias_padding_pixels))
    kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (margin_x * 2 + 1, margin_y * 2 + 1),
        )
        if margin_x or margin_y
        else None
    )
    component_masks = []
    for label in range(1, component_count + 1):
        if cancel_check is not None and cancel_check():
            return [], all_glyphs
        component_source = np.where(
            source_components == label,
            255,
            0,
        ).astype(np.uint8)
        component_core = np.zeros_like(all_glyphs)
        component_core[
            source_offset_y:source_offset_y + (sy1 - sy0),
            source_offset_x:source_offset_x + (sx1 - sx0),
        ] = component_source
        expanded = (
            cv2.dilate(component_core, kernel, iterations=1)
            if kernel is not None
            else component_core.copy()
        )
        expanded[(all_glyphs > 0) & (component_core == 0)] = 0
        expanded = _exclude_neighbor_glyphs_from_expansion(
            frame_bgr,
            box,
            rect,
            expanded,
            component_core,
            protected_overlays,
            glyph_mask_cache,
        )
        if np.any(expanded):
            component_masks.append((expanded, component_core))
    return component_masks, all_glyphs


def _local_inpaint_domain_mask(
    target_mask: np.ndarray,
    protected_context: np.ndarray,
) -> np.ndarray | None:
    target = target_mask > 0
    if not np.any(target):
        return None

    target_u8 = target.astype(np.uint8)
    boundary_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3),
    )
    boundary = target & (
        cv2.erode(target_u8, boundary_kernel, iterations=1) == 0
    )
    boundary_count = max(1, int(np.count_nonzero(boundary)))
    allowed_sources = ~target & (protected_context == 0)
    if not np.any(allowed_sources):
        return None

    distance_to_target = cv2.distanceTransform(
        (~target).astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )
    distance_to_source = cv2.distanceTransform(
        (~allowed_sources).astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )
    source_distances = np.ceil(
        distance_to_target[allowed_sources]
    ).astype(np.int32)
    boundary_source_distances = np.ceil(
        distance_to_source[boundary]
    ).astype(np.int32)

    if source_distances.size >= MIN_LOCAL_INPAINT_SOURCE_PIXELS:
        source_band = int(np.partition(
            source_distances,
            MIN_LOCAL_INPAINT_SOURCE_PIXELS - 1,
        )[MIN_LOCAL_INPAINT_SOURCE_PIXELS - 1])
    else:
        source_band = int(source_distances.max())

    required_boundary_pixels = int(np.ceil(
        boundary_count * MIN_LOCAL_INPAINT_BOUNDARY_COVERAGE
    ))
    if boundary_source_distances.size >= required_boundary_pixels:
        coverage_band = int(np.partition(
            boundary_source_distances,
            required_boundary_pixels - 1,
        )[required_boundary_pixels - 1])
    else:
        coverage_band = int(boundary_source_distances.max())

    band_pixels = max(1, source_band, coverage_band)
    allowed_sources &= distance_to_target <= band_pixels
    domain_mask = np.full(target.shape, 255, dtype=np.uint8)
    domain_mask[allowed_sources] = 0
    return domain_mask


def _nearest_safe_source_domain_mask(
    target_mask: np.ndarray,
    protected_context: np.ndarray,
) -> np.ndarray | None:
    target = target_mask > 0
    if not np.any(target):
        return None

    allowed_sources = ~target & (protected_context == 0)
    if not np.any(allowed_sources):
        return None

    distance_to_target = cv2.distanceTransform(
        (~target).astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )
    nearest_distance = float(distance_to_target[allowed_sources].min())
    source_band = int(np.ceil(nearest_distance)) + 2
    allowed_sources &= distance_to_target <= source_band

    domain_mask = np.full(target.shape, 255, dtype=np.uint8)
    domain_mask[allowed_sources] = 0
    return domain_mask


def _inpaint_selected_source_domain(
    image_bgr: np.ndarray,
    target_mask: np.ndarray,
    protected_context: np.ndarray,
    source_domain_mask: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, int, int] | None:
    target = target_mask > 0
    selected_sources = source_domain_mask == 0
    bounds_mask = target | selected_sources
    points = np.argwhere(bounds_mask)
    if not len(points):
        return None

    top = int(points[:, 0].min())
    bottom = int(points[:, 0].max()) + 1
    left = int(points[:, 1].min())
    right = int(points[:, 1].max()) + 1
    crop = (slice(top, bottom), slice(left, right))
    target_crop = target[crop]
    inpaint_mask = np.where(
        target_crop | (protected_context[crop] > 0),
        255,
        0,
    ).astype(np.uint8)
    inpainted_crop = cv2.inpaint(
        image_bgr[crop],
        inpaint_mask,
        radius,
        cv2.INPAINT_NS,
    )
    repaired_crop = image_bgr[crop].copy()
    repaired_crop[target_crop] = inpainted_crop[target_crop]
    return repaired_crop, left, top


def _inpaint_from_local_sources(
    image_bgr: np.ndarray,
    target_mask: np.ndarray,
    protected_context: np.ndarray,
    radius: float,
    fallback_frame: np.ndarray | None = None,
    fallback_origin: tuple[int, int] | None = None,
    fallback_protected_context: np.ndarray | None = None,
) -> np.ndarray | None:
    domain_mask = _local_inpaint_domain_mask(
        target_mask,
        protected_context,
    )
    if domain_mask is None:
        if (
            fallback_frame is None
            or fallback_origin is None
            or fallback_protected_context is None
        ):
            return None
        origin_x, origin_y = fallback_origin
        height, width = target_mask.shape
        fallback_target = np.zeros(
            fallback_frame.shape[:2],
            dtype=np.uint8,
        )
        fallback_target[
            origin_y:origin_y + height,
            origin_x:origin_x + width,
        ] = target_mask
        fallback_protected = fallback_protected_context.copy()
        fallback_protected[fallback_target > 0] = 0
        domain_mask = _nearest_safe_source_domain_mask(
            fallback_target,
            fallback_protected,
        )
        if domain_mask is None:
            return None
        fallback_repair = _inpaint_selected_source_domain(
            fallback_frame,
            fallback_target,
            fallback_protected,
            domain_mask,
            radius,
        )
        if fallback_repair is None:
            return None
        fallback_crop, crop_left, crop_top = fallback_repair
        target_y, target_x = np.nonzero(target_mask)
        repaired = image_bgr.copy()
        repaired[target_y, target_x] = fallback_crop[
            origin_y + target_y - crop_top,
            origin_x + target_x - crop_left,
        ]
        return repaired
    local_repair = _inpaint_selected_source_domain(
        image_bgr,
        target_mask,
        protected_context,
        domain_mask,
        radius,
    )
    if local_repair is None:
        return None
    repaired_crop, crop_left, crop_top = local_repair
    target_y, target_x = np.nonzero(target_mask)
    repaired = image_bgr.copy()
    repaired[target_y, target_x] = repaired_crop[
        target_y - crop_top,
        target_x - crop_left,
    ]
    return repaired


def _inpaint_glyph_components(
    source_roi: np.ndarray,
    destination_roi: np.ndarray,
    component_masks: list[np.ndarray],
    protected_context: np.ndarray,
    radius: float,
    pad: int,
    cancel_check: Callable[[], bool] | None = None,
    fallback_frame: np.ndarray | None = None,
    fallback_protected_context: np.ndarray | None = None,
    fallback_origin: tuple[int, int] | None = None,
) -> bool:
    for component_mask in component_masks:
        if cancel_check is not None and cancel_check():
            return False
        points = np.argwhere(component_mask > 0)
        if not len(points):
            continue
        top = max(0, int(points[:, 0].min()) - pad)
        bottom = min(
            source_roi.shape[0],
            int(points[:, 0].max()) + 1 + pad,
        )
        left = max(0, int(points[:, 1].min()) - pad)
        right = min(
            source_roi.shape[1],
            int(points[:, 1].max()) + 1 + pad,
        )
        crop = (slice(top, bottom), slice(left, right))
        mask_crop = component_mask[crop]
        inpainted = _inpaint_from_local_sources(
            source_roi[crop],
            mask_crop,
            protected_context[crop],
            radius,
            fallback_frame,
            (
                fallback_origin[0] + left,
                fallback_origin[1] + top,
            )
            if fallback_origin is not None
            else None,
            fallback_protected_context,
        )
        if inpainted is None:
            continue
        target = destination_roi[crop]
        target[mask_crop > 0] = inpainted[mask_crop > 0]
    return True


def _contains_recognized_text(
    image_bgr: np.ndarray,
    initialize_engine: bool,
) -> bool:
    try:
        from .tasks import (
            _OCR_ENGINES,
            _OCR_ENGINE_LOCK,
            _OCR_INFERENCE_LOCK,
            _low_contrast_ocr_image,
            _get_ocr_engine,
        )

        with _OCR_ENGINE_LOCK:
            engines = tuple(_OCR_ENGINES.values())
        if not engines:
            if not initialize_engine:
                return True
            engine, _ = _get_ocr_engine(False)
        else:
            engine = engines[0]
        sample = image_bgr
        if min(sample.shape[:2]) < 64:
            sample = cv2.resize(
                sample,
                None,
                fx=2.0,
                fy=2.0,
                interpolation=cv2.INTER_CUBIC,
            )
        with _OCR_INFERENCE_LOCK:
            result, _ = engine(sample)
        if result:
            return True
        enhanced = _low_contrast_ocr_image(sample)
        if enhanced is None:
            return False
        with _OCR_INFERENCE_LOCK:
            result, _ = engine(enhanced)
        return bool(result)
    except Exception:
        return True


def _reject_candidate_outliers(
    image_bgr: np.ndarray,
    target_rect: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> np.ndarray | None:
    x0, y0, x1, y1 = target_rect
    x0 = max(0, min(image_bgr.shape[1], x0))
    x1 = max(0, min(image_bgr.shape[1], x1))
    y0 = max(0, min(image_bgr.shape[0], y0))
    y1 = max(0, min(image_bgr.shape[0], y1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return image_bgr

    lab_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lab = lab_image[y0:y1, x0:x1]
    kernel_size = 5 if min(lab.shape[:2]) >= 5 else 3
    local_median = cv2.medianBlur(lab, kernel_size)
    color_delta = np.linalg.norm(
        lab.astype(np.float32) - local_median.astype(np.float32),
        axis=2,
    )
    delta_image = np.clip(color_delta, 0, 255).astype(np.uint8)
    local_texture = cv2.medianBlur(delta_image, kernel_size)
    local_threshold = np.maximum(
        18.0,
        local_texture.astype(np.float32) * 2.5 + 12.0,
    )

    border_parts = [
        lab_image[:y0, :, :].reshape(-1, 3),
        lab_image[y1:, :, :].reshape(-1, 3),
        lab_image[y0:y1, :x0, :].reshape(-1, 3),
        lab_image[y0:y1, x1:, :].reshape(-1, 3),
    ]
    border_parts = [part for part in border_parts if part.size]
    if border_parts:
        border_pixels = np.concatenate(border_parts, axis=0).astype(np.float32)
        border_median = np.median(border_pixels, axis=0)
        border_delta = np.linalg.norm(
            border_pixels - border_median,
            axis=1,
        )
        border_texture = float(np.median(border_delta))
        border_threshold = max(28.0, border_texture * 3.0 + 16.0)
        background_delta = np.linalg.norm(
            lab.astype(np.float32) - border_median,
            axis=2,
        )
        suspicious = (color_delta > local_threshold) | (
            background_delta > border_threshold
        )
    else:
        suspicious = color_delta > local_threshold
    if not np.any(suspicious):
        return image_bgr

    noise_area_limit = max(
        1,
        round(
            REFERENCE_NOISE_BASE_AREA
            * (frame_width * frame_height)
            / REFERENCE_NOISE_BASE_FRAME_PIXELS
        ),
    )
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        suspicious.astype(np.uint8),
        connectivity=8,
    )
    noise_mask = np.zeros(suspicious.shape, dtype=np.uint8)
    for label in range(1, component_count):
        component_area = int(stats[label, cv2.CC_STAT_AREA])
        if component_area > noise_area_limit:
            return None
        noise_mask[labels == label] = 255

    cleaned = image_bgr.copy()
    target = cleaned[y0:y1, x0:x1]
    repaired_target = _inpaint_from_local_sources(
        target,
        noise_mask,
        np.zeros_like(noise_mask),
        3,
    )
    if repaired_target is None:
        return image_bgr
    target[noise_mask > 0] = repaired_target[noise_mask > 0]
    return cleaned


def _comparison_valid_mask(
    crop_shape: tuple[int, ...],
    overlays: list[OverlayBox],
    frame_width: int,
    frame_height: int,
    crop_left: int,
    crop_top: int,
    excluded_overlay_id: str,
    mask_mode: str,
    expansion_pixels: int,
    frame_bgr: np.ndarray | None = None,
) -> np.ndarray:
    valid = np.full(crop_shape[:2], 255, dtype=np.uint8)
    for overlay in overlays:
        if overlay.overlay_id == excluded_overlay_id:
            continue
        if frame_bgr is None:
            x0, y0, x1, y1 = repair_region_rect(
                overlay,
                frame_width,
                frame_height,
                SCENE_FRAME_REPAIR,
                mask_mode,
                expansion_pixels,
            )
            x0 = max(0, x0 - 2 - crop_left)
            y0 = max(0, y0 - 2 - crop_top)
            x1 = min(crop_shape[1], x1 + 2 - crop_left)
            y1 = min(crop_shape[0], y1 + 2 - crop_top)
            if x1 > x0 and y1 > y0:
                valid[y0:y1, x0:x1] = 0
            continue

        rect, repair_mask = overlay_repair_mask(
            frame_bgr,
            overlay,
            mask_mode,
            SCENE_FRAME_REPAIR,
            expansion_pixels,
            overlays,
        )
        x0, y0, x1, y1 = rect
        ix0, iy0 = max(crop_left, x0), max(crop_top, y0)
        ix1 = min(crop_left + crop_shape[1], x1)
        iy1 = min(crop_top + crop_shape[0], y1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        target = valid[
            iy0 - crop_top:iy1 - crop_top,
            ix0 - crop_left:ix1 - crop_left,
        ]
        source = repair_mask[
            iy0 - y0:iy1 - y0,
            ix0 - x0:ix1 - x0,
        ]
        invalid = cv2.dilate(
            (source > 0).astype(np.uint8),
            np.ones((5, 5), dtype=np.uint8),
            iterations=1,
        )
        target[invalid > 0] = 0
    return valid


def find_neighbor_references(
    video_path: str,
    segment: TranslationSegment,
    box: OverlayBox,
    frame_width: int,
    frame_height: int,
    duration: float,
    initialize_ocr: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
    mask_mode: str = RECTANGLE_MASK,
    expansion_pixels: int = DEFAULT_REPAIR_EXPANSION_PIXELS,
    include_before: bool = True,
    include_after: bool = True,
    before_candidate_count: int = DEFAULT_BEFORE_REFERENCE_CANDIDATES,
    after_candidate_count: int = DEFAULT_AFTER_REFERENCE_CANDIDATES,
    cancel_check: Callable[[], bool] | None = None,
) -> list[FrameReference]:
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        return []
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
        fps = max(1.0, fps)
        before_offsets = _reference_candidate_offsets(
            before_candidate_count,
            fps,
        )
        after_offsets = _reference_candidate_offsets(
            after_candidate_count,
            fps,
        )
        track_start = max(
            segment.start,
            segment.start if box.start_time is None else box.start_time,
        )
        segment_end = duration if segment.end is None else min(duration, segment.end)
        track_end = min(
            segment_end,
            segment_end if box.end_time is None else box.end_time,
        )
        sample_times = []
        if include_before:
            sample_times.extend(
                track_start - offset
                for offset in before_offsets
            )
        if include_after:
            sample_times.extend(
                track_end + offset
                for offset in after_offsets
            )

        text_x0, text_y0, text_x1, text_y1 = _pixel_rect(
            box,
            frame_width,
            frame_height,
        )
        x0, y0, x1, y1 = repair_region_rect(
            box,
            frame_width,
            frame_height,
            SCENE_FRAME_REPAIR,
            mask_mode,
            expansion_pixels,
        )
        pad = max(8, min(28, round((y1 - y0) * 0.6)))
        left = max(0, x0 - pad)
        top = max(0, y0 - pad)
        right = min(frame_width, x1 + pad)
        bottom = min(frame_height, y1 + pad)
        references: list[FrameReference] = []
        seen_frames: set[int] = set()
        candidates = []
        for timestamp in sample_times:
            if timestamp < 0 or timestamp > duration:
                continue
            if track_start <= timestamp < track_end:
                continue
            frame_index = round(timestamp * fps)
            if frame_index in seen_frames:
                continue
            seen_frames.add(frame_index)
            candidates.append(timestamp)

        total_candidates = len(candidates)
        for index, timestamp in enumerate(candidates, 1):
            if cancel_check is not None and cancel_check():
                return references
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            success, frame = capture.read()
            if cancel_check is not None and cancel_check():
                return references
            if not success:
                if progress_callback is not None:
                    progress_callback(index, total_candidates)
                continue
            if frame.shape[1] != frame_width or frame.shape[0] != frame_height:
                frame = cv2.resize(frame, (frame_width, frame_height))
            contains_text = _contains_recognized_text(
                frame[text_y0:text_y1, text_x0:text_x1],
                initialize_ocr,
            )
            if cancel_check is not None and cancel_check():
                return references
            if contains_text:
                if progress_callback is not None:
                    progress_callback(index, total_candidates)
                continue
            reference_image = frame[top:bottom, left:right].copy()
            reference_image = _reject_candidate_outliers(
                reference_image,
                (x0 - left, y0 - top, x1 - left, y1 - top),
                frame_width,
                frame_height,
            )
            if cancel_check is not None and cancel_check():
                return references
            if reference_image is None:
                if progress_callback is not None:
                    progress_callback(index, total_candidates)
                continue
            active_overlays = [
                overlay
                for overlay in segment.overlays
                if (overlay.start_time is None or overlay.start_time <= timestamp)
                and (overlay.end_time is None or timestamp < overlay.end_time)
            ]
            comparison_mask = _comparison_valid_mask(
                reference_image.shape,
                active_overlays,
                frame_width,
                frame_height,
                left,
                top,
                box.overlay_id,
                mask_mode,
                expansion_pixels,
                frame,
            )
            references.append(
                FrameReference(
                    left,
                    top,
                    reference_image,
                    comparison_mask,
                    timestamp,
                    "before" if timestamp < track_start else "after",
                )
            )
            if progress_callback is not None:
                progress_callback(index, total_candidates)
        return references
    finally:
        capture.release()


def _context_difference(
    current: np.ndarray,
    reference: np.ndarray,
    mask_rect: tuple[int, int, int, int],
    current_valid_mask: np.ndarray | None = None,
    reference_valid_mask: np.ndarray | None = None,
    agreement_percent: float = DEFAULT_REFERENCE_AGREEMENT_PERCENT,
    pixel_delta: int = DEFAULT_REFERENCE_PIXEL_DELTA,
    similarity_settings: ImageSimilaritySettings | None = None,
    frame_area_pixels: int | None = None,
) -> float:
    if current.shape != reference.shape:
        return float("inf")
    x0, y0, x1, y1 = mask_rect
    band = max(3, min(10, min(current.shape[:2]) // 5))
    ring_mask = np.zeros(current.shape[:2], dtype=np.uint8)
    ring_mask[:band, :] = 255
    ring_mask[-band:, :] = 255
    ring_mask[:, :band] = 255
    ring_mask[:, -band:] = 255
    ring_mask[max(0, y0 - 2):min(current.shape[0], y1 + 2),
              max(0, x0 - 2):min(current.shape[1], x1 + 2)] = 0
    valid = ring_mask > 0
    ring_count = int(np.count_nonzero(valid))
    if ring_count < 128:
        return float("inf")
    if current_valid_mask is not None:
        if current_valid_mask.shape != valid.shape:
            return float("inf")
        valid &= current_valid_mask > 0
    if reference_valid_mask is not None:
        if reference_valid_mask.shape != valid.shape:
            return float("inf")
        valid &= reference_valid_mask > 0
    available_count = int(np.count_nonzero(valid))
    if available_count < max(128, round(ring_count * 0.75)):
        return float("inf")
    side_regions = (
        (slice(0, band), slice(None)),
        (slice(-band, None), slice(None)),
        (slice(None), slice(0, band)),
        (slice(None), slice(-band, None)),
    )
    for side_region in side_regions:
        side_mask = ring_mask[side_region]
        side_valid = valid[side_region]
        side_count = int(np.count_nonzero(side_mask))
        available_side_count = int(np.count_nonzero(side_valid))
        if available_side_count < max(8, round(side_count * 0.25)):
            return float("inf")
    settings = similarity_settings or settings_from_legacy_thresholds(
        agreement_percent,
        pixel_delta,
    )
    comparison = compare_images(
        reference,
        current,
        valid,
        frame_area_pixels=frame_area_pixels,
        settings=settings,
    )
    if not comparison.is_same:
        return float("inf")
    return (
        comparison.percentile_95
        + comparison.total_difference_ratio * 255.0
    )


def select_suitable_reference(
    frame_bgr: np.ndarray,
    box: OverlayBox,
    references: list[FrameReference],
    overlays: list[OverlayBox] | None = None,
    mask_mode: str = RECTANGLE_MASK,
    expansion_pixels: int = DEFAULT_REPAIR_EXPANSION_PIXELS,
    agreement_percent: float = DEFAULT_REFERENCE_AGREEMENT_PERCENT,
    pixel_delta: int = DEFAULT_REFERENCE_PIXEL_DELTA,
    similarity_settings: ImageSimilaritySettings | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> FrameReference | None:
    if not references:
        return None
    agreement_percent = normalize_reference_agreement_percent(
        agreement_percent
    )
    pixel_delta = normalize_reference_pixel_delta(pixel_delta)

    frame_height, frame_width = frame_bgr.shape[:2]
    (x0, y0, x1, y1), _ = overlay_repair_mask(
        frame_bgr,
        box,
        mask_mode,
        SCENE_FRAME_REPAIR,
        expansion_pixels,
    )
    if x1 <= x0 or y1 <= y0:
        return None

    pad = max(8, min(28, round((y1 - y0) * 0.6)))
    left = max(0, x0 - pad)
    top = max(0, y0 - pad)
    right = min(frame_width, x1 + pad)
    bottom = min(frame_height, y1 + pad)
    roi = frame_bgr[top:bottom, left:right]
    mask_rect = (x0 - left, y0 - top, x1 - left, y1 - top)
    comparison_mask = _comparison_valid_mask(
        roi.shape,
        overlays or [box],
        frame_width,
        frame_height,
        left,
        top,
        box.overlay_id,
        mask_mode,
        expansion_pixels,
        frame_bgr,
    )

    best_reference = None
    best_difference = float("inf")
    for reference in references:
        if cancel_check is not None and cancel_check():
            return None
        difference = _context_difference(
            roi,
            reference.image,
            mask_rect,
            comparison_mask,
            reference.comparison_mask,
            agreement_percent,
            pixel_delta,
            similarity_settings,
            frame_width * frame_height,
        )
        if difference >= best_difference or not np.isfinite(difference):
            continue
        ref_x = x0 - reference.left
        ref_y = y0 - reference.top
        patch = reference.image[
            ref_y:ref_y + (y1 - y0),
            ref_x:ref_x + (x1 - x0),
        ]
        if patch.shape[:2] != (y1 - y0, x1 - x0):
            continue
        best_reference = reference
        best_difference = difference
    return best_reference


def _repair_frame_hard(
    frame_bgr: np.ndarray,
    overlays: list[OverlayBox],
    mode: str = LOCAL_REPAIR,
    references: dict[str, list[FrameReference]] | None = None,
    mask_mode: str = RECTANGLE_MASK,
    expansion_pixels: int = DEFAULT_REPAIR_EXPANSION_PIXELS,
    context_overlays: list[OverlayBox] | None = None,
    reference_agreement_percent: float = DEFAULT_REFERENCE_AGREEMENT_PERCENT,
    reference_pixel_delta: int = DEFAULT_REFERENCE_PIXEL_DELTA,
    status_callback: Callable[[OverlayBox, str], None] | None = None,
    similarity_settings: ImageSimilaritySettings | None = None,
    cancel_check: Callable[[], bool] | None = None,
    antialias_padding_pixels: int = 0,
) -> np.ndarray:
    """Return a repaired frame; callers must discard it if cancellation was requested."""
    if not overlays:
        return frame_bgr
    if cancel_check is not None and cancel_check():
        return frame_bgr

    def report_status(box: OverlayBox, message: str) -> None:
        if status_callback is not None:
            status_callback(box, message)

    repaired = frame_bgr.copy()
    frame_height, frame_width = repaired.shape[:2]
    references = references or {}
    context_boxes = context_overlays or overlays
    protection_boxes = list(
        {
            item.overlay_id: item
            for item in [*context_boxes, *overlays]
        }.values()
    )
    glyph_mask_cache: dict[
        str,
        tuple[tuple[int, int, int, int], np.ndarray],
    ] = {}
    repair_mask_cache: dict[
        tuple[str, str],
        tuple[tuple[int, int, int, int], np.ndarray],
    ] = {}

    def repair_mask_for(
        box: OverlayBox,
        repair_mode: str,
    ) -> tuple[tuple[int, int, int, int], np.ndarray]:
        cache_key = (box.overlay_id, repair_mode)
        cached = repair_mask_cache.get(cache_key)
        if cached is None:
            cached = overlay_repair_mask(
                frame_bgr,
                box,
                mask_mode,
                repair_mode,
                expansion_pixels,
                protection_boxes,
                glyph_mask_cache,
                antialias_padding_pixels,
            )
            repair_mask_cache[cache_key] = cached
        return cached

    fallback_protection_cache: np.ndarray | None = None

    def full_fallback_protection_mask() -> np.ndarray:
        nonlocal fallback_protection_cache
        if fallback_protection_cache is None:
            fallback_protection_cache = np.zeros(
                (frame_height, frame_width),
                dtype=np.uint8,
            )
            for other in protection_boxes:
                (ox0, oy0, ox1, oy1), other_mask = repair_mask_for(
                    other,
                    LOCAL_REPAIR,
                )
                target = fallback_protection_cache[oy0:oy1, ox0:ox1]
                target[other_mask > 0] = 255
        return fallback_protection_cache

    def context_mask_for(
        current_boxes: list[OverlayBox],
        left: int,
        top: int,
        right: int,
        bottom: int,
        repair_mode: str,
    ) -> np.ndarray:
        protected = np.zeros((bottom - top, right - left), dtype=np.uint8)
        current_ids = {box.overlay_id for box in current_boxes}
        for other in protection_boxes:
            if other.overlay_id in current_ids:
                continue
            (ox0, oy0, ox1, oy1), other_mask = repair_mask_for(
                other,
                repair_mode,
            )
            ix0, iy0 = max(left, ox0), max(top, oy0)
            ix1, iy1 = min(right, ox1), min(bottom, oy1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            target = protected[
                iy0 - top:iy1 - top,
                ix0 - left:ix1 - left,
            ]
            source = other_mask[
                iy0 - oy0:iy1 - oy0,
                ix0 - ox0:ix1 - ox0,
            ]
            target[source > 0] = 255
        return protected

    if mode == SCENE_FRAME_REPAIR:
        fallback_boxes = []
        for box in overlays:
            if cancel_check is not None and cancel_check():
                return repaired
            (x0, y0, x1, y1), overlay_mask = repair_mask_for(
                box,
                SCENE_FRAME_REPAIR,
            )
            if x1 <= x0 or y1 <= y0:
                continue

            choices = references.get(box.overlay_id, [])
            best_reference = select_suitable_reference(
                repaired,
                box,
                choices,
                context_boxes,
                mask_mode,
                expansion_pixels,
                reference_agreement_percent,
                reference_pixel_delta,
                similarity_settings,
                cancel_check,
            )
            if cancel_check is not None and cancel_check():
                return repaired
            if best_reference is None:
                if choices:
                    report_status(
                        box,
                        "候选参考帧与当前画面不匹配，改用单帧邻近修复",
                    )
                else:
                    report_status(
                        box,
                        "没有可用的前后参考帧，改用单帧邻近修复",
                    )
                fallback_boxes.append(box)
                continue

            core_x0, core_y0, core_x1, core_y1 = repair_region_rect(
                box,
                frame_width,
                frame_height,
                SCENE_FRAME_REPAIR,
                mask_mode,
                expansion_pixels,
            )
            ref_x = core_x0 - best_reference.left
            ref_y = core_y0 - best_reference.top
            patch = best_reference.image[
                ref_y:ref_y + (core_y1 - core_y0),
                ref_x:ref_x + (core_x1 - core_x0),
            ]
            if patch.shape[:2] != (core_y1 - core_y0, core_x1 - core_x0):
                report_status(
                    box,
                    "参考图块尺寸异常，改用单帧邻近修复",
                )
                fallback_boxes.append(box)
                continue
            pad_top, pad_bottom = core_y0 - y0, y1 - core_y1
            pad_left, pad_right = core_x0 - x0, x1 - core_x1
            if any((pad_top, pad_bottom, pad_left, pad_right)):
                patch = cv2.copyMakeBorder(
                    patch,
                    pad_top,
                    pad_bottom,
                    pad_left,
                    pad_right,
                    cv2.BORDER_REPLICATE,
                )
            target = repaired[y0:y1, x0:x1]
            other_repairs = context_mask_for(
                [box],
                x0,
                y0,
                x1,
                y1,
                SCENE_FRAME_REPAIR,
            )
            allowed_repair = (overlay_mask > 0) & (other_repairs == 0)
            if mask_mode == GLYPH_MASK:
                component_masks, _ = _glyph_component_repair_masks(
                    frame_bgr,
                    box,
                    (x0, y0, x1, y1),
                    expansion_pixels,
                    protection_boxes,
                    glyph_mask_cache,
                    cancel_check,
                    antialias_padding_pixels,
                )
                if cancel_check is not None and cancel_check():
                    return repaired
            else:
                component_masks = []
            if len(component_masks) > 1:
                for component_mask, _component_core in component_masks:
                    write_mask = (component_mask > 0) & allowed_repair
                    target[write_mask] = patch[write_mask]
            else:
                target[allowed_repair] = patch[allowed_repair]
            phase_label = {
                "before": "前帧",
                "after": "后帧",
            }.get(best_reference.phase, "参考帧")
            report_status(box, f"采用{phase_label}参考修复")

        if fallback_boxes:
            local_repaired = _repair_frame_hard(
                frame_bgr,
                fallback_boxes,
                LOCAL_REPAIR,
                mask_mode=mask_mode,
                expansion_pixels=expansion_pixels,
                context_overlays=context_boxes,
                reference_agreement_percent=reference_agreement_percent,
                reference_pixel_delta=reference_pixel_delta,
                similarity_settings=similarity_settings,
                cancel_check=cancel_check,
                antialias_padding_pixels=antialias_padding_pixels,
            )
            for box in fallback_boxes:
                if cancel_check is not None and cancel_check():
                    return repaired
                (x0, y0, x1, y1), overlay_mask = repair_mask_for(
                    box,
                    LOCAL_REPAIR,
                )
                target = repaired[y0:y1, x0:x1]
                fallback_patch = local_repaired[y0:y1, x0:x1]
                other_repairs = context_mask_for(
                    fallback_boxes,
                    x0,
                    y0,
                    x1,
                    y1,
                    LOCAL_REPAIR,
                )
                allowed_repair = (
                    (overlay_mask > 0) & (other_repairs == 0)
                )
                target[allowed_repair] = fallback_patch[allowed_repair]
        return repaired

    local_overlay_masks = None
    if mode == LOCAL_REPAIR:
        for box in overlays:
            if cancel_check is not None and cancel_check():
                return repaired
            report_status(box, "按设置使用单帧邻近修复")
        local_overlay_masks = []
        for box in overlays:
            if cancel_check is not None and cancel_check():
                return repaired
            local_overlay_masks.append(repair_mask_for(
                box,
                mode,
            ))

    def sibling_mask_for(
        current_boxes: list[OverlayBox],
        left: int,
        top: int,
        right: int,
        bottom: int,
    ) -> np.ndarray:
        return context_mask_for(
            current_boxes,
            left,
            top,
            right,
            bottom,
            LOCAL_REPAIR,
        )

    grouped_overlay_indices: set[int] = set()
    if mode == LOCAL_REPAIR and len(overlays) > 1:
        repair_rects = [
            repair_region_rect(
                box,
                frame_width,
                frame_height,
                mode,
                mask_mode,
                expansion_pixels,
            )
            for box in overlays
        ]
        pending = set(range(len(overlays)))
        while pending:
            if cancel_check is not None and cancel_check():
                return repaired
            group = {min(pending)}
            pending.difference_update(group)
            expanded = True
            while expanded:
                if cancel_check is not None and cancel_check():
                    return repaired
                expanded = False
                for candidate in tuple(pending):
                    x0, y0, x1, y1 = repair_rects[candidate]
                    if any(
                        x0 <= repair_rects[index][2] + LOCAL_REPAIR_CONTEXT_GAP_PIXELS
                        and repair_rects[index][0]
                        <= x1 + LOCAL_REPAIR_CONTEXT_GAP_PIXELS
                        and y0
                        <= repair_rects[index][3] + LOCAL_REPAIR_CONTEXT_GAP_PIXELS
                        and repair_rects[index][1]
                        <= y1 + LOCAL_REPAIR_CONTEXT_GAP_PIXELS
                        for index in group
                    ):
                        group.add(candidate)
                        pending.remove(candidate)
                        expanded = True
            if len(group) < 2:
                continue

            group_boxes = [overlays[index] for index in sorted(group)]
            group_x0 = min(repair_rects[index][0] for index in group)
            group_y0 = min(repair_rects[index][1] for index in group)
            group_x1 = max(repair_rects[index][2] for index in group)
            group_y1 = max(repair_rects[index][3] for index in group)
            pad = LOCAL_REPAIR_SOURCE_PAD_PIXELS
            left = max(0, group_x0 - pad)
            top = max(0, group_y0 - pad)
            right = min(frame_width, group_x1 + pad)
            bottom = min(frame_height, group_y1 + pad)
            source_roi = frame_bgr[top:bottom, left:right]
            group_mask = np.zeros(source_roi.shape[:2], dtype=np.uint8)
            for box_index in sorted(group):
                box = overlays[box_index]
                (box_x0, box_y0, box_x1, box_y1), box_mask = (
                    local_overlay_masks[box_index]
                )
                box_mask_in_group = np.zeros_like(group_mask)
                offset_x, offset_y = box_x0 - left, box_y0 - top
                box_mask_in_group[
                    offset_y:offset_y + (box_y1 - box_y0),
                    offset_x:offset_x + (box_x1 - box_x0),
                ] = box_mask
                group_mask = np.maximum(group_mask, box_mask_in_group)

            sibling_context_mask = sibling_mask_for(
                group_boxes,
                left,
                top,
                right,
                bottom,
            )
            radius = max(
                2.0,
                min(5.0, (bottom - top) * 0.16),
            )
            repaired_roi = repaired[top:bottom, left:right]
            component_masks = []
            if mask_mode == GLYPH_MASK:
                for box_index in sorted(group):
                    box = overlays[box_index]
                    rect, box_mask = local_overlay_masks[box_index]
                    box_components, _box_core = _glyph_component_repair_masks(
                        frame_bgr,
                        box,
                        rect,
                        expansion_pixels,
                        protection_boxes,
                        glyph_mask_cache,
                        cancel_check,
                        antialias_padding_pixels,
                    )
                    if cancel_check is not None and cancel_check():
                        return repaired
                    offset_x, offset_y = rect[0] - left, rect[1] - top
                    for component_mask, _component_core in box_components:
                        component_mask = cv2.bitwise_and(component_mask, box_mask)
                        mapped_mask = np.zeros_like(group_mask)
                        mapped_mask[
                            offset_y:offset_y + component_mask.shape[0],
                            offset_x:offset_x + component_mask.shape[1],
                        ] = component_mask
                        component_masks.append(mapped_mask)

            if len(component_masks) > 1:
                component_context = sibling_context_mask.copy()
                for component_mask in component_masks:
                    component_context = np.maximum(
                        component_context,
                        component_mask,
                    )
                if not _inpaint_glyph_components(
                    source_roi,
                    repaired_roi,
                    component_masks,
                    component_context,
                    radius,
                    pad,
                    cancel_check,
                    frame_bgr,
                    full_fallback_protection_mask(),
                    (left, top),
                ):
                    return repaired
            else:
                inpainted = _inpaint_from_local_sources(
                    source_roi,
                    group_mask,
                    sibling_context_mask,
                    radius,
                    frame_bgr,
                    (left, top),
                    full_fallback_protection_mask(),
                )
                if inpainted is not None:
                    repaired_roi[group_mask > 0] = inpainted[group_mask > 0]
            grouped_overlay_indices.update(group)

    for box_index, box in enumerate(overlays):
        if cancel_check is not None and cancel_check():
            return repaired
        if box_index in grouped_overlay_indices:
            continue
        if mode == TEXTBOX_FILL:
            (x0, y0, x1, y1), mask = repair_mask_for(
                box,
                mode,
            )
            if cancel_check is not None and cancel_check():
                return repaired
            if x1 <= x0 or y1 <= y0:
                continue
            region = repaired[y0:y1, x0:x1]
            other_repairs = context_mask_for(
                [box],
                x0,
                y0,
                x1,
                y1,
                mode,
            )
            allowed_repair = (mask > 0) & (other_repairs == 0)
            region[allowed_repair] = tuple(
                reversed(box.source_fill_color)
            )
            report_status(box, "按设置使用纯色填充")
            continue

        if local_overlay_masks is not None:
            (x0, y0, x1, y1), overlay_mask = local_overlay_masks[box_index]
        else:
            (x0, y0, x1, y1), overlay_mask = repair_mask_for(box, mode)
        if x1 <= x0 or y1 <= y0:
            continue

        pad = LOCAL_REPAIR_SOURCE_PAD_PIXELS
        left = max(0, x0 - pad)
        top = max(0, y0 - pad)
        right = min(frame_width, x1 + pad)
        bottom = min(frame_height, y1 + pad)
        roi = frame_bgr[top:bottom, left:right]
        mask_rect = (x0 - left, y0 - top, x1 - left, y1 - top)

        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        mx0, my0, mx1, my1 = mask_rect
        mask[my0:my1, mx0:mx1] = overlay_mask
        sibling_context_mask = sibling_mask_for(
            [box],
            left,
            top,
            right,
            bottom,
        )
        component_masks = []
        if mask_mode == GLYPH_MASK:
            box_components, _box_core = _glyph_component_repair_masks(
                frame_bgr,
                box,
                (x0, y0, x1, y1),
                expansion_pixels,
                protection_boxes,
                glyph_mask_cache,
                cancel_check,
                antialias_padding_pixels,
            )
            if cancel_check is not None and cancel_check():
                return repaired
            core_offset_x, core_offset_y = x0 - left, y0 - top
            for component_mask, _component_core in box_components:
                component_mask = cv2.bitwise_and(component_mask, overlay_mask)
                mapped_mask = np.zeros_like(mask)
                mapped_mask[
                    core_offset_y:core_offset_y + component_mask.shape[0],
                    core_offset_x:core_offset_x + component_mask.shape[1],
                ] = component_mask
                component_masks.append(mapped_mask)
        radius = max(2.0, min(5.0, (y1 - y0) * 0.16))
        repaired_roi = repaired[top:bottom, left:right]
        if len(component_masks) > 1:
            component_context = sibling_context_mask.copy()
            for component_mask in component_masks:
                component_context = np.maximum(
                    component_context,
                    component_mask,
                )
            if not _inpaint_glyph_components(
                roi,
                repaired_roi,
                component_masks,
                component_context,
                radius,
                pad,
                cancel_check,
                frame_bgr,
                full_fallback_protection_mask(),
                (left, top),
            ):
                return repaired
        else:
            # These are reconstructed video pixels, not a text-box background.
            inpainted = _inpaint_from_local_sources(
                roi,
                mask,
                sibling_context_mask,
                radius,
                frame_bgr,
                (left, top),
                full_fallback_protection_mask(),
            )
            if inpainted is not None:
                repaired_roi[mask > 0] = inpainted[mask > 0]
    return repaired


def _outward_antialias_mask(
    mask: np.ndarray,
    radius: int = MASK_ANTIALIAS_RADIUS,
) -> np.ndarray:
    core = np.where(mask > 0, 255, 0).astype(np.uint8)
    radius = max(0, int(radius))
    if radius == 0 or not np.any(core):
        return core
    kernel_size = radius * 2 + 1
    blurred = cv2.GaussianBlur(
        core,
        (kernel_size, kernel_size),
        sigmaX=max(0.5, radius * 0.5),
        borderType=cv2.BORDER_CONSTANT,
    )
    # Preserve every original mask pixel at full coverage; only add an outward
    # antialiased fringe.
    return np.maximum(core, blurred)


def repair_frame(
    frame_bgr: np.ndarray,
    overlays: list[OverlayBox],
    mode: str = LOCAL_REPAIR,
    references: dict[str, list[FrameReference]] | None = None,
    mask_mode: str = RECTANGLE_MASK,
    expansion_pixels: int = DEFAULT_REPAIR_EXPANSION_PIXELS,
    context_overlays: list[OverlayBox] | None = None,
    reference_agreement_percent: float = DEFAULT_REFERENCE_AGREEMENT_PERCENT,
    reference_pixel_delta: int = DEFAULT_REFERENCE_PIXEL_DELTA,
    status_callback: Callable[[OverlayBox, str], None] | None = None,
    similarity_settings: ImageSimilaritySettings | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Repair overlays and composite through a non-shrinking soft mask edge."""
    if not overlays or (cancel_check is not None and cancel_check()):
        return frame_bgr

    repaired = _repair_frame_hard(
        frame_bgr,
        overlays,
        mode,
        references,
        mask_mode,
        expansion_pixels,
        context_overlays,
        reference_agreement_percent,
        reference_pixel_delta,
        status_callback,
        similarity_settings,
        cancel_check,
        MASK_ANTIALIAS_RADIUS,
    )
    if cancel_check is not None and cancel_check():
        return repaired

    frame_height, frame_width = frame_bgr.shape[:2]
    protection_boxes = list(
        {
            item.overlay_id: item
            for item in [*(context_overlays or overlays), *overlays]
        }.values()
    )
    glyph_mask_cache: dict[
        str,
        tuple[tuple[int, int, int, int], np.ndarray],
    ] = {}
    mask_parts = []
    coverage_mode = (
        LOCAL_REPAIR if mode == SCENE_FRAME_REPAIR else mode
    )
    for box in overlays:
        rect, mask = overlay_repair_mask(
            frame_bgr,
            box,
            mask_mode,
            coverage_mode,
            expansion_pixels,
            protection_boxes,
            glyph_mask_cache,
        )
        x0, y0, x1, y1 = rect
        if x1 > x0 and y1 > y0 and np.any(mask):
            mask_parts.append((rect, mask))
    if not mask_parts:
        return repaired

    radius = MASK_ANTIALIAS_RADIUS
    left = max(0, min(rect[0] for rect, _ in mask_parts) - radius)
    top = max(0, min(rect[1] for rect, _ in mask_parts) - radius)
    right = min(frame_width, max(rect[2] for rect, _ in mask_parts) + radius)
    bottom = min(frame_height, max(rect[3] for rect, _ in mask_parts) + radius)
    core = np.zeros((bottom - top, right - left), dtype=np.uint8)
    for (x0, y0, x1, y1), part in mask_parts:
        target = core[y0 - top:y1 - top, x0 - left:x1 - left]
        np.maximum(target, part, out=target)

    coverage = _outward_antialias_mask(core)
    alpha = coverage.astype(np.float32) / 255.0
    original_crop = frame_bgr[top:bottom, left:right].astype(np.float32)
    repaired_crop = repaired[top:bottom, left:right].astype(np.float32)
    blended = (
        original_crop * (1.0 - alpha[:, :, None])
        + repaired_crop * alpha[:, :, None]
    )
    output = frame_bgr.copy()
    output[top:bottom, left:right] = np.clip(
        np.rint(blended),
        0,
        255,
    ).astype(np.uint8)
    return output
