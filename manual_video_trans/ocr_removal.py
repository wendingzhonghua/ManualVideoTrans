from __future__ import annotations

import json
import math
import re
import threading
import unicodedata
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .background_repair import (
    DEFAULT_AFTER_REFERENCE_CANDIDATES,
    DEFAULT_BEFORE_REFERENCE_CANDIDATES,
    DEFAULT_REPAIR_EXPANSION_PIXELS,
    DEFAULT_REFERENCE_AGREEMENT_PERCENT,
    DEFAULT_REFERENCE_PIXEL_DELTA,
    LOCAL_REPAIR,
    SCENE_FRAME_REPAIR,
    estimate_text_style,
    find_neighbor_references,
    mask_from_saved_contours,
    normalize_repair_expansion_pixels,
    normalize_reference_candidate_count,
    resolve_repair_options,
    repair_frame,
    select_suitable_reference,
)
from .image_similarity import (
    ImageSimilaritySettings,
    compare_images,
    settings_from_legacy_thresholds,
)
from .models import OverlayBox, TranslationSegment
from .ocr_filters import (
    DEFAULT_OCR_BOX_EXPANSION_PERCENT,
    DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS,
    DEFAULT_OCR_FOREGROUND_DIFFERENCE,
    DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
    DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
    DEFAULT_OCR_MIN_CONFIDENCE_PERCENT,
    DEFAULT_OCR_MIN_CONTRAST,
    DEFAULT_OCR_MIN_TEXT_HEIGHT_PX,
    MIN_OCR_BACKGROUND_SAMPLES,
    evaluate_ocr_quality,
    measure_ocr_box_contrast,
    ocr_candidate_pixel_rectangles,
    normalize_ocr_excluded_strings,
    normalize_ocr_box_expansion_percent,
    normalize_ocr_foreground_cluster_radius,
    normalize_ocr_foreground_difference,
    normalize_ocr_mask_growth_difference,
    normalize_ocr_min_contrast,
    normalize_ocr_min_confidence_percent,
    normalize_ocr_min_text_height_px,
    sample_ocr_background_single_points,
    sample_ocr_background_pixels,
)
from .subtitle import SubtitleCue, SubtitleDocument
from .tasks import (
    _dominant_corner_color,
    _is_excluded,
    _low_contrast_ocr_image,
    _run_ocr,
    directml_provider_available,
)

DEFAULT_REPAIR_PREVIEW_ENABLED = False
DEFAULT_REPAIR_PREVIEW_INTERVAL_SECONDS = 1.0
MIN_REPAIR_PREVIEW_INTERVAL_SECONDS = 0.0
MAX_REPAIR_PREVIEW_INTERVAL_SECONDS = 60.0


def normalize_repair_preview_enabled(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def normalize_repair_preview_interval_seconds(value: object) -> float:
    try:
        interval = float(value)
    except (TypeError, ValueError, OverflowError):
        interval = DEFAULT_REPAIR_PREVIEW_INTERVAL_SECONDS
    if not math.isfinite(interval):
        interval = DEFAULT_REPAIR_PREVIEW_INTERVAL_SECONDS
    return max(
        MIN_REPAIR_PREVIEW_INTERVAL_SECONDS,
        min(MAX_REPAIR_PREVIEW_INTERVAL_SECONDS, interval),
    )


def repair_preview_is_due(
    enabled: bool,
    timestamp: float,
    last_preview_timestamp: float | None,
    interval_seconds: float,
    force: bool = False,
) -> bool:
    if not enabled:
        return False
    if force:
        return True
    if last_preview_timestamp is None:
        return True
    return (
        timestamp - last_preview_timestamp
        >= normalize_repair_preview_interval_seconds(interval_seconds)
    )


def _scan_ocr_is_due(
    change_triggered: bool,
    fallback_due: bool,
    preview_refresh_requested: bool,
    mask_preview_enabled: bool,
) -> bool:
    return (
        change_triggered
        or fallback_due
        or (preview_refresh_requested and mask_preview_enabled)
    )


def _bgr_to_qimage(image: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    return QImage(
        rgb.data,
        width,
        height,
        width * 3,
        QImage.Format.Format_RGB888,
    ).copy()


def _run_removal_ocr(
    frame: np.ndarray,
    hardware_acceleration: bool,
    recognition_model_path: str,
    exclusions: list[dict] | None = None,
) -> tuple[object, bool]:
    valid_mask = None
    ocr_frame = frame
    if exclusions:
        excluded_mask = _exclusion_mask(*frame.shape[:2], exclusions)
        if np.any(excluded_mask):
            ocr_frame = frame.copy()
            ocr_frame[excluded_mask] = 0
            valid_mask = ~excluded_mask
    (result, _elapsed), using_directml = _run_ocr(
        ocr_frame,
        hardware_acceleration,
        recognition_model_path,
        use_cls=False,
        return_word_box=True,
    )
    if result:
        return result, using_directml

    enhanced = (
        _low_contrast_ocr_image(ocr_frame, valid_mask)
        if valid_mask is not None
        else _low_contrast_ocr_image(ocr_frame)
    )
    if enhanced is None:
        return result, using_directml

    (enhanced_result, _elapsed), enhanced_directml = _run_ocr(
        enhanced,
        hardware_acceleration,
        recognition_model_path,
        use_cls=False,
        return_word_box=True,
    )
    return enhanced_result or result, enhanced_directml


def _source_pixel_rect(
    box: OverlayBox,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    x, y, width, height = box.source_rect
    x0 = max(0, min(frame_width - 1, round(x * frame_width)))
    y0 = max(0, min(frame_height - 1, round(y * frame_height)))
    x1 = max(x0 + 1, min(frame_width, round((x + width) * frame_width)))
    y1 = max(y0 + 1, min(frame_height, round((y + height) * frame_height)))
    return x0, y0, x1, y1


def _exclusion_mask(
    frame_height: int,
    frame_width: int,
    exclusions: list[dict] | None,
) -> np.ndarray:
    mask = np.zeros((frame_height, frame_width), dtype=bool)
    for exclusion in exclusions or ():
        try:
            x = float(exclusion["x"])
            y = float(exclusion["y"])
            width = float(exclusion["width"])
            height = float(exclusion["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            not np.isfinite((x, y, width, height)).all()
            or width <= 0
            or height <= 0
        ):
            continue
        x0 = max(0, min(frame_width, math.floor(x * frame_width)))
        y0 = max(0, min(frame_height, math.floor(y * frame_height)))
        x1 = max(0, min(frame_width, math.ceil((x + width) * frame_width)))
        y1 = max(0, min(frame_height, math.ceil((y + height) * frame_height)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return mask


def _exclusions_at_time(
    exclusions: list[dict] | None,
    timestamp: float,
) -> list[dict]:
    active = []
    for item in exclusions or ():
        try:
            start = item.get("start_time")
            end = item.get("end_time")
            if start is not None and float(start) > timestamp:
                continue
            if end is not None and timestamp >= float(end):
                continue
        except (TypeError, ValueError, OverflowError):
            continue
        active.append(item)
    return active


def _box_luminance_contrast(
    gray: np.ndarray,
    box: OverlayBox,
    valid_mask: np.ndarray | None = None,
) -> float:
    return measure_ocr_box_contrast(
        gray,
        box.source_rect,
        valid_mask=valid_mask,
    )


def _passes_ocr_thresholds(
    gray: np.ndarray,
    rect: tuple[float, float, float, float],
    source: str,
    confidence: float,
    min_contrast: float,
    min_confidence_percent: float,
    min_text_height_px: int,
    diagnostic: dict | None = None,
    text_color: tuple[int, int, int] | None = None,
    color_image_bgr: np.ndarray | None = None,
    neighbor_rects: tuple[tuple[int, int, int, int], ...] = (),
    contrast_override: float | None = None,
) -> bool:
    quality = evaluate_ocr_quality(
        gray,
        rect,
        confidence,
        min_contrast,
        min_confidence_percent,
        min_text_height_px,
        text_color=text_color,
        color_image_bgr=color_image_bgr,
        neighbor_rects=neighbor_rects,
        contrast_override=contrast_override,
    )
    if diagnostic is not None:
        diagnostic.update(quality)
    return bool(quality["thresholds_passed"])


_OCR_FRAME_CHANGE_CONTRAST_DELTA = 1.6
_OCR_MASK_REJECTED_CONTRAST_SCORE = 3.0


def _expanded_ocr_rect(
    rect: tuple[int, int, int, int],
    expansion_percent: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = rect
    margin = (
        0
        if expansion_percent <= 0
        else max(1, math.ceil((y1 - y0) * expansion_percent / 100.0))
    )
    return (
        max(0, x0 - margin),
        max(0, y0 - margin),
        min(frame_width, x1 + margin),
        min(frame_height, y1 + margin),
    )


def _ocr_rectangles_by_result(
    raw_result: object,
    frame_width: int,
    frame_height: int,
) -> list[tuple[int, int, int, int] | None]:
    rectangles = []
    for item in raw_result or ():
        try:
            points = np.asarray(item[0], dtype=np.float32).reshape(-1, 2)
        except (IndexError, TypeError, ValueError):
            rectangles.append(None)
            continue
        if not len(points) or not np.isfinite(points).all():
            rectangles.append(None)
            continue
        x0 = max(0, min(frame_width - 1, int(points[:, 0].min())))
        y0 = max(0, min(frame_height - 1, int(points[:, 1].min())))
        x1 = max(x0 + 1, min(frame_width, int(points[:, 0].max())))
        y1 = max(y0 + 1, min(frame_height, int(points[:, 1].max())))
        rectangles.append((x0, y0, x1, y1))
    return rectangles


def _adaptive_uniform_grid_points(
    region: np.ndarray,
    max_points: int = 500,
    min_hits: int = MIN_OCR_BACKGROUND_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = region.shape
    area = height * width
    if area == 0 or not np.any(region):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    target = min(max_points, area)
    while True:
        rows = min(
            height,
            max(1, int(round(np.sqrt(target * height / width)))),
        )
        columns = min(width, max(1, target // rows))
        rows = min(height, max(1, target // columns))
        x_indices = np.minimum(
            width - 1,
            np.floor((np.arange(columns) + 0.5) * width / columns),
        ).astype(np.int32)
        y_indices = np.minimum(
            height - 1,
            np.floor((np.arange(rows) + 0.5) * height / rows),
        ).astype(np.int32)
        grid_y, grid_x = np.meshgrid(y_indices, x_indices, indexing="ij")
        hits = region[grid_y, grid_x]
        sampled_y, sampled_x = grid_y[hits], grid_x[hits]
        if len(sampled_y) >= min_hits or rows * columns >= area:
            return sampled_y, sampled_x
        target = min(area, max(target + 1, target * 2))


def _contrast_from_mask_background(
    mask: np.ndarray,
    text_distance_squared: np.ndarray,
    max_points: int = 500,
) -> tuple[float, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0.0, 0

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    actual_mask = mask[y0:y1, x0:x1] != 0
    actual_distances = text_distance_squared[y0:y1, x0:x1]
    background_y, background_x = _adaptive_uniform_grid_points(
        ~actual_mask,
        max_points=max_points,
    )
    if not len(background_y):
        return 0.0, 0
    sampled_distances = actual_distances[background_y, background_x]
    contrast = float(np.mean(np.sqrt(sampled_distances / 3.0)))
    return contrast, int(len(sampled_distances))


def _grow_mask_from_seed(
    seed_mask: np.ndarray,
    growth_crop: np.ndarray,
    text_distance_squared: np.ndarray,
    adjacent_limit: float,
    text_limit: float,
) -> np.ndarray:
    mask = np.asarray(seed_mask, dtype=bool).copy()
    height, width = mask.shape
    adjacent_limit_squared = 3.0 * adjacent_limit**2
    text_limit_squared = 3.0 * text_limit**2
    neighborhood = np.ones((3, 3), dtype=np.uint8)

    while True:
        frontier = (
            cv2.dilate(mask.astype(np.uint8), neighborhood).astype(bool)
            & ~mask
        )
        if not np.any(frontier):
            return mask

        frontier_y, frontier_x = np.nonzero(frontier)
        adjacent_match = np.zeros(len(frontier_y), dtype=bool)
        candidate_indices = np.arange(len(frontier_y))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                neighbor_y = frontier_y + dy
                neighbor_x = frontier_x + dx
                in_bounds = (
                    (neighbor_y >= 0)
                    & (neighbor_y < height)
                    & (neighbor_x >= 0)
                    & (neighbor_x < width)
                )
                indices = candidate_indices[in_bounds]
                neighbor_y = neighbor_y[in_bounds]
                neighbor_x = neighbor_x[in_bounds]
                is_inner = mask[neighbor_y, neighbor_x]
                indices = indices[is_inner]
                neighbor_y = neighbor_y[is_inner]
                neighbor_x = neighbor_x[is_inner]
                candidate_y = frontier_y[indices]
                candidate_x = frontier_x[indices]
                delta = (
                    growth_crop[candidate_y, candidate_x]
                    - growth_crop[neighbor_y, neighbor_x]
                )
                delta_squared = np.einsum("ij,ij->i", delta, delta)
                adjacent_match[indices] |= (
                    delta_squared <= adjacent_limit_squared
                )

        text_match = (
            text_distance_squared[frontier_y, frontier_x]
            <= text_limit_squared
        )
        next_ring = (
            adjacent_match
            & text_match
        )
        if not np.any(next_ring):
            return mask
        mask[frontier_y[next_ring], frontier_x[next_ring]] = True


def _foreground_from_local_samples(
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    neighbor_rects: tuple[tuple[int, int, int, int], ...],
    min_difference: float,
    cluster_radius: float = DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS,
    growth_adjacent_difference: float = (
        DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE
    ),
    growth_text_difference: float = DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
    layout_rect: tuple[int, int, int, int] | None = None,
    expected_text: str | None = None,
    peak_diagnostics: dict[str, object] | None = None,
    verification_item: list | tuple | None = None,
    verification_hardware_acceleration: bool = False,
    verification_model_path: str = "",
    verification_min_confidence: float = DEFAULT_OCR_MIN_CONFIDENCE_PERCENT,
    verification_min_contrast: float = DEFAULT_OCR_MIN_CONTRAST,
    include_difference_contours: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    float,
    int,
    tuple[int, int, int] | None,
    tuple[int, int, int] | None,
    tuple[int, int, int, int],
    int,
    int,
]:
    x0, y0, x1, y1 = rect
    if peak_diagnostics is not None:
        peak_diagnostics.clear()
        peak_diagnostics.update(
            {
                "rect": [x0, y0, x1, y1],
                "expected_text": expected_text,
            }
        )
    frame_height, frame_width = frame.shape[:2]
    mask_rect = (
        max(0, x0),
        max(0, y0),
        min(frame_width, x1),
        min(frame_height, y1),
    )
    gx0, gy0, gx1, gy1 = mask_rect
    trace: dict = {}
    sample_colors = sample_ocr_background_single_points(
        frame,
        rect,
        neighbor_rects=neighbor_rects,
        trace=trace,
    )
    empty_mask = np.zeros((gy1 - gy0, gx1 - gx0), dtype=np.uint8)
    sample_count = int(
        trace.get("unique_sample_point_count", len(sample_colors))
    )
    if peak_diagnostics is not None:
        peak_diagnostics.update(
            {
                "background_sample_count": sample_count,
                "background_sample_count_required": (
                    MIN_OCR_BACKGROUND_SAMPLES
                ),
            }
        )
    if len(sample_colors) == 0:
        if peak_diagnostics is not None:
            peak_diagnostics["status"] = "no_background_samples"
        return (
            empty_mask,
            np.zeros(empty_mask.shape, dtype=np.float32),
            1.0,
            0,
            None,
            None,
            mask_rect,
            0,
            0,
        )

    average_background_bgr = np.mean(sample_colors[:, :3], axis=0)
    background_color = tuple(
        int(round(float(channel)))
        for channel in average_background_bgr[::-1]
    )
    if peak_diagnostics is not None:
        peak_diagnostics["background_color_rgb"] = list(background_color)
    if sample_count < MIN_OCR_BACKGROUND_SAMPLES:
        if peak_diagnostics is not None:
            peak_diagnostics["status"] = "insufficient_background_samples"
        return (
            empty_mask,
            np.zeros(empty_mask.shape, dtype=np.float32),
            1.0,
            sample_count,
            background_color,
            None,
            mask_rect,
            0,
            0,
        )

    threshold = normalize_ocr_foreground_difference(min_difference)
    radius = normalize_ocr_foreground_cluster_radius(cluster_radius)
    adjacent_limit = normalize_ocr_mask_growth_difference(
        growth_adjacent_difference,
        DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
    )
    text_limit = normalize_ocr_mask_growth_difference(
        growth_text_difference,
        DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
    )
    if peak_diagnostics is not None:
        peak_diagnostics.update(
            {
                "foreground_difference_threshold": threshold,
                "cluster_radius": radius,
            }
        )
    crop = frame[y0:y1, x0:x1, :3].astype(np.float32)
    color_delta = crop - average_background_bgr
    distance_squared = np.einsum(
        "ijk,ijk->ij",
        color_delta,
        color_delta,
    )
    candidate_mask = distance_squared > 3.0 * threshold**2
    if peak_diagnostics is not None:
        peak_diagnostics["foreground_candidate_pixel_count"] = int(
            np.count_nonzero(candidate_mask)
        )
        if include_difference_contours:
            peak_diagnostics["difference_threshold_contours"] = (
                _difference_threshold_contours(
                    candidate_mask,
                    (x0, y0),
                    frame_width,
                    frame_height,
                )
            )
    if not np.any(candidate_mask):
        if peak_diagnostics is not None:
            peak_diagnostics["status"] = "no_foreground_candidates"
        return (
            empty_mask,
            distance_squared,
            0.0,
            sample_count,
            background_color,
            None,
            mask_rect,
            0,
            0,
        )

    # The local histogram peak narrows candidates before the radius check.
    rgb = crop[:, :, ::-1].astype(np.uint8)
    bright_neutral = (
        (rgb.min(axis=2) >= 200)
        & ((rgb.max(axis=2) - rgb.min(axis=2)) <= 45)
    )
    if peak_diagnostics is not None:
        peak_diagnostics["bright_neutral_pixel_rule"] = {
            "minimum_rgb_channel": 200,
            "maximum_channel_spread": 45,
        }
        peak_diagnostics["bright_neutral_pixels_in_crop"] = int(
            np.count_nonzero(bright_neutral)
        )
        peak_diagnostics["bright_neutral_pixels_after_color_filter"] = int(
            np.count_nonzero(bright_neutral & candidate_mask)
        )
    bin_size = max(
        4,
        min(32, int(round(max(4.0, radius * np.sqrt(3.0) / 2.0)))),
    )
    bin_count = (256 + bin_size - 1) // bin_size
    quantized = rgb // bin_size
    bins = (
        quantized[:, :, 0].astype(np.int32) * bin_count**2
        + quantized[:, :, 1].astype(np.int32) * bin_count
        + quantized[:, :, 2].astype(np.int32)
    )
    histogram = np.bincount(
        bins[candidate_mask],
        minlength=bin_count**3,
    ).reshape(bin_count, bin_count, bin_count)
    padded = np.pad(histogram, 1)
    density = np.zeros_like(histogram)
    for dr in range(3):
        for dg in range(3):
            for db in range(3):
                density += padded[
                    dr:dr + bin_count,
                    dg:dg + bin_count,
                    db:db + bin_count,
                ]
    layout_rect = layout_rect or (x0, y0, x1, y1)
    layout_rect = (
        max(x0, layout_rect[0]),
        max(y0, layout_rect[1]),
        min(x1, layout_rect[2]),
        min(y1, layout_rect[3]),
    )
    layout_local = (
        layout_rect[0] - x0,
        layout_rect[1] - y0,
        layout_rect[2] - x0,
        layout_rect[3] - y0,
    )
    layout_height = max(0, layout_local[3] - layout_local[1])
    layout_width = max(0, layout_local[2] - layout_local[0])
    if layout_height == 0 or layout_width == 0:
        if peak_diagnostics is not None:
            peak_diagnostics["status"] = "empty_layout_rect"
        return (
            empty_mask,
            distance_squared,
            0.0,
            sample_count,
            background_color,
            None,
            mask_rect,
            0,
            0,
        )

    histogram_bins = np.argwhere(histogram > 0)
    histogram_strengths = density[tuple(histogram_bins.T)]
    peak_order = np.argsort(histogram_strengths)[::-1]
    peaks: list[tuple[int, int, int]] = []
    for peak_index in peak_order:
        peak = tuple(int(value) for value in histogram_bins[peak_index])
        if any(
            max(abs(a - b) for a, b in zip(peak, prior)) <= 1
            for prior in peaks
        ):
            continue
        peaks.append(peak)
        if len(peaks) >= 24:
            break

    if peak_diagnostics is not None:
        peak_diagnostics.update(
            {
                "quantization_bin_size": bin_size,
                "nonempty_histogram_bin_count": int(len(histogram_bins)),
                "peak_limit": 24,
                "peak_evaluations": [],
            }
        )
    quantized_int = quantized.astype(np.int16)
    selected_cluster = None
    selected_score = -1.0
    selected_peak_rank = None
    seen_clusters: list[tuple[int, np.ndarray]] = []
    peak_records: list[dict[str, object]] = []
    verification_candidates: list[tuple[int, np.ndarray]] = []
    for peak_rank, peak in enumerate(peaks, start=1):
        peak_record: dict[str, object] = {
            "rank": peak_rank,
            "peak_rgb_bin": list(peak),
            "peak_rgb_bin_ranges": [
                [
                    int(channel_bin * bin_size),
                    min(255, int((channel_bin + 1) * bin_size - 1)),
                ]
                for channel_bin in peak
            ],
            "local_density": int(density[peak]),
            "coarse_candidate_pixel_count": 0,
            "cluster_pixel_count": 0,
            "layout_score": None,
            "selected": False,
        }
        coarse_cluster = candidate_mask & np.all(
            np.abs(quantized_int - np.asarray(peak, dtype=np.int16)) <= 1,
            axis=2,
        )
        peak_record["coarse_candidate_pixel_count"] = int(
            np.count_nonzero(coarse_cluster)
        )
        if not np.any(coarse_cluster):
            peak_record["status"] = "empty_coarse_cluster"
            peak_records.append(peak_record)
            continue
        coarse_pixels = crop[coarse_cluster]
        coarse_mean = np.mean(coarse_pixels, axis=0)
        representative = coarse_pixels[
            int(
                np.argmin(
                    np.sum((coarse_pixels - coarse_mean) ** 2, axis=1)
                )
            )
        ]
        delta_squared = np.sum((crop - representative) ** 2, axis=2)
        cluster = candidate_mask & (delta_squared <= 3.0 * radius**2)
        cluster_count = int(np.count_nonzero(cluster))
        peak_record["representative_rgb"] = [
            int(round(float(channel))) for channel in representative[::-1]
        ]
        peak_record["cluster_pixel_count"] = cluster_count
        if cluster_count == 0:
            peak_record["status"] = "empty_cluster"
            peak_records.append(peak_record)
            continue
        duplicate_rank = next(
            (
                prior_rank
                for prior_rank, previous in seen_clusters
                if np.count_nonzero(cluster & previous)
                / max(
                    1,
                    min(
                        cluster_count,
                        int(np.count_nonzero(previous)),
                    ),
                )
                >= 0.9
            ),
            None,
        )
        if duplicate_rank is not None:
            peak_record["status"] = "duplicate_cluster"
            peak_record["duplicate_of_rank"] = duplicate_rank
            peak_records.append(peak_record)
            continue
        seen_clusters.append((peak_rank, cluster))
        score = _foreground_layout_score(
            cluster,
            layout_local,
            expected_text,
        )
        peak_record["layout_score"] = float(score)
        peak_record["status"] = "scored"
        verification_candidates.append((peak_rank, cluster))
        if score > selected_score:
            selected_cluster = cluster
            selected_score = score
            selected_peak_rank = peak_rank
        peak_records.append(peak_record)

    if verification_item is not None:
        return _verified_foreground_candidate(
            frame,
            crop,
            rect,
            mask_rect,
            layout_rect,
            distance_squared,
            sample_count,
            background_color,
            adjacent_limit,
            text_limit,
            verification_candidates,
            peak_records,
            verification_item,
            verification_hardware_acceleration,
            verification_model_path,
            verification_min_confidence,
            verification_min_contrast,
            peak_diagnostics,
        )

    if peak_diagnostics is not None:
        peak_diagnostics["peak_evaluations"] = peak_records
        peak_diagnostics["selected_peak_rank"] = selected_peak_rank
        peak_diagnostics["selected_layout_score"] = (
            float(selected_score) if selected_cluster is not None else None
        )
        for peak_record in peak_records:
            peak_record["selected"] = (
                peak_record["rank"] == selected_peak_rank
            )

    if selected_cluster is None or selected_score <= 0.0:
        if peak_diagnostics is not None:
            peak_diagnostics["status"] = "no_positive_layout_score"
        return (
            empty_mask,
            distance_squared,
            0.0,
            sample_count,
            background_color,
            None,
            mask_rect,
            0,
            0,
        )

    if peak_diagnostics is not None:
        peak_diagnostics["status"] = "selected_color_peak"
    largest_color_region = selected_cluster

    color_y, color_x = np.nonzero(largest_color_region)
    color_x0, color_x1 = int(color_x.min()), int(color_x.max()) + 1
    color_y0, color_y1 = int(color_y.min()), int(color_y.max()) + 1
    color_region = largest_color_region[
        color_y0:color_y1,
        color_x0:color_x1,
    ]
    sampled_y, sampled_x = _adaptive_uniform_grid_points(color_region)
    color_samples = crop[
        color_y0 + sampled_y,
        color_x0 + sampled_x,
    ]
    text_color_sample_count = int(len(color_samples))

    mean_text_bgr = np.mean(color_samples, axis=0)
    text_color = tuple(
        int(round(float(channel)))
        for channel in mean_text_bgr[::-1]
    )
    growth_crop = frame[gy0:gy1, gx0:gx1, :3].astype(np.float32)
    text_delta_squared = np.sum(
        (growth_crop - mean_text_bgr) ** 2,
        axis=2,
    )

    seed_mask = np.zeros(text_delta_squared.shape, dtype=bool)
    base_x = x0 - gx0
    base_y = y0 - gy0
    seed_mask[
        base_y:base_y + (y1 - y0),
        base_x:base_x + (x1 - x0),
    ] = largest_color_region
    mask = _grow_mask_from_seed(
        seed_mask,
        growth_crop,
        text_delta_squared,
        adjacent_limit,
        text_limit,
    )
    contrast, contrast_sample_count = _contrast_from_mask_background(
        mask,
        text_delta_squared,
    )
    return (
        np.where(mask, 255, 0).astype(np.uint8),
        text_delta_squared,
        contrast,
        sample_count,
        background_color,
        text_color,
        mask_rect,
        contrast_sample_count,
        text_color_sample_count,
    )


def _foreground_verification_targets(
    item: list | tuple,
    min_confidence: float,
) -> tuple[set[str], list[np.ndarray]]:
    def key(value: object) -> str:
        return "".join(char.casefold() for char in str(value) if char.isalnum())

    full_text = key(item[1])
    targets = {full_text}
    polygons: list[np.ndarray] = []
    if len(item) < 6:
        return targets, polygons
    boxes, contents, confidences = item[3:6]
    if not (
        isinstance(boxes, (tuple, list))
        and isinstance(contents, (tuple, list))
        and isinstance(confidences, (tuple, list))
        and len(boxes) == len(contents) == len(confidences)
        and key("".join(str(content) for content in contents)) == key(item[1])
    ):
        return targets, polygons
    try:
        confidences = [float(value) for value in confidences]
        parsed_boxes = [
            np.asarray(box, dtype=np.float32).reshape(-1, 2)
            for box in boxes
        ]
    except (TypeError, ValueError):
        return targets, polygons
    if any(
        points.shape[0] < 4 or not np.isfinite(points).all()
        for points in parsed_boxes
    ) or not all(np.isfinite(value) for value in confidences):
        return targets, polygons
    cutoff = min_confidence / 100.0
    left, right = 0, len(contents)
    while left < right and confidences[left] < cutoff:
        left += 1
    while right > left and confidences[right - 1] < cutoff:
        right -= 1
    # Only uncertain edge characters may be omitted; never delete the
    # middle of a word to manufacture a matching reference.
    core = key("".join(str(value) for value in contents[left:right]))
    if len(core) >= 2 and len(core) * 2 >= len(full_text):
        targets.add(core)
    polygons = [
        points for points, confidence, content in zip(
            parsed_boxes, confidences, contents
        )
        if confidence >= cutoff and key(content)
    ]
    return targets, polygons


def _foreground_verification_matches(
    item: list | tuple,
    min_confidence: float,
    recognized: str,
    targets: set[str],
) -> bool:
    if not recognized:
        return False
    if recognized in targets:
        return True

    def key(value: object) -> str:
        return "".join(
            char.casefold() for char in str(value) if char.isalnum()
        )

    if len(targets) < 2:
        return False

    contents, confidences = item[4], item[5]
    cutoff = min_confidence / 100.0
    left, right = 0, len(contents)
    while left < right and float(confidences[left]) < cutoff:
        left += 1
    while right > left and float(confidences[right - 1]) < cutoff:
        right -= 1
    core = key("".join(str(value) for value in contents[left:right]))
    if core not in targets:
        return False
    prefix_length = len(key("".join(str(value) for value in contents[:left])))
    suffix_length = len(key("".join(str(value) for value in contents[right:])))
    for start in range(min(prefix_length, len(recognized)) + 1):
        end = start + len(core)
        if (
            recognized[start:end] == core
            and 0 <= len(recognized) - end <= suffix_length
        ):
            return True
    return False


def _verified_foreground_candidate(
    frame: np.ndarray,
    crop: np.ndarray,
    rect: tuple[int, int, int, int],
    mask_rect: tuple[int, int, int, int],
    layout_rect: tuple[int, int, int, int],
    background_distances: np.ndarray,
    sample_count: int,
    background_color: tuple[int, int, int],
    adjacent_limit: float,
    text_limit: float,
    candidates: list[tuple[int, np.ndarray]],
    records: list[dict[str, object]],
    item: list | tuple,
    hardware_acceleration: bool,
    model_path: str,
    min_confidence: float,
    min_contrast: float,
    diagnostics: dict[str, object] | None,
) -> tuple:
    x0, y0, x1, y1 = rect
    gx0, gy0, gx1, gy1 = mask_rect
    targets, polygons = _foreground_verification_targets(item, min_confidence)
    empty_mask = np.zeros((gy1 - gy0, gx1 - gx0), dtype=np.uint8)
    record_by_rank = {record["rank"]: record for record in records}
    polygon_masks = []
    for points in polygons:
        polygon_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        local = np.rint(points - [x0, y0]).astype(np.int32)
        cv2.fillPoly(polygon_mask, [local], 1)
        if np.any(polygon_mask):
            polygon_masks.append(polygon_mask.astype(bool))

    box_pixel_counts = [
        int(np.count_nonzero(region)) for region in polygon_masks
    ]
    lx0, ly0, lx1, ly1 = layout_rect
    layout_slices = (
        slice(ly0 - y0, ly1 - y0),
        slice(lx0 - x0, lx1 - x0),
    )
    local_box_masks = [
        region[layout_slices] for region in polygon_masks
    ]
    ranked = []
    for rank, cluster in candidates:
        box_candidate_counts = [
            int(np.count_nonzero(cluster & region)) for region in polygon_masks
        ]
        box_fill_fractions = [
            selected / total
            for selected, total in zip(box_candidate_counts, box_pixel_counts)
            if total
        ]
        supported = int(sum(
            selected * 100 >= total
            for selected, total in zip(box_candidate_counts, box_pixel_counts)
            if total
        ))
        record_by_rank[rank]["character_boxes_supported"] = supported
        record_by_rank[rank]["character_box_fill_fractions"] = (
            box_fill_fractions
        )
        record_by_rank[rank]["mean_character_box_fill"] = (
            float(np.mean(box_fill_fractions))
            if box_fill_fractions else None
        )
        record_by_rank[rank]["max_character_box_fill"] = (
            float(max(box_fill_fractions))
            if box_fill_fractions else None
        )
        layout_cluster = cluster[layout_slices]
        layout_pixel_fill = (
            float(np.count_nonzero(layout_cluster)) / layout_cluster.size
            if layout_cluster.size else 0.0
        )
        component_count, component_labels = cv2.connectedComponents(
            layout_cluster.astype(np.uint8), connectivity=8
        )
        component_box_spans = np.zeros(component_count, dtype=np.int32)
        for region in local_box_masks:
            labels_in_box = np.unique(component_labels[region])
            labels_in_box = labels_in_box[labels_in_box > 0]
            component_box_spans[labels_in_box] += 1
        record_by_rank[rank]["max_component_character_box_span"] = (
            int(component_box_spans.max(initial=0))
        )
        layout_score = float(record_by_rank[rank]["layout_score"] or 0.0)
        mean_box_fill = (
            float(np.mean(box_fill_fractions))
            if box_fill_fractions else 1.0
        )
        max_component_span = int(component_box_spans.max(initial=0))
        # Prefer candidates with both text-like structure and substantial
        # but non-solid support across the word region. This uses pixels,
        # not OCR's possibly incorrect character count.
        geometry_score = layout_score * layout_pixel_fill * (
            1.0 - layout_pixel_fill
        )
        record_by_rank[rank]["layout_pixel_fill"] = layout_pixel_fill
        support_ratio = supported / max(1, len(box_pixel_counts))
        # Treat several character boxes as corroborating locations, not an
        # exact OCR character count. With only one or two boxes, rely on the
        # whole-word shape instead of letting a bad box dominate selection.
        # A ratio weight allows a few bad boxes without requiring a perfect
        # one-box-per-character OCR result.
        box_support_weight = (
            support_ratio ** 2 if len(box_pixel_counts) >= 3 else 1.0
        )
        combined_geometry_score = geometry_score * box_support_weight
        record_by_rank[rank]["geometry_score"] = geometry_score
        record_by_rank[rank]["box_weighted_geometry_score"] = (
            combined_geometry_score
        )
        ranked.append((
            combined_geometry_score, geometry_score, layout_score,
            support_ratio, max_component_span,
            mean_box_fill, rank, cluster,
        ))
    ranked.sort(
        key=lambda candidate: (
            -candidate[0], -candidate[3], -candidate[1], -candidate[2],
            candidate[4], candidate[5], candidate[6],
        )
    )

    growth_crop = frame[gy0:gy1, gx0:gx1, :3].astype(np.float32)
    component_area = max(2, round((layout_rect[3] - layout_rect[1]) * 0.02))
    frame_height, frame_width = frame.shape[:2]
    selected_rank = None
    selected = None
    for (
        combined_geometry_score, _geometry_score, layout_score,
        _support_ratio, _component_span, _mean_box_fill, rank, cluster,
    ) in ranked:
        record = record_by_rank[rank]
        if combined_geometry_score <= 0.0:
            record["status"] = "rejected_non_text_layout"
            continue
        lx0, ly0, lx1, ly1 = layout_rect
        layout_cluster = cluster[layout_slices]
        border_covered = layout_cluster.size and (
            (
                np.count_nonzero(layout_cluster[0, :]) * 2 > layout_cluster.shape[1]
                and np.count_nonzero(layout_cluster[-1, :]) * 2 > layout_cluster.shape[1]
            )
            or (
                np.count_nonzero(layout_cluster[:, 0]) * 2 > layout_cluster.shape[0]
                and np.count_nonzero(layout_cluster[:, -1]) * 2 > layout_cluster.shape[0]
            )
        )
        # A single component covering most of both opposite edges is more
        # likely to surround a multi-character word than to be its strokes.
        is_text_line = (
            layout_rect[2] - layout_rect[0]
            >= 1.5 * (layout_rect[3] - layout_rect[1])
        )
        if is_text_line and border_covered:
            _, labels = cv2.connectedComponents(
                layout_cluster.astype(np.uint8), connectivity=8
            )
            encloses_layout = False
            for first, last in (
                (labels[0, :], labels[-1, :]),
                (labels[:, 0], labels[:, -1]),
            ):
                first_counts = np.bincount(first, minlength=int(labels.max()) + 1)
                last_counts = np.bincount(last, minlength=len(first_counts))
                covers_both_sides = (
                    (first_counts * 2 > len(first))
                    & (last_counts * 2 > len(last))
                )
                covers_both_sides[0] = False
                if np.any(covers_both_sides):
                    encloses_layout = True
                    break
            if encloses_layout:
                record["status"] = "rejected_enclosing_background"
                continue
        ys, xs = np.nonzero(cluster)
        cx0, cx1 = int(xs.min()), int(xs.max()) + 1
        cy0, cy1 = int(ys.min()), int(ys.max()) + 1
        sy, sx = _adaptive_uniform_grid_points(cluster[cy0:cy1, cx0:cx1])
        color_samples = crop[cy0 + sy, cx0 + sx]
        mean_bgr = np.mean(color_samples, axis=0)
        text_distances = np.sum((growth_crop - mean_bgr) ** 2, axis=2)
        seed = np.zeros(text_distances.shape, dtype=bool)
        seed[
            y0 - gy0:y0 - gy0 + y1 - y0,
            x0 - gx0:x0 - gx0 + x1 - x0,
        ] = cluster
        grown = _grow_mask_from_seed(
            seed, growth_crop, text_distances, adjacent_limit, text_limit
        )
        cleaned, contours = _mask_contours_for_frame(
            grown.astype(np.uint8), mask_rect, frame_width, frame_height,
            component_area,
        )
        span, required_span = _mask_length_span(cleaned, rect)
        record["mask_length_span_px"] = span
        record["expanded_length_span_px"] = required_span
        if not contours or not required_span or span * 2 < required_span:
            record["status"] = "rejected_mask_too_short"
            continue
        contrast, contrast_count = _contrast_from_mask_background(
            cleaned, text_distances
        )
        record["mask_contrast"] = float(contrast)
        if contrast <= min_contrast:
            record["status"] = "rejected_mask_contrast"
            continue
        selected_rank = rank
        record["status"] = "geometry_verified"
        record["selected"] = True
        record["ocr_text_match_used"] = False
        color = tuple(int(round(float(c))) for c in mean_bgr[::-1])
        selected = (
            cleaned, text_distances, contrast, sample_count, background_color,
            color, mask_rect, contrast_count, int(len(color_samples)),
        )
        break

    if diagnostics is not None:
        diagnostics.update({
            "peak_evaluations": records,
            "selected_peak_rank": selected_rank,
            "selected_layout_score": (
                record_by_rank[selected_rank]["layout_score"]
                if selected_rank is not None else None
            ),
            "ocr_text_match_used": False,
            "character_targets": sorted(targets),
            "verification_character_box_count": len(polygon_masks),
            "status": (
                "selected_geometry_verified_color_peak"
                if selected is not None else "no_geometric_mask_candidate"
            ),
        })
    if selected is not None:
        return selected
    return (
        empty_mask, background_distances, 0.0, sample_count, background_color,
        None, mask_rect, 0, 0,
    )


def _foreground_layout_score(
    color_cluster: np.ndarray,
    layout_rect: tuple[int, int, int, int],
    expected_text: str | None,
) -> float:
    x0, y0, x1, y1 = layout_rect
    layout = color_cluster[y0:y1, x0:x1]
    height, width = layout.shape
    if height == 0 or width == 0 or not np.any(layout):
        return 0.0

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        layout.astype(np.uint8),
        connectivity=8,
    )
    minimum_area = max(2, round(height * 0.02))
    components = []
    component_labels = []
    for label in range(1, count):
        component_width = int(stats[label, cv2.CC_STAT_WIDTH])
        component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        height_ratio = component_height / height
        width_ratio = component_width / width
        if (
            area < minimum_area
            or height_ratio < 0.1
            or height_ratio > 1.15
        ):
            continue
        density = area / max(1, component_width * component_height)
        aspect_ratio = component_width / max(1, component_height)
        quality = math.exp(-abs(height_ratio - 0.62) / 0.42)
        if width_ratio > 0.72 and aspect_ratio > 2.5 and density > 0.55:
            quality *= 0.12
        components.append(
            (
                int(stats[label, cv2.CC_STAT_LEFT]),
                int(stats[label, cv2.CC_STAT_LEFT] + component_width),
                float(centroids[label, 1]) / height,
                quality,
            )
        )
        component_labels.append(label)
    if not components:
        return 0.0

    components.sort()
    center_rows = [component[2] for component in components]
    vertical_alignment = math.exp(
        -float(np.std(center_rows)) / 0.2
    )
    # Count occupied positions, not the span between distant fragments.
    valid_pixels = np.isin(labels, component_labels)
    long_axis = 0 if width >= height else 1
    occupied_length = int(
        np.count_nonzero(np.any(valid_pixels, axis=long_axis))
    )
    line_length = width if width >= height else height
    line_coverage = min(1.0, occupied_length / (0.5 * line_length))
    score = (
        float(np.mean([component[3] for component in components]))
        * line_coverage
        * vertical_alignment
    )
    widest_row_coverage = float(np.max(np.count_nonzero(layout, axis=1))) / width
    if widest_row_coverage > 0.75:
        score *= max(0.1, 1.0 - (widest_row_coverage - 0.75) * 3.0)
    return score


def _mask_contours_for_frame(
    mask: np.ndarray,
    rect: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    minimum_component_area: int,
) -> tuple[np.ndarray, list[dict]]:
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8),
        connectivity=8,
    )
    cleaned = np.zeros(mask.shape, dtype=np.uint8)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= minimum_component_area:
            cleaned[labels == label] = 255
    if not np.any(cleaned):
        return cleaned, []

    contours, hierarchy = cv2.findContours(
        cleaned,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if hierarchy is None:
        return cleaned, []
    x0, y0, _x1, _y1 = rect
    saved = []
    for index, contour in enumerate(contours):
        is_hole = int(hierarchy[0][index][3]) >= 0
        if len(contour) < 3:
            points = contour.reshape(-1, 2)
            if not is_hole and len(points):
                px, py = (int(value) for value in points[0])
                component_label = int(labels[py, px])
                if component_label <= 0:
                    continue
                component_y, component_x = np.nonzero(
                    labels == component_label
                )
                saved.append(
                    {
                        "is_hole": False,
                        "pixel_values": [
                            (
                                float((x0 + int(px)) / frame_width),
                                float((y0 + int(py)) / frame_height),
                                255,
                            )
                            for px, py in zip(component_x, component_y)
                        ],
                    }
                )
            elif is_hole and len(points):
                px, py = points[:, 0], points[:, 1]
                patch_x0 = max(0, int(px.min()) - 1)
                patch_x1 = min(cleaned.shape[1], int(px.max()) + 2)
                patch_y0 = max(0, int(py.min()) - 1)
                patch_y1 = min(cleaned.shape[0], int(py.max()) + 2)
                patch_y, patch_x = np.indices(
                    (patch_y1 - patch_y0, patch_x1 - patch_x0)
                )
                patch_x += patch_x0
                patch_y += patch_y0
                saved.append(
                    {
                        "is_hole": False,
                        "pixel_values": [
                            (
                                float((x0 + int(px)) / frame_width),
                                float((y0 + int(py)) / frame_height),
                                int(cleaned[int(py), int(px)]),
                            )
                            for py, px in zip(
                                patch_y.reshape(-1),
                                patch_x.reshape(-1),
                            )
                        ],
                    }
                )
            continue
        contour_points = contour.reshape(-1, 2)
        saved.append(
            {
                "is_hole": is_hole,
                "points": [
                    (
                        float((x0 + int(px)) / frame_width),
                        float((y0 + int(py)) / frame_height),
                    )
                    for px, py in contour_points
                ],
            }
        )
    return cleaned, saved


def _difference_threshold_contours(
    mask: np.ndarray,
    offset: tuple[int, int],
    frame_width: int,
    frame_height: int,
) -> list[dict]:
    if (
        not np.any(mask)
        or frame_width <= 0
        or frame_height <= 0
    ):
        return []
    contours, _hierarchy = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    x0, y0 = offset
    saved = []
    for contour in contours:
        points = contour.reshape(-1, 2)
        if not len(points):
            continue
        saved.append(
            {
                "points": [
                    (
                        float((x0 + int(px)) / frame_width),
                        float((y0 + int(py)) / frame_height),
                    )
                    for px, py in points
                ]
            }
        )
    return saved


def _mask_length_span(
    mask: np.ndarray,
    expanded_rect: tuple[int, int, int, int],
) -> tuple[int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0, 0

    x0, y0, x1, y1 = expanded_rect
    expanded_width = x1 - x0
    expanded_height = y1 - y0
    if expanded_width >= expanded_height:
        return int(xs.max() - xs.min() + 1), expanded_width
    return int(ys.max() - ys.min() + 1), expanded_height


_TriggerComponent = tuple[
    tuple[tuple[float, float], ...],
    int,
    float,
    float,
    float,
]
_TriggerDisplayComponent = tuple[
    tuple[tuple[float, float], ...],
    int,
    float,
    float,
    float,
    bool,
]


def _normalized_trigger_components(
    comparison,
    width: int,
    height: int,
) -> tuple[_TriggerComponent, ...]:
    return tuple(
        (
            tuple(
                (x / width, y / height)
                for x, y in component.contour
            ),
            component.area_pixels,
            component.area_percent,
            component.min_pixel_difference_percent,
            component.max_pixel_difference_percent,
        )
        for component in comparison.changed_components
    )


def _mark_trigger_component_labels(
    components: tuple[_TriggerComponent, ...],
    max_single_component_percent: float,
) -> tuple[_TriggerDisplayComponent, ...]:
    if not components:
        return ()

    smallest_index = min(
        range(len(components)),
        key=lambda index: components[index][1],
    )
    labeled_indices = {smallest_index}
    over_limit_indices = [
        index
        for index, component in enumerate(components)
        if component[2] > max_single_component_percent
    ]
    if over_limit_indices:
        labeled_indices.add(
            min(
                over_limit_indices,
                key=lambda index: components[index][1],
            )
        )
    return tuple(
        (*component, index in labeled_indices)
        for index, component in enumerate(components)
    )


def _ocr_frame_change_candidates(
    reference_small_bgr: np.ndarray,
    reference_gray: np.ndarray,
    current_small_bgr: np.ndarray,
    current_gray: np.ndarray,
    recognized_boxes: list[OverlayBox],
    similarity_settings: ImageSimilaritySettings | None = None,
    exclusions: list[dict] | None = None,
    include_display_components: bool = True,
    include_key_differences: bool = True,
) -> tuple[
    int,
    float,
    bool,
    bool,
    tuple[_TriggerDisplayComponent, ...],
    tuple[_TriggerDisplayComponent, ...],
]:
    small_height, small_width = current_small_bgr.shape[:2]
    recognized_mask = np.zeros((small_height, small_width), dtype=bool)
    for box in recognized_boxes:
        x0, y0, x1, y1 = _source_pixel_rect(box, small_width, small_height)
        recognized_mask[y0:y1, x0:x1] = True
    ignored_mask = _exclusion_mask(
        small_height,
        small_width,
        exclusions,
    )
    comparison_mask = ~(recognized_mask | ignored_mask)

    comparison = compare_images(
        reference_small_bgr,
        current_small_bgr,
        comparison_mask,
        frame_area_pixels=small_width * small_height,
        ratio_area_pixels=small_width * small_height,
        settings=similarity_settings,
        include_regions=include_display_components,
        include_pixel_difference_extrema=(
            include_display_components and include_key_differences
        ),
        include_percentile_95=False,
    )
    changed_pixel_count = comparison.changed_pixel_count
    changed_pixel_ratio = comparison.changed_pixel_ratio
    pixel_change_candidate = not comparison.is_same
    pixel_components = (
        _normalized_trigger_components(
            comparison,
            small_width,
            small_height,
        )
        if include_display_components
        else ()
    )

    contrast_increase_candidate = False
    contrast_mask = np.zeros((small_height, small_width), dtype=bool)
    gray_valid_mask = ~_exclusion_mask(
        *reference_gray.shape[:2],
        exclusions,
    )
    for box in recognized_boxes:
        contrast_before = _box_luminance_contrast(
            reference_gray,
            box,
            gray_valid_mask,
        )
        contrast_after = _box_luminance_contrast(
            current_gray,
            box,
            gray_valid_mask,
        )
        if (
            contrast_after - contrast_before
            >= _OCR_FRAME_CHANGE_CONTRAST_DELTA
        ):
            contrast_increase_candidate = True
            x0, y0, x1, y1 = _source_pixel_rect(
                box,
                small_width,
                small_height,
            )
            contrast_mask[y0:y1, x0:x1] = ~ignored_mask[y0:y1, x0:x1]
    contrast_components = ()
    if contrast_increase_candidate:
        contrast_comparison = compare_images(
            reference_small_bgr,
            current_small_bgr,
            contrast_mask,
            frame_area_pixels=small_width * small_height,
            ratio_area_pixels=small_width * small_height,
            settings=similarity_settings,
            include_regions=include_display_components,
            include_pixel_difference_extrema=(
                include_display_components and include_key_differences
            ),
            include_percentile_95=False,
        )
        if include_display_components:
            contrast_components = _normalized_trigger_components(
                contrast_comparison,
                small_width,
                small_height,
            )
    return (
        changed_pixel_count,
        changed_pixel_ratio,
        pixel_change_candidate,
        contrast_increase_candidate,
        pixel_components,
        contrast_components,
    )


class _OCRFrameChangeGate:
    """Trigger OCR when a sampled frame changes enough from the OCR baseline."""

    def __init__(
        self,
        similarity_settings: ImageSimilaritySettings | None = None,
    ) -> None:
        self.reference_small_bgr: np.ndarray | None = None
        self.reference_gray: np.ndarray | None = None
        self.similarity_settings = (
            similarity_settings or ImageSimilaritySettings()
        )

    def evaluate(
        self,
        current_small_bgr: np.ndarray,
        current_gray: np.ndarray,
        recognized_boxes: list[OverlayBox],
        exclusions: list[dict] | None = None,
        include_display_components: bool = True,
        include_key_differences: bool = True,
    ) -> dict:
        if (
            self.reference_small_bgr is None
            or self.reference_gray is None
            or self.reference_small_bgr.shape != current_small_bgr.shape
            or self.reference_gray.shape != current_gray.shape
        ):
            return {
                "triggered": True,
                "candidate": False,
                "reason": "first_frame",
                "changed_pixel_count": 0,
                "changed_pixel_ratio": 0.0,
                "changed_components": (),
            }

        (
            changed_pixel_count,
            changed_pixel_ratio,
            pixel_candidate,
            contrast_candidate,
            pixel_components,
            contrast_components,
        ) = _ocr_frame_change_candidates(
            self.reference_small_bgr,
            self.reference_gray,
            current_small_bgr,
            current_gray,
            recognized_boxes,
            self.similarity_settings,
            exclusions,
            include_display_components,
            include_key_differences,
        )
        candidate = pixel_candidate or contrast_candidate
        if not candidate:
            return {
                "triggered": False,
                "candidate": False,
                "reason": "below_threshold",
                "changed_pixel_count": changed_pixel_count,
                "changed_pixel_ratio": changed_pixel_ratio,
                "changed_components": (),
            }

        if pixel_candidate and contrast_candidate:
            reason = "pixel_and_contrast_threshold"
        elif pixel_candidate:
            reason = "pixel_change_threshold"
        else:
            reason = "recognized_box_contrast_increase"
        display_candidates = list(pixel_components) if pixel_candidate else []
        if contrast_candidate:
            display_candidates.extend(contrast_components)
        if include_key_differences and include_display_components:
            changed_components = _mark_trigger_component_labels(
                tuple(display_candidates),
                self.similarity_settings.max_single_component_percent,
            )
        else:
            changed_components = tuple(
                (*component, False)
                for component in display_candidates
            )
        return {
            "triggered": True,
            "candidate": True,
            "reason": reason,
            "changed_pixel_count": changed_pixel_count,
            "changed_pixel_ratio": changed_pixel_ratio,
            "changed_components": tuple(changed_components),
        }

    def mark_baseline(
        self,
        current_small_bgr: np.ndarray,
        current_gray: np.ndarray,
    ) -> None:
        self.reference_small_bgr = current_small_bgr.copy()
        self.reference_gray = current_gray.copy()


def _text_key(value: str) -> str:
    key = "".join(
        character.casefold()
        for character in value
        if not character.isspace()
        and not unicodedata.category(character).startswith("P")
    )
    # Punctuation-only detections have no text evidence for matching.
    return key or "".join(value.casefold().split())


def _same_ocr_track_text(left: str, right: str) -> bool:
    return _text_key(left) == _text_key(right)


def _extend_bounds_to_nearby_glyph_pixels(
    frame: np.ndarray,
    raw_rect: tuple[int, int, int, int],
    refined_rect: tuple[int, int, int, int],
    text_color: tuple[int, int, int] | None,
    exclude_rects: tuple[tuple[int, int, int, int], ...] = (),
) -> tuple[int, int, int, int]:
    if text_color is None:
        return refined_rect

    raw_x0, raw_y0, raw_x1, raw_y1 = raw_rect
    x0, y0, x1, y1 = refined_rect
    color_rgb = np.asarray(text_color, dtype=np.float32)
    margin = max(2, round((raw_y1 - raw_y0) * 0.05))
    minimum_height = max(3, round((y1 - y0) * 0.35))
    minimum_area = max(8, round((y1 - y0) * 0.12))

    for side in ("left", "right"):
        region_x0, region_x1 = (
            (raw_x0, x0) if side == "left" else (x1, raw_x1)
        )
        if region_x1 <= region_x0:
            continue
        pixels = frame[raw_y0:raw_y1, region_x0:region_x1, ::-1].astype(
            np.float32
        )
        color_mask = (
            np.max(np.abs(pixels - color_rgb), axis=2) <= 48.0
        ).astype(np.uint8)
        for excluded_x0, excluded_y0, excluded_x1, excluded_y1 in (
            exclude_rects
        ):
            clipped_x0 = max(region_x0, excluded_x0)
            clipped_y0 = max(raw_y0, excluded_y0)
            clipped_x1 = min(region_x1, excluded_x1)
            clipped_y1 = min(raw_y1, excluded_y1)
            if clipped_x1 > clipped_x0 and clipped_y1 > clipped_y0:
                color_mask[
                    clipped_y0 - raw_y0:clipped_y1 - raw_y0,
                    clipped_x0 - region_x0:clipped_x1 - region_x0,
                ] = 0

        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            color_mask,
            connectivity=8,
        )
        components = []
        for label in range(1, count):
            component_area = int(stats[label, cv2.CC_STAT_AREA])
            component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
            if (
                component_area < minimum_area
                or component_height < minimum_height
            ):
                continue
            component_x0 = region_x0 + int(stats[label, cv2.CC_STAT_LEFT])
            component_x1 = component_x0 + int(stats[label, cv2.CC_STAT_WIDTH])
            component_y0 = raw_y0 + int(stats[label, cv2.CC_STAT_TOP])
            component_y1 = component_y0 + component_height
            vertical_overlap = max(
                0,
                min(y1, component_y1) - max(y0, component_y0),
            )
            if vertical_overlap < minimum_height * 0.5:
                continue
            gap = (
                x0 - component_x1
                if side == "left"
                else component_x0 - x1
            )
            if 0 <= gap <= margin * 2:
                components.append((gap, component_x0, component_x1))
        if components:
            _gap, component_x0, component_x1 = min(components)
            if side == "left":
                x0 = max(raw_x0, min(x0, component_x0 - margin))
            else:
                x1 = min(raw_x1, max(x1, component_x1 + margin))

    return x0, y0, x1, y1


def _is_numeric_only_text(value: str) -> bool:
    digits = "".join(
        character
        for character in value
        if not character.isspace()
        and not unicodedata.category(character).startswith("P")
    )
    return bool(digits) and all(character.isdigit() for character in digits)


def _edge_separator_counts(value: str) -> tuple[int, int]:
    def is_separator(character: str) -> bool:
        return character.isspace() or unicodedata.category(character).startswith("P")

    start = 0
    while start < len(value) and is_separator(value[start]):
        start += 1
    end = len(value)
    while end > start and is_separator(value[end - 1]):
        end -= 1
    return start, len(value) - end


def _text_parts(value: str) -> tuple[list[str], dict[str, str]]:
    characters: list[str] = []
    gaps: dict[str, str] = {}
    offset = 0
    for character in value:
        if character.isspace() or unicodedata.category(character).startswith("P"):
            position = str(offset)
            gaps[position] = gaps.get(position, "") + (
                " " if character.isspace() else character
            )
        else:
            characters.append(character)
            offset += len(character.casefold())
    return characters, gaps


def _gap_tokens(gap: str) -> list[tuple[str, int]]:
    spaces = 0
    punctuation = 0
    tokens = []
    for character in gap:
        if character == " ":
            index = spaces
            spaces += 1
        else:
            index = punctuation
            punctuation += 1
        tokens.append((character, index))
    return tokens


def _record_text_vote(state: dict, text: str) -> None:
    _, observed = _text_parts(text)
    previous_total = state["total"]
    state["total"] += 1
    gaps = state["gaps"]
    for position in gaps.keys() | observed.keys():
        if position not in gaps:
            gaps[position] = {
                "counts": {},
                "variants": {"": previous_total} if previous_total else {},
            }
        gap = gaps[position]
        value = observed.get(position, "")
        gap["variants"][value] = gap["variants"].get(value, 0) + 1
        for character, index in _gap_tokens(value):
            counts = gap["counts"].setdefault(character, [])
            while len(counts) <= index:
                counts.append(0)
            counts[index] += 1


def _voted_gap(gap: dict, total: int, current: str) -> str:
    current_tokens = set(_gap_tokens(current))
    counts = gap["counts"]
    selected = set()
    for index, count in enumerate(counts.get(" ", [])):
        if count * 2 > total or (
            count * 2 == total and (" ", index) in current_tokens
        ):
            selected.add((" ", index))
    punctuation_counts = {
        character: values
        for character, values in counts.items()
        if character != " "
    }
    punctuation_slots = max(
        (len(values) for values in punctuation_counts.values()), default=0
    )
    for index in range(punctuation_slots):
        choices = {
            character: values[index] if index < len(values) else 0
            for character, values in punctuation_counts.items()
        }
        choices[""] = total - sum(choices.values())
        highest = max(choices.values())
        winners = {
            character for character, count in choices.items()
            if count == highest
        }
        previous = next(
            (
                character
                for character, slot in current_tokens
                if character != " " and slot == index
            ),
            "",
        )
        chosen = previous if previous in winners else min(winners)
        if chosen:
            selected.add((chosen, index))
    if not selected:
        return ""
    variants = gap["variants"]

    def rank(value: str) -> tuple[int, int, int, bool]:
        tokens = set(_gap_tokens(value))
        return (
            len(tokens & selected),
            -len(tokens - selected),
            variants[value],
            value == current,
        )

    # Use observed ordering when combining independently elected characters.
    representative = max(variants, key=rank)
    result = [token for token in _gap_tokens(representative) if token in selected]
    for token in sorted(selected - set(result)):
        source = max(
            (value for value in variants if token in _gap_tokens(value)),
            key=rank,
        )
        sequence = _gap_tokens(source)
        position = sequence.index(token)
        before = next(
            (item for item in reversed(sequence[:position]) if item in result),
            None,
        )
        after = next(
            (item for item in sequence[position + 1:] if item in result),
            None,
        )
        if before is not None:
            result.insert(result.index(before) + 1, token)
        elif after is not None:
            result.insert(result.index(after), token)
        else:
            result.append(token)
    return "".join(character for character, _index in result)


def _vote_text(state: dict, current: str, observed: str) -> str:
    _record_text_vote(state, observed)
    characters, current_gaps = _text_parts(current)
    output = []
    offset = 0
    for character in characters:
        position = str(offset)
        if position in state["gaps"]:
            output.append(
                _voted_gap(
                    state["gaps"][position],
                    state["total"],
                    current_gaps.get(position, ""),
                )
            )
        output.append(character)
        offset += len(character.casefold())
    position = str(offset)
    if position in state["gaps"]:
        output.append(
            _voted_gap(
                state["gaps"][position],
                state["total"],
                current_gaps.get(position, ""),
            )
        )
    return "".join(output)


def _iou(left: OverlayBox, right: tuple[float, float, float, float]) -> float:
    return _rect_iou(
        left.source_rect,
        right,
    )


def _rect_iou(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    left_x, left_y, left_width, left_height = left
    x, y, width, height = right
    x1 = max(left_x, x)
    y1 = max(left_y, y)
    x2 = min(left_x + left_width, x + width)
    y2 = min(left_y + left_height, y + height)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = left_width * left_height + width * height - intersection
    return intersection / max(1e-9, union)


def _rects_are_duplicate_detections(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
    allow_edge_aligned_width_drift: bool = True,
) -> bool:
    left_x, left_y, left_width, left_height = left
    right_x, right_y, right_width, right_height = right
    if min(left_width, left_height, right_width, right_height) <= 0:
        return False

    intersection_width = max(
        0.0,
        min(left_x + left_width, right_x + right_width)
        - max(left_x, right_x),
    )
    intersection_height = max(
        0.0,
        min(left_y + left_height, right_y + right_height)
        - max(left_y, right_y),
    )
    smaller_area = min(
        left_width * left_height,
        right_width * right_height,
    )
    overlap_of_smaller = (
        intersection_width * intersection_height
        / max(1e-9, smaller_area)
    )
    horizontal_overlap = intersection_width / min(left_width, right_width)
    if overlap_of_smaller < 0.8 or horizontal_overlap < 0.85:
        return False

    left_center_x = left_x + left_width / 2
    right_center_x = right_x + right_width / 2
    left_center_y = left_y + left_height / 2
    right_center_y = right_y + right_height / 2
    height_ratio = max(
        left_height / right_height,
        right_height / left_height,
    )
    width_ratio = max(
        left_width / right_width,
        right_width / left_width,
    )
    center_y_delta = abs(left_center_y - right_center_y)
    similar_line_size = height_ratio <= 1.5 and width_ratio <= 1.4
    compact_to_tall_duplicate = (
        height_ratio >= 1.3
        and width_ratio <= 1.2
        and center_y_delta <= max(left_height, right_height) * 0.2
    )
    center_x_close = (
        abs(left_center_x - right_center_x)
        <= max(left_width, right_width) * 0.04
    )
    horizontal_edge_aligned = min(
        abs(left_x - right_x),
        abs(
            left_x + left_width
            - right_x
            - right_width
        ),
    ) <= max(left_width, right_width) * 0.02
    horizontal_position_matches = center_x_close or (
        allow_edge_aligned_width_drift and horizontal_edge_aligned
    )
    return (
        (similar_line_size or compact_to_tall_duplicate)
        and horizontal_position_matches
        and center_y_delta <= max(left_height, right_height) * 0.25
    )


def _rect_axis_within_expanded_anchor(
    anchor_start: float,
    anchor_size: float,
    candidate_start: float,
    candidate_size: float,
    expansion_pixels: int,
    frame_size: int,
) -> bool:
    if frame_size <= 0:
        return False
    margin = expansion_pixels / frame_size
    lower = max(0.0, anchor_start - margin)
    upper = min(1.0, anchor_start + anchor_size + margin)
    epsilon = 1e-9
    return (
        candidate_start >= lower - epsilon
        and candidate_start + candidate_size <= upper + epsilon
    )


def _horizontal_overrun_pixels(
    anchor: tuple[float, float, float, float],
    candidate: tuple[float, float, float, float],
    expansion_pixels: int,
    frame_width: int,
) -> float:
    if frame_width <= 0:
        return float("inf")
    anchor_x, _anchor_y, anchor_width, _anchor_height = anchor
    candidate_x, _candidate_y, candidate_width, _candidate_height = candidate
    lower = max(0.0, anchor_x - expansion_pixels / frame_width)
    upper = min(
        1.0,
        anchor_x + anchor_width + expansion_pixels / frame_width,
    )
    return max(
        0.0,
        (lower - candidate_x) * frame_width,
        (candidate_x + candidate_width - upper) * frame_width,
    )


def _horizontal_rect_matches_anchor(
    anchor: tuple[float, float, float, float],
    candidate: tuple[float, float, float, float],
    expansion_pixels: int,
    frame_width: int,
) -> bool:
    anchor_x, _anchor_y, anchor_width, _anchor_height = anchor
    candidate_x, _candidate_y, candidate_width, _candidate_height = candidate
    if not _rect_axis_within_expanded_anchor(
        anchor_x,
        anchor_width,
        candidate_x,
        candidate_width,
        expansion_pixels,
        frame_width,
    ):
        return False
    margin = expansion_pixels / frame_width if frame_width > 0 else 0.0
    anchor_right = anchor_x + anchor_width
    candidate_right = candidate_x + candidate_width
    return (
        abs(candidate_x - anchor_x) <= margin + 1e-9
        and abs(candidate_right - anchor_right) <= margin + 1e-9
    )


def _trim_edge_separators_for_match(
    anchor: tuple[float, float, float, float],
    candidate: tuple[float, float, float, float],
    detected_text: str,
    expansion_pixels: int,
    frame_width: int,
) -> tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
] | None:
    if frame_width <= 0:
        return None
    anchor_x, anchor_y, anchor_width, anchor_height = anchor
    candidate_x, candidate_y, candidate_width, candidate_height = candidate
    leading_separators, trailing_separators = _edge_separator_counts(
        detected_text
    )
    margin = expansion_pixels / frame_width
    anchor_right = anchor_x + anchor_width
    candidate_right = candidate_x + candidate_width
    candidate_core_x, candidate_core_right = candidate_x, candidate_right

    if candidate_x < anchor_x - margin:
        if leading_separators == 0:
            return None
        candidate_core_x = anchor_x

    if candidate_right > anchor_right + margin:
        if trailing_separators == 0:
            return None
        candidate_core_right = anchor_right

    if candidate_core_right <= candidate_core_x:
        return None
    return (
        anchor,
        (
            candidate_core_x,
            candidate_y,
            candidate_core_right - candidate_core_x,
            candidate_height,
        ),
    )


def _track_rect_matches_detection(
    anchor: tuple[float, float, float, float],
    anchor_text: str,
    candidate: tuple[float, float, float, float],
    candidate_text: str,
    expansion_pixels: int,
    frame_width: int,
    frame_height: int,
) -> tuple[bool, bool]:
    anchor_x, anchor_y, anchor_width, anchor_height = anchor
    candidate_x, candidate_y, candidate_width, candidate_height = candidate
    if not _rect_axis_within_expanded_anchor(
        anchor_y,
        anchor_height,
        candidate_y,
        candidate_height,
        expansion_pixels,
        frame_height,
    ):
        return False, False
    if _rect_axis_within_expanded_anchor(
        anchor_x,
        anchor_width,
        candidate_x,
        candidate_width,
        expansion_pixels,
        frame_width,
    ):
        return True, False

    char_count = max(1, len(_text_key(anchor_text)))
    char_width_pixels = anchor_width * frame_width / char_count
    if (
        _horizontal_overrun_pixels(
            anchor,
            candidate,
            expansion_pixels,
            frame_width,
        )
        > char_width_pixels
        or not any(_edge_separator_counts(candidate_text))
    ):
        return False, False
    trimmed_rects = _trim_edge_separators_for_match(
        anchor,
        candidate,
        candidate_text,
        expansion_pixels,
        frame_width,
    )
    if trimmed_rects is None:
        return False, False
    anchor_core, candidate_core = trimmed_rects
    if not _horizontal_rect_matches_anchor(
        anchor_core,
        candidate_core,
        expansion_pixels,
        frame_width,
    ):
        return False, False
    return True, True


def _refine_ocr_bounds(
    item: list | tuple,
    source_text: str,
    raw_rect: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    frame: np.ndarray | None = None,
    exclude_rects: tuple[tuple[int, int, int, int], ...] = (),
) -> tuple[tuple[int, int, int, int], str] | None:
    if len(item) < 6:
        return None

    word_boxes, word_contents, word_confidences = item[3:6]
    if not (
        isinstance(word_boxes, (list, tuple))
        and isinstance(word_contents, (list, tuple))
        and isinstance(word_confidences, (list, tuple))
        and len(word_boxes) == len(word_contents) == len(word_confidences)
        and word_boxes
    ):
        return None

    def compact_text(value: object) -> str:
        return "".join(
            char.casefold() for char in str(value) if not char.isspace()
        )

    if compact_text("".join(str(value) for value in word_contents)) != compact_text(
        source_text
    ):
        return None

    x0, y0, x1, y1 = raw_rect
    max_padding = max(3, round((y1 - y0) * 0.15))
    edge_indices: set[int] = set()
    non_space_indices = [
        index
        for index, content in enumerate(word_contents)
        if str(content).strip()
    ]
    refinement_text_color = None
    if frame is not None and non_space_indices:
        refinement_text_color, _font_size = estimate_text_style(
            frame,
            x0,
            y0,
            x1,
            y1,
            exclude_rects=exclude_rects,
        )
        if refinement_text_color is not None:
            support: dict[int, int] = {}
            for index in non_space_indices:
                content = str(word_contents[index]).strip()
                if len(content) != 1 or not content.isalnum():
                    continue
                try:
                    points = np.asarray(
                        word_boxes[index],
                        dtype=np.float32,
                    ).reshape(-1, 2)
                    confidence = float(word_confidences[index])
                except (TypeError, ValueError):
                    continue
                if (
                    points.shape[0] < 4
                    or not np.isfinite(points).all()
                    or not np.isfinite(confidence)
                ):
                    continue
                char_x0 = max(x0, 0, int(math.floor(points[:, 0].min())))
                char_y0 = max(y0, 0, int(math.floor(points[:, 1].min())))
                char_x1 = min(
                    x1,
                    frame_width,
                    int(math.ceil(points[:, 0].max())),
                )
                char_y1 = min(
                    y1,
                    frame_height,
                    int(math.ceil(points[:, 1].max())),
                )
                if char_x1 <= char_x0 or char_y1 <= char_y0:
                    continue
                pixels = frame[
                    char_y0:char_y1,
                    char_x0:char_x1,
                    ::-1,
                ].astype(np.float32)
                color_mask = (
                    np.max(
                        np.abs(
                            pixels
                            - np.asarray(
                                refinement_text_color,
                                dtype=np.float32,
                            )
                        ),
                        axis=2,
                    )
                    <= 48.0
                ).astype(np.uint8)
                for excluded_x0, excluded_y0, excluded_x1, excluded_y1 in (
                    exclude_rects
                ):
                    clipped_x0 = max(char_x0, excluded_x0)
                    clipped_y0 = max(char_y0, excluded_y0)
                    clipped_x1 = min(char_x1, excluded_x1)
                    clipped_y1 = min(char_y1, excluded_y1)
                    if clipped_x1 > clipped_x0 and clipped_y1 > clipped_y0:
                        color_mask[
                            clipped_y0 - char_y0:clipped_y1 - char_y0,
                            clipped_x0 - char_x0:clipped_x1 - char_x0,
                        ] = False
                count, _labels, stats, _centroids = (
                    cv2.connectedComponentsWithStats(
                        color_mask,
                        connectivity=8,
                    )
                )
                glyph_min_height = max(
                    3,
                    round((char_y1 - char_y0) * 0.35),
                )
                support[index] = sum(
                    int(stats[label, cv2.CC_STAT_AREA])
                    for label in range(1, count)
                    if int(stats[label, cv2.CC_STAT_HEIGHT])
                    >= glyph_min_height
                )

            supported_counts = [
                count for count in support.values() if count > 0
            ]
            if supported_counts:
                minimum_support = max(
                    8,
                    round(float(np.median(supported_counts)) * 0.12),
                )
                remaining = list(non_space_indices)
                while remaining:
                    index = remaining[0]
                    content = str(word_contents[index]).strip()
                    try:
                        confidence = float(word_confidences[index])
                    except (TypeError, ValueError):
                        break
                    if (
                        len(content) != 1
                        or not content.isalnum()
                        or confidence >= 0.85
                        or support.get(index, minimum_support)
                        >= minimum_support
                    ):
                        break
                    edge_indices.add(index)
                    remaining.pop(0)
                remaining = [
                    index for index in non_space_indices
                    if index not in edge_indices
                ]
                while remaining:
                    index = remaining[-1]
                    content = str(word_contents[index]).strip()
                    try:
                        confidence = float(word_confidences[index])
                    except (TypeError, ValueError):
                        break
                    if (
                        len(content) != 1
                        or not content.isalnum()
                        or confidence >= 0.85
                        or support.get(index, minimum_support)
                        >= minimum_support
                    ):
                        break
                    edge_indices.add(index)
                    remaining.pop()

    char_bounds = []
    for index, (content, word_box, confidence) in enumerate(zip(
        word_contents,
        word_boxes,
        word_confidences,
    )):
        if index in edge_indices:
            continue
        if not str(content).strip():
            continue
        try:
            confidence = float(confidence)
            points = np.asarray(word_box, dtype=np.float32).reshape(-1, 2)
        except (TypeError, ValueError):
            return None
        if (
            not np.isfinite(confidence)
            or confidence < 0.35
            or points.shape[0] < 4
            or not np.isfinite(points).all()
        ):
            return None

        left = float(points[:, 0].min())
        top = float(points[:, 1].min())
        right = float(points[:, 0].max())
        bottom = float(points[:, 1].max())
        if (
            right <= left
            or bottom <= top
            or left < x0 - max_padding
            or top < y0 - max_padding
            or right > x1 + max_padding
            or bottom > y1 + max_padding
        ):
            return None
        char_bounds.append((left, top, right, bottom))

    if not char_bounds:
        return None

    margin = max(2, round((y1 - y0) * 0.05))
    refined_x0 = max(
        0,
        math.floor(min(left for left, _, _, _ in char_bounds)) - margin,
    )
    refined_y0 = max(
        0,
        math.floor(min(top for _, top, _, _ in char_bounds)) - margin,
    )
    refined_x1 = min(
        frame_width,
        math.ceil(max(right for _, _, right, _ in char_bounds)) + margin,
    )
    refined_y1 = min(
        frame_height,
        math.ceil(max(bottom for _, _, _, bottom in char_bounds)) + margin,
    )
    if frame is not None:
        (
            refined_x0,
            refined_y0,
            refined_x1,
            refined_y1,
        ) = _extend_bounds_to_nearby_glyph_pixels(
            frame,
            raw_rect,
            (refined_x0, refined_y0, refined_x1, refined_y1),
            refinement_text_color,
            exclude_rects,
        )
    raw_width = x1 - x0
    refined_width = refined_x1 - refined_x0
    raw_height = y1 - y0
    refined_height = refined_y1 - refined_y0
    width_reduction = raw_width - refined_width
    height_reduction = raw_height - refined_height
    extends_past_detector_box = (
        refined_x0 < x0
        or refined_y0 < y0
        or refined_x1 > x1
        or refined_y1 > y1
    )
    if (
        refined_width < max(1, math.ceil(raw_width * 0.45))
        or refined_height < max(1, math.ceil(raw_height * 0.25))
        or (
            width_reduction < max(8, round(raw_width * 0.05))
            and height_reduction < max(8, round(raw_height * 0.05))
            and not extends_past_detector_box
        )
    ):
        return None
    refined_text = "".join(
        str(content)
        for index, content in enumerate(word_contents)
        if index not in edge_indices
    ).strip()
    return (
        (refined_x0, refined_y0, refined_x1, refined_y1),
        refined_text or source_text,
    )


def _clip_bounds_to_neighbor_lines(
    rect: tuple[int, int, int, int],
    raw_rect: tuple[int, int, int, int],
    candidate_rects: list[tuple[int, int, int, int]],
    frame_height: int,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = rect
    raw_x0, raw_y0, raw_x1, raw_y1 = raw_rect
    raw_center_y = (raw_y0 + raw_y1) / 2
    raw_width = raw_x1 - raw_x0
    above = []
    below = []
    for candidate in candidate_rects:
        if candidate == raw_rect:
            continue
        candidate_x0, candidate_y0, candidate_x1, candidate_y1 = candidate
        candidate_width = candidate_x1 - candidate_x0
        overlap_width = max(
            0,
            min(raw_x1, candidate_x1) - max(raw_x0, candidate_x0),
        )
        if overlap_width / max(1, min(raw_width, candidate_width)) < 0.45:
            continue
        candidate_center_y = (candidate_y0 + candidate_y1) / 2
        center_distance = abs(candidate_center_y - raw_center_y)
        if center_distance < max(
            3.0,
            min(raw_y1 - raw_y0, candidate_y1 - candidate_y0) * 0.45,
        ):
            continue
        if candidate_center_y < raw_center_y:
            above.append((candidate_center_y, candidate))
        else:
            below.append((candidate_center_y, candidate))

    if above:
        nearest_center, candidate = max(above, key=lambda entry: entry[0])
        if candidate[3] <= raw_y0:
            boundary = math.ceil((candidate[3] + raw_y0) / 2)
        else:
            boundary = math.ceil((nearest_center + raw_center_y) / 2)
        y0 = max(y0, int(boundary))
    if below:
        nearest_center, candidate = min(below, key=lambda entry: entry[0])
        if raw_y1 <= candidate[1]:
            boundary = math.floor((raw_y1 + candidate[1]) / 2)
        else:
            boundary = math.floor((nearest_center + raw_center_y) / 2)
        y1 = min(y1, int(boundary))
    y0 = max(0, min(frame_height - 1, y0))
    y1 = max(y0 + 1, min(frame_height, y1))
    return x0, y0, x1, y1


def _has_text_color_pixels_outside_bounds(
    frame: np.ndarray,
    raw_rect: tuple[int, int, int, int],
    refined_bounds: tuple[int, int, int, int],
    text_color: tuple[int, int, int] | None,
    exclude_rects: tuple[tuple[int, int, int, int], ...] = (),
    check_vertical: bool = True,
) -> bool:
    if text_color is None:
        return False

    x0, y0, x1, y1 = raw_rect
    refined_x0, refined_y0, refined_x1, refined_y1 = refined_bounds
    color_rgb = np.asarray(text_color, dtype=np.float32)
    min_height = max(3, math.ceil((y1 - y0) * 0.22))
    min_area = max(4, math.ceil((y1 - y0) * 0.12))

    removed_regions = [
        (x0, y0, refined_x0, y1),
        (refined_x1, y0, x1, y1),
    ]
    if check_vertical:
        removed_regions.extend(
            (
                (refined_x0, y0, refined_x1, refined_y0),
                (refined_x0, refined_y1, refined_x1, y1),
            )
        )
    for region_x0, region_y0, region_x1, region_y1 in removed_regions:
        if region_x1 - region_x0 < 2 or region_y1 - region_y0 < 2:
            continue
        margin_rgb = frame[
            region_y0:region_y1,
            region_x0:region_x1,
            ::-1,
        ].astype(np.float32)
        color_match = np.max(
            np.abs(margin_rgb - color_rgb),
            axis=2,
        ) <= 48.0
        for excluded_x0, excluded_y0, excluded_x1, excluded_y1 in exclude_rects:
            clipped_x0 = max(region_x0, excluded_x0)
            clipped_y0 = max(region_y0, excluded_y0)
            clipped_x1 = min(region_x1, excluded_x1)
            clipped_y1 = min(region_y1, excluded_y1)
            if clipped_x1 > clipped_x0 and clipped_y1 > clipped_y0:
                color_match[
                    clipped_y0 - region_y0:clipped_y1 - region_y0,
                    clipped_x0 - region_x0:clipped_x1 - region_x0,
                ] = False
        if not np.any(color_match):
            continue
        _, _, stats, _ = cv2.connectedComponentsWithStats(
            color_match.astype(np.uint8),
            connectivity=8,
        )
        for component in stats[1:]:
            component_width = int(component[cv2.CC_STAT_WIDTH])
            component_height = int(component[cv2.CC_STAT_HEIGHT])
            component_area = int(component[cv2.CC_STAT_AREA])
            if (
                component_width >= 2
                and component_height >= min_height
                and component_area >= min_area
            ):
                return True
    return False


def _expand_bounds_to_connected_text(
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    text_color: tuple[int, int, int] | None,
    exclude_rects: tuple[tuple[int, int, int, int], ...] = (),
) -> tuple[int, int, int, int]:
    if text_color is None:
        return rect

    x0, y0, x1, y1 = rect
    height, width = frame.shape[:2]
    padding = max(2, min(10, round((y1 - y0) * 0.12)))
    search_x0 = max(0, x0 - padding)
    search_y0 = max(0, y0 - padding)
    search_x1 = min(width, x1 + padding)
    search_y1 = min(height, y1 + padding)
    search_rgb = frame[
        search_y0:search_y1,
        search_x0:search_x1,
        ::-1,
    ].astype(np.float32)
    color_rgb = np.asarray(text_color, dtype=np.float32)
    color_mask = (
        np.max(np.abs(search_rgb - color_rgb), axis=2) <= 80.0
    ).astype(np.uint8)

    for excluded_x0, excluded_y0, excluded_x1, excluded_y1 in exclude_rects:
        clipped_x0 = max(search_x0, excluded_x0)
        clipped_y0 = max(search_y0, excluded_y0)
        clipped_x1 = min(search_x1, excluded_x1)
        clipped_y1 = min(search_y1, excluded_y1)
        if clipped_x1 > clipped_x0 and clipped_y1 > clipped_y0:
            color_mask[
                clipped_y0 - search_y0:clipped_y1 - search_y0,
                clipped_x0 - search_x0:clipped_x1 - search_x0,
            ] = 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        color_mask,
        connectivity=8,
    )
    max_component_area = max(32, min(4096, round((x1 - x0) * (y1 - y0) * 0.25)))
    expanded = [x0, y0, x1, y1]
    for label in range(1, count):
        component_area = int(stats[label, cv2.CC_STAT_AREA])
        if component_area < 3 or component_area > max_component_area:
            continue
        component_x0 = search_x0 + int(stats[label, cv2.CC_STAT_LEFT])
        component_y0 = search_y0 + int(stats[label, cv2.CC_STAT_TOP])
        component_x1 = component_x0 + int(stats[label, cv2.CC_STAT_WIDTH])
        component_y1 = component_y0 + int(stats[label, cv2.CC_STAT_HEIGHT])
        inside_x0 = max(x0, component_x0)
        inside_y0 = max(y0, component_y0)
        inside_x1 = min(x1, component_x1)
        inside_y1 = min(y1, component_y1)
        if inside_x1 <= inside_x0 or inside_y1 <= inside_y0:
            continue
        inside_mask = labels[
            inside_y0 - search_y0:inside_y1 - search_y0,
            inside_x0 - search_x0:inside_x1 - search_x0,
        ] == label
        if int(np.count_nonzero(inside_mask)) < 2:
            continue
        expanded[0] = min(expanded[0], component_x0)
        expanded[1] = min(expanded[1], component_y0)
        expanded[2] = max(expanded[2], component_x1)
        expanded[3] = max(expanded[3], component_y1)

    return tuple(expanded)


def _track_geometry_matches(
    anchor_rect: tuple[float, float, float, float],
    anchor_text: str,
    current_text: str,
    detected_rect: tuple[float, float, float, float],
    detected_text: str,
    tolerance: int,
    frame_width: int,
    frame_height: int,
) -> bool:
    matches, _ = _track_rect_matches_detection(
        anchor_rect,
        anchor_text,
        detected_rect,
        detected_text,
        tolerance,
        frame_width,
        frame_height,
    )
    return matches or _rects_are_duplicate_detections(
        anchor_rect,
        detected_rect,
        allow_edge_aligned_width_drift=(
            _edge_separator_counts(current_text)
            == _edge_separator_counts(detected_text)
        ),
    )


def _boxes_from_ocr(
    frame: np.ndarray,
    raw_result: object,
    exclusions: list[dict],
    timestamp: float,
    end_time: float,
    min_contrast: float = DEFAULT_OCR_MIN_CONTRAST,
    min_confidence_percent: float = DEFAULT_OCR_MIN_CONFIDENCE_PERCENT,
    min_text_height_px: int = DEFAULT_OCR_MIN_TEXT_HEIGHT_PX,
    ocr_diagnostics: list[dict] | None = None,
    exclude_arabic_digits: bool = True,
    exclude_single_character: bool = True,
    excluded_strings: list[str] | None = None,
    box_expansion_percent: float = DEFAULT_OCR_BOX_EXPANSION_PERCENT,
    foreground_difference: float = DEFAULT_OCR_FOREGROUND_DIFFERENCE,
    foreground_cluster_radius: float = (
        DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS
    ),
    mask_growth_adjacent_difference: float = (
        DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE
    ),
    mask_growth_text_difference: float = (
        DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE
    ),
    existing_tracks: list[OverlayBox] | None = None,
    match_tolerance_pixels: int = 0,
    track_anchor_rects: dict | None = None,
    track_anchor_texts: dict | None = None,
    verify_foreground: bool = False,
    verification_hardware_acceleration: bool = False,
    verification_model_path: str = "",
    include_difference_contours: bool = False,
) -> list[OverlayBox]:
    height, width = frame.shape[:2]
    min_contrast = normalize_ocr_min_contrast(min_contrast)
    min_confidence_percent = normalize_ocr_min_confidence_percent(
        min_confidence_percent
    )
    min_text_height_px = normalize_ocr_min_text_height_px(
        min_text_height_px
    )
    box_expansion_percent = normalize_ocr_box_expansion_percent(
        box_expansion_percent
    )
    foreground_difference = normalize_ocr_foreground_difference(
        foreground_difference
    )
    foreground_cluster_radius = normalize_ocr_foreground_cluster_radius(
        foreground_cluster_radius
    )
    mask_growth_adjacent_difference = normalize_ocr_mask_growth_difference(
        mask_growth_adjacent_difference,
        DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
    )
    mask_growth_text_difference = normalize_ocr_mask_growth_difference(
        mask_growth_text_difference,
        DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
    )
    excluded_string_set = set(
        normalize_ocr_excluded_strings(excluded_strings)
    )
    image: QImage | None = None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = []
    reused_track_ids: set[str] = set()
    if not raw_result:
        return boxes
    raw_rects = _ocr_rectangles_by_result(
        raw_result,
        width,
        height,
    )
    expanded_rects = [
        None
        if rect is None
        else _expanded_ocr_rect(
            rect,
            box_expansion_percent,
            width,
            height,
        )
        for rect in raw_rects
    ]
    for candidate_index, item in enumerate(raw_result):
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        source = str(item[1]).strip()
        if not source or not any(char.isalnum() for char in source):
            continue
        if (
            (exclude_arabic_digits and _is_numeric_only_text(source))
            or (exclude_single_character and len(source) == 1)
            or source in excluded_string_set
        ):
            continue
        try:
            confidence = float(item[2])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(confidence):
            continue
        raw_pixel_rect = (
            raw_rects[candidate_index]
            if candidate_index < len(raw_rects)
            else None
        )
        expanded_rect = (
            expanded_rects[candidate_index]
            if candidate_index < len(expanded_rects)
            else None
        )
        if raw_pixel_rect is None or expanded_rect is None:
            continue
        raw_x0, raw_y0, raw_x1, raw_y1 = raw_pixel_rect
        raw_normalized_rect = (
            raw_x0 / width,
            raw_y0 / height,
            (raw_x1 - raw_x0) / width,
            (raw_y1 - raw_y0) / height,
        )
        reusable_track = None
        reusable_score = -1.0
        if (
            existing_tracks
            and confidence * 100.0 >= min_confidence_percent
            and raw_y1 - raw_y0 >= min_text_height_px
            and not _is_excluded(raw_normalized_rect, exclusions)
        ):
            for track in existing_tracks:
                if (
                    track.manual_overlay
                    or track.overlay_id in reused_track_ids
                    or not track.source_mask_contours
                    or track.end_time is not None
                    and track.end_time <= timestamp
                    or track.start_time is not None
                    and track.start_time > timestamp
                    or track.ocr_contrast_passed is False
                    or not _same_ocr_track_text(track.source_text, source)
                ):
                    continue
                anchor_rect = (track_anchor_rects or {}).get(
                    track.overlay_id,
                    track.ocr_match_rect or track.source_rect,
                )
                anchor_text = (track_anchor_texts or {}).get(
                    track.overlay_id, track.source_text
                )
                if not _track_geometry_matches(
                    anchor_rect,
                    anchor_text,
                    track.source_text,
                    raw_normalized_rect,
                    source,
                    match_tolerance_pixels,
                    width,
                    height,
                ):
                    continue
                score = _iou(track, raw_normalized_rect)
                if reusable_track is None or score > reusable_score:
                    reusable_track = track
                    reusable_score = score
        if reusable_track is not None:
            reused_track_ids.add(reusable_track.overlay_id)
            detection = deepcopy(reusable_track)
            setattr(detection, "_track_match_checked", True)
            detection.source_text = source
            detection.start_time = timestamp
            detection.end_time = end_time
            detection.ocr_confidence_percent = confidence * 100.0
            detection.ocr_heartbeat = min(
                255,
                max(1, reusable_track.ocr_heartbeat) + 1,
            )
            detection.ocr_match_rect = raw_normalized_rect
            setattr(
                detection,
                "_pre_matched_track_id",
                reusable_track.overlay_id,
            )
            setattr(
                detection,
                "_ocr_candidate_index",
                candidate_index,
            )
            boxes.append(detection)
            if ocr_diagnostics is not None:
                track_x, track_y, track_width, track_height = (
                    reusable_track.source_rect
                )
                pixel_rect = [
                    int(round(track_x * width)),
                    int(round(track_y * height)),
                    int(round((track_x + track_width) * width)),
                    int(round((track_y + track_height) * height)),
                ]
                ocr_diagnostics.append(
                    {
                        "candidate_index": candidate_index,
                        "text": source,
                        "confidence_percent": confidence * 100.0,
                        "pixel_rect": pixel_rect,
                        "pixel_width": pixel_rect[2] - pixel_rect[0],
                        "pixel_height": pixel_rect[3] - pixel_rect[1],
                        "text_color": (
                            list(reusable_track.text_color)
                            if reusable_track.text_color is not None
                            else [255, 255, 255]
                        ),
                        "background_color": list(
                            reusable_track.source_fill_color
                        ),
                        "raw_pixel_rect": list(raw_pixel_rect),
                        "expanded_pixel_rect": list(expanded_rect),
                        "mask_pixel_count": 1,
                        "mask_available": True,
                        "mask_contours": deepcopy(
                            detection.source_mask_contours
                        ),
                        "mask_reused": True,
                        "accepted": True,
                        "thresholds_passed": True,
                        "contrast": reusable_track.ocr_contrast,
                        "contrast_passed": reusable_track.ocr_contrast_passed,
                        "confidence_passed": True,
                        "height_passed": True,
                        "text_height_px": reusable_track.ocr_text_height_px,
                        "track_heartbeat": detection.ocr_heartbeat,
                    }
                )
            continue
        ex0, ey0, ex1, ey1 = expanded_rect
        neighbor_rects = tuple(
            candidate_rect
            for index, candidate_rect in enumerate(expanded_rects)
            if candidate_rect is not None and index != candidate_index
        )
        foreground_peak_diagnostics = (
            {} if ocr_diagnostics is not None else None
        )
        (
            foreground_mask,
            _distances,
            contrast,
            sample_count,
            sample_background_color,
            sample_text_color,
            foreground_rect,
            contrast_sample_count,
            text_color_sample_count,
        ) = _foreground_from_local_samples(
            frame,
            expanded_rect,
            neighbor_rects,
            foreground_difference,
            foreground_cluster_radius,
            mask_growth_adjacent_difference,
            mask_growth_text_difference,
            layout_rect=raw_pixel_rect,
            expected_text=source,
            peak_diagnostics=foreground_peak_diagnostics,
            verification_item=item if verify_foreground else None,
            verification_hardware_acceleration=(
                verification_hardware_acceleration
            ),
            verification_model_path=verification_model_path,
            verification_min_confidence=min_confidence_percent,
            verification_min_contrast=min_contrast,
            include_difference_contours=include_difference_contours,
        )
        color_difference_contours = []
        if foreground_peak_diagnostics is not None:
            color_difference_contours = foreground_peak_diagnostics.pop(
                "difference_threshold_contours",
                [],
            )
        mask_contours = []
        has_foreground = bool(np.any(foreground_mask))
        short_mask_rejected = False
        mask_length_span = 0
        expanded_length_span = 0
        if has_foreground:
            minimum_component_area = max(
                2,
                round((raw_pixel_rect[3] - raw_pixel_rect[1]) * 0.02),
            )
            foreground_mask, mask_contours = _mask_contours_for_frame(
                foreground_mask,
                foreground_rect,
                width,
                height,
                minimum_component_area,
            )
            has_foreground = bool(
                np.any(foreground_mask) and mask_contours
            )
        if has_foreground:
            mask_length_span, expanded_length_span = _mask_length_span(
                foreground_mask,
                expanded_rect,
            )
            short_mask_rejected = (
                expanded_length_span > 0
                and mask_length_span * 2 < expanded_length_span
            )
            if short_mask_rejected:
                contrast = 2.0
            else:
                contrast, contrast_sample_count = (
                    _contrast_from_mask_background(
                        foreground_mask,
                        _distances,
                    )
                )
            ys, xs = np.nonzero(foreground_mask)
            fx0, fy0, _, _ = foreground_rect
            mx0, my0 = fx0 + int(xs.min()), fy0 + int(ys.min())
            mx1, my1 = fx0 + int(xs.max()) + 1, fy0 + int(ys.max()) + 1
            text_color = sample_text_color or (255, 255, 255)
        else:
            # Keep the padded candidate geometry for diagnostics only.
            foreground_mask = np.zeros_like(foreground_mask)
            mx0, my0, mx1, my1 = expanded_rect
            contrast = (
                1.0
                if sample_count < MIN_OCR_BACKGROUND_SAMPLES
                else _OCR_MASK_REJECTED_CONTRAST_SCORE
            )
            contrast_sample_count = 0
            mask_contours = []
            text_color = sample_text_color or (255, 255, 255)
        font_size = max(10, min(256, my1 - my0))
        measured_normalized_rect = (
            mx0 / width,
            my0 / height,
            (mx1 - mx0) / width,
            (my1 - my0) / height,
        )
        expanded_normalized_rect = (
            ex0 / width,
            ey0 / height,
            (ex1 - ex0) / width,
            (ey1 - ey0) / height,
        )
        if _is_excluded(measured_normalized_rect, exclusions):
            continue
        candidate_diagnostic = None
        if ocr_diagnostics is not None:
            candidate_diagnostic = {
                "candidate_index": candidate_index,
                "text": source,
                "confidence_percent": confidence * 100.0,
                "track_heartbeat": 1,
                "pixel_rect": [mx0, my0, mx1, my1],
                "pixel_width": mx1 - mx0,
                "pixel_height": my1 - my0,
                "text_color": list(text_color),
                "background_color": (
                    list(sample_background_color)
                    if sample_background_color is not None
                    else None
                ),
                "raw_pixel_rect": list(raw_pixel_rect),
                "expanded_pixel_rect": list(expanded_rect),
                "background_sample_count": sample_count,
                "contrast_sample_count": contrast_sample_count,
                "text_color_sample_count": text_color_sample_count,
                "sampling_sufficient": (
                    sample_count >= MIN_OCR_BACKGROUND_SAMPLES
                ),
                "foreground_difference": foreground_difference,
                "foreground_cluster_radius": foreground_cluster_radius,
                "foreground_peak_diagnostics": (
                    foreground_peak_diagnostics
                ),
                "color_difference_contours": color_difference_contours,
                "mask_pixel_count": int(np.count_nonzero(foreground_mask)),
                "mask_available": bool(mask_contours),
                "mask_contours": deepcopy(mask_contours),
                "mask_length_span_px": mask_length_span,
                "expanded_length_span_px": expanded_length_span,
                "mask_too_short": short_mask_rejected,
                "word_box_refined": False,
                "edge_pixels_expanded": (
                    [mx0, my0, mx1, my1] != list(raw_pixel_rect)
                ),
                "line_bounds_clipped": False,
                "excluded_region": False,
            }
        quality_diagnostic = {}
        passed_thresholds = _passes_ocr_thresholds(
            gray,
            measured_normalized_rect,
            source,
            confidence,
            min_contrast,
            min_confidence_percent,
            min_text_height_px,
            quality_diagnostic,
            text_color,
            frame,
            neighbor_rects,
            contrast,
        )
        if candidate_diagnostic is not None:
            candidate_diagnostic.update(quality_diagnostic)
            if not has_foreground or short_mask_rejected:
                candidate_diagnostic["contrast"] = None
                candidate_diagnostic["contrast_passed"] = False
            candidate_diagnostic["thresholds_passed"] = (
                passed_thresholds and has_foreground and not short_mask_rejected
            )
            if (
                foreground_peak_diagnostics is not None
                and foreground_peak_diagnostics.get("status")
                == "no_geometric_mask_candidate"
            ):
                candidate_diagnostic["rejection_reason"] = (
                    "没有通过字符几何检查的 Mask，详情见颜色候选诊断"
                )
            elif short_mask_rejected:
                candidate_diagnostic["rejection_reason"] = (
                    "扩散后的字符 Mask 长度不足扩大框的一半"
                )
            elif passed_thresholds and not has_foreground:
                candidate_diagnostic["rejection_reason"] = (
                    "字符 Mask 不可用，无法生成最终轨迹框"
                )
        if candidate_diagnostic is not None:
            candidate_diagnostic["accepted"] = (
                passed_thresholds
                and has_foreground
                and not short_mask_rejected
            )
            ocr_diagnostics.append(candidate_diagnostic)
        if (
            not passed_thresholds
            or not has_foreground
            or short_mask_rejected
        ):
            continue
        if image is None:
            image = _bgr_to_qimage(frame)
        source_fill = (
            sample_background_color
            or _dominant_corner_color(image, mx0, my0, mx1, my1)
        )
        if candidate_diagnostic is not None:
            candidate_diagnostic["background_color"] = list(source_fill)
        box = OverlayBox(
            x=measured_normalized_rect[0],
            y=measured_normalized_rect[1],
            width=measured_normalized_rect[2],
            height=measured_normalized_rect[3],
            source_text=source,
            fill=source_fill,
            font_size=font_size,
            text_color=text_color,
            start_time=timestamp,
            end_time=end_time,
            source_fill=source_fill,
            ocr_match_rect=raw_normalized_rect,
            ocr_contrast=quality_diagnostic["contrast"],
            ocr_confidence_percent=quality_diagnostic[
                "confidence_percent"
            ],
            ocr_text_height_px=quality_diagnostic["text_height_px"],
            ocr_heartbeat=1,
            ocr_contrast_passed=quality_diagnostic[
                "contrast_passed"
            ],
            ocr_confidence_passed=quality_diagnostic[
                "confidence_passed"
            ],
            ocr_height_passed=quality_diagnostic["height_passed"],
            source_mask_contours=mask_contours,
        )
        setattr(box, "_ocr_candidate_index", candidate_index)
        setattr(box, "_ocr_mask_bounds", True)
        if existing_tracks is not None:
            setattr(box, "_track_match_checked", True)
        boxes.append(box)
    return boxes


def build_removal_ass(
    segments: list[TranslationSegment],
    width: int,
    height: int,
) -> str:
    document = SubtitleDocument(play_res_x=width, play_res_y=height)
    for segment in segments:
        for box in segment.overlays:
            if not box.source_text.strip():
                continue
            start = box.start_time if box.start_time is not None else segment.start
            end = (
                box.end_time
                if box.end_time is not None
                else segment.end
                if segment.end is not None
                else start + 1.0
            )
            if end <= start:
                end = start + 0.01
            document.cues.append(
                SubtitleCue(
                    start=start,
                    end=end,
                    text=box.source_text,
                    x=box.source_x + box.source_width / 2,
                    y=box.source_y + box.source_height / 2,
                    font_size=box.font_size,
                    color=(
                        "#%02x%02x%02x" % box.text_color
                        if box.text_color
                        else "#ffffff"
                    ),
                )
            )
    return document.to_ass(width, height)


class TextRemovalScanTask(QThread):
    progress = Signal(int)
    status = Signal(str)
    preview_frame = Signal(
        object,
        object,
        object,
        float,
        object,
        object,
    )
    succeeded = Signal(object, int, int, object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        video_path: str,
        segments: list[TranslationSegment],
        checkpoint_path: str,
        hardware_acceleration: bool = False,
        recognition_model_path: str = "",
        sample_interval: float = 0.35,
        parent=None,
        repair_expansion_pixels: int = DEFAULT_REPAIR_EXPANSION_PIXELS,
        ocr_fallback_interval: float = 1.4,
        before_candidate_count: int = DEFAULT_BEFORE_REFERENCE_CANDIDATES,
        after_candidate_count: int = DEFAULT_AFTER_REFERENCE_CANDIDATES,
        reference_agreement_percent: float = DEFAULT_REFERENCE_AGREEMENT_PERCENT,
        reference_pixel_delta: int = DEFAULT_REFERENCE_PIXEL_DELTA,
        ocr_min_contrast: float = DEFAULT_OCR_MIN_CONTRAST,
        ocr_min_confidence_percent: float = DEFAULT_OCR_MIN_CONFIDENCE_PERCENT,
        ocr_min_text_height_px: int = DEFAULT_OCR_MIN_TEXT_HEIGHT_PX,
        ocr_box_expansion_percent: float = DEFAULT_OCR_BOX_EXPANSION_PERCENT,
        exclude_arabic_digits: bool = True,
        exclude_single_character: bool = True,
        excluded_strings: list[str] | None = None,
        similarity_settings: ImageSimilaritySettings | None = None,
        repair_preview_enabled: bool = DEFAULT_REPAIR_PREVIEW_ENABLED,
        mask_preview_enabled: bool = False,
        repair_preview_interval_seconds: float = (
            DEFAULT_REPAIR_PREVIEW_INTERVAL_SECONDS
        ),
        recognition_results_visible: bool = True,
        image_changes_visible: bool = True,
        key_difference_blocks_visible: bool = True,
        ocr_foreground_difference: float = (
            DEFAULT_OCR_FOREGROUND_DIFFERENCE
        ),
        ocr_foreground_cluster_radius: float = (
            DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS
        ),
        ocr_mask_growth_adjacent_difference: float = (
            DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE
        ),
        ocr_mask_growth_text_difference: float = (
            DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE
        ),
        start_time: float | None = None,
    ) -> None:
        super().__init__(parent)
        self.video_path = video_path
        self.frame_width = 0
        self.frame_height = 0
        self.frame_interval = 1.0 / 30.0
        self.segments = deepcopy(segments)
        self.checkpoint_path = Path(checkpoint_path)
        self.hardware_acceleration = hardware_acceleration
        self.recognition_model_path = recognition_model_path
        self.sample_interval = max(0.0, sample_interval)
        self.ocr_fallback_interval = max(0.0, ocr_fallback_interval)
        if start_time is None:
            self.requested_start_time = None
        else:
            try:
                requested_start_time = float(start_time)
            except (TypeError, ValueError):
                requested_start_time = 0.0
            self.requested_start_time = (
                max(0.0, requested_start_time)
                if math.isfinite(requested_start_time)
                else 0.0
            )
        self.repair_expansion_pixels = normalize_repair_expansion_pixels(
            repair_expansion_pixels
        )
        self.before_candidate_count = normalize_reference_candidate_count(
            before_candidate_count,
            DEFAULT_BEFORE_REFERENCE_CANDIDATES,
        )
        self.after_candidate_count = normalize_reference_candidate_count(
            after_candidate_count,
            DEFAULT_AFTER_REFERENCE_CANDIDATES,
        )
        self.similarity_settings = similarity_settings or (
            settings_from_legacy_thresholds(
                reference_agreement_percent,
                reference_pixel_delta,
            )
        )
        self._repair_preview_options_lock = threading.Lock()
        self._repair_preview_enabled = normalize_repair_preview_enabled(
            repair_preview_enabled
        )
        self._mask_preview_enabled = normalize_repair_preview_enabled(
            mask_preview_enabled
        )
        self._preview_refresh_requested = False
        self._repair_preview_interval_seconds = (
            normalize_repair_preview_interval_seconds(
                repair_preview_interval_seconds
            )
        )
        self._recognition_results_visible = bool(
            recognition_results_visible
        )
        self._image_changes_visible = bool(image_changes_visible)
        self._key_difference_blocks_visible = bool(
            key_difference_blocks_visible
        )
        self.ocr_min_contrast = normalize_ocr_min_contrast(ocr_min_contrast)
        self.ocr_min_confidence_percent = normalize_ocr_min_confidence_percent(
            ocr_min_confidence_percent
        )
        self.ocr_min_text_height_px = normalize_ocr_min_text_height_px(
            ocr_min_text_height_px
        )
        self.ocr_box_expansion_percent = (
            normalize_ocr_box_expansion_percent(
                ocr_box_expansion_percent
            )
        )
        self.ocr_foreground_difference = (
            normalize_ocr_foreground_difference(
                ocr_foreground_difference
            )
        )
        self.ocr_foreground_cluster_radius = (
            normalize_ocr_foreground_cluster_radius(
                ocr_foreground_cluster_radius
            )
        )
        self.ocr_mask_growth_adjacent_difference = (
            normalize_ocr_mask_growth_difference(
                ocr_mask_growth_adjacent_difference,
                DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
            )
        )
        self.ocr_mask_growth_text_difference = (
            normalize_ocr_mask_growth_difference(
                ocr_mask_growth_text_difference,
                DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
            )
        )
        self.exclude_arabic_digits = bool(exclude_arabic_digits)
        self.exclude_single_character = bool(exclude_single_character)
        self.excluded_strings = normalize_ocr_excluded_strings(excluded_strings)
        self._resume_time = 0.0
        self._checkpoint_parameters_changed = False
        self._resume_segment_start: float | None = None
        self._resume_last_ocr_time: float | None = None
        self._resume_last_ocr_frame: int | None = None
        self.reference_cache: dict[str, list] = {}
        self._ocr_text_votes: dict[str, dict] = {}
        self._ocr_track_anchor_rects: dict[
            str, tuple[float, float, float, float]
        ] = {}
        self._ocr_track_anchor_texts: dict[str, str] = {}

    def set_preview_options(
        self,
        repair_enabled: bool,
        mask_enabled: bool,
        interval_seconds: float,
    ) -> None:
        with self._repair_preview_options_lock:
            next_repair_enabled = normalize_repair_preview_enabled(
                repair_enabled
            )
            next_mask_enabled = normalize_repair_preview_enabled(
                mask_enabled
            )
            self._preview_refresh_requested = (
                self._preview_refresh_requested
                or self._repair_preview_enabled != next_repair_enabled
                or self._mask_preview_enabled != next_mask_enabled
            )
            self._repair_preview_enabled = (
                next_repair_enabled
            )
            self._mask_preview_enabled = next_mask_enabled
            self._repair_preview_interval_seconds = (
                normalize_repair_preview_interval_seconds(interval_seconds)
            )

    def _get_preview_options(
        self,
    ) -> tuple[bool, bool, float, bool]:
        with self._repair_preview_options_lock:
            refresh_requested = self._preview_refresh_requested
            self._preview_refresh_requested = False
            return (
                self._repair_preview_enabled,
                self._mask_preview_enabled,
                self._repair_preview_interval_seconds,
                refresh_requested,
            )

    def set_scan_display_options(
        self,
        recognition_results_visible: bool,
        image_changes_visible: bool,
        key_difference_blocks_visible: bool,
    ) -> None:
        with self._repair_preview_options_lock:
            self._recognition_results_visible = bool(
                recognition_results_visible
            )
            self._image_changes_visible = bool(image_changes_visible)
            self._key_difference_blocks_visible = bool(
                key_difference_blocks_visible
            )

    def _get_scan_display_options(self) -> tuple[bool, bool, bool]:
        with self._repair_preview_options_lock:
            return (
                self._recognition_results_visible,
                self._image_changes_visible,
                self._key_difference_blocks_visible,
            )

    def _load_checkpoint(
        self,
        capture: cv2.VideoCapture,
    ) -> str | None:
        if self.requested_start_time is not None:
            self._reset_detected_overlays()
            self._resume_time = self.requested_start_time
            return None
        if not self.checkpoint_path.is_file():
            self._reset_detected_overlays()
            return None
        try:
            saved = json.loads(
                self.checkpoint_path.read_text(encoding="utf-8")
            )
            stat = Path(self.video_path).stat()
            if (
                saved.get("video") != str(Path(self.video_path).resolve())
                or saved.get("size") != stat.st_size
                or saved.get("mtime") != stat.st_mtime
            ):
                self._reset_detected_overlays()
                return "视频文件已更换或修改，断点与当前视频不匹配"
            if saved.get("tracking_version") != 19:
                self._reset_detected_overlays()
                return "扫描算法版本已变化，旧断点不能安全续跑"
            self._checkpoint_parameters_changed = (
                saved.get("repair_expansion_pixels")
                != self.repair_expansion_pixels
                or saved.get("image_similarity_settings")
                != self._checkpoint_similarity_settings()
                or saved.get("ocr_min_contrast") != self.ocr_min_contrast
                or saved.get("ocr_min_confidence_percent")
                != self.ocr_min_confidence_percent
                or saved.get("ocr_min_text_height_px")
                != self.ocr_min_text_height_px
                or saved.get("ocr_box_expansion_percent")
                != self.ocr_box_expansion_percent
                or saved.get("ocr_foreground_difference")
                != self.ocr_foreground_difference
                or saved.get("ocr_foreground_cluster_radius")
                != self.ocr_foreground_cluster_radius
                or saved.get("ocr_mask_growth_adjacent_difference")
                != self.ocr_mask_growth_adjacent_difference
                or saved.get("ocr_mask_growth_text_difference")
                != self.ocr_mask_growth_text_difference
                or saved.get("exclude_arabic_digits")
                != self.exclude_arabic_digits
                or saved.get("exclude_single_character")
                != self.exclude_single_character
                or saved.get("excluded_strings") != self.excluded_strings
            )
            self._resume_time = max(0.0, float(saved.get("next_time", 0.0)))
            saved_segments = [
                TranslationSegment.from_dict(item)
                for item in saved.get("segments", [])
            ]
            if len(saved_segments) != len(self.segments):
                self._reset_detected_overlays()
                return "分段数量已变化，断点与当前分段不匹配"
            timeline_matches = all(
                current.start == previous.start
                and current.end == previous.end
                for current, previous in zip(self.segments, saved_segments)
            )
            if not timeline_matches:
                self._reset_detected_overlays()
                return "分段起止时间已变化，断点与当前时间轴不匹配"
            self._checkpoint_parameters_changed = (
                self._checkpoint_parameters_changed
                or any(
                    current.repair_mode != previous.repair_mode
                    or current.removal_mask_mode
                    != previous.removal_mask_mode
                    or current.text_processing_mode
                    != previous.text_processing_mode
                    or current.exclusions != previous.exclusions
                    for current, previous in zip(
                        self.segments,
                        saved_segments,
                    )
                )
            )
            saved_segment_start = saved.get("scan_segment_start")
            saved_last_ocr_time = saved.get("last_ocr_time")
            saved_last_ocr_frame = saved.get("last_ocr_frame")
            if (
                isinstance(saved_segment_start, (int, float))
                and isinstance(saved_last_ocr_time, (int, float))
                and isinstance(saved_last_ocr_frame, int)
                and saved_last_ocr_frame >= 0
            ):
                self._resume_segment_start = float(saved_segment_start)
                self._resume_last_ocr_time = float(saved_last_ocr_time)
                self._resume_last_ocr_frame = saved_last_ocr_frame
            for current, previous in zip(self.segments, saved_segments):
                current.overlays = previous.overlays
            active_ids = {
                box.overlay_id
                for segment in self.segments
                for box in segment.overlays
                if not box.manual_overlay and box.end_time is None
            }
            self._ocr_text_votes = (
                {}
                if self._checkpoint_parameters_changed
                else {
                    overlay_id: state
                    for overlay_id, state in saved.get(
                        "ocr_text_votes",
                        {},
                    ).items()
                    if overlay_id in active_ids
                    and isinstance(state, dict)
                    and isinstance(state.get("total"), int)
                    and state["total"] > 0
                    and isinstance(state.get("gaps"), dict)
                }
            )
            saved_anchor_texts = saved.get("ocr_track_anchor_texts", {})
            self._ocr_track_anchor_rects = {}
            self._ocr_track_anchor_texts = {}
            for segment in self.segments:
                for box in segment.overlays:
                    if box.manual_overlay or box.overlay_id not in active_ids:
                        continue
                    self._ocr_track_anchor_rects[box.overlay_id] = (
                        box.ocr_match_rect or box.source_rect
                    )
                    anchor_text = saved_anchor_texts.get(box.overlay_id)
                    self._ocr_track_anchor_texts[box.overlay_id] = (
                        anchor_text if isinstance(anchor_text, str)
                        else box.source_text
                    )
            return None
        except Exception as exc:
            self._reset_detected_overlays()
            return f"断点文件无法读取：{exc}"

    def _reset_detected_overlays(self) -> None:
        self._resume_time = 0.0
        self._checkpoint_parameters_changed = False
        self._resume_segment_start = None
        self._resume_last_ocr_time = None
        self._resume_last_ocr_frame = None
        self._ocr_text_votes.clear()
        self._ocr_track_anchor_rects.clear()
        self._ocr_track_anchor_texts.clear()
        for segment in self.segments:
            segment.overlays = [
                box for box in segment.overlays if box.manual_overlay
            ]

    def _checkpoint_similarity_settings(self) -> dict[str, float]:
        return {
            "color_delta_percent": (
                self.similarity_settings.color_delta_percent
            ),
            "noise_component_frame_percent": (
                self.similarity_settings.noise_component_frame_percent
            ),
            "max_single_component_percent": (
                self.similarity_settings.max_single_component_percent
            ),
            "max_total_difference_percent": (
                self.similarity_settings.max_total_difference_percent
            ),
        }

    def _save_checkpoint(
        self,
        next_time: float,
        segment_start: float | None = None,
        last_ocr_time: float | None = None,
        last_ocr_frame: int | None = None,
    ) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        stat = Path(self.video_path).stat()
        payload = {
            "video": str(Path(self.video_path).resolve()),
            "size": stat.st_size,
            "mtime": stat.st_mtime,
            "tracking_version": 19,
            "repair_expansion_pixels": self.repair_expansion_pixels,
            "image_similarity_settings": (
                self._checkpoint_similarity_settings()
            ),
            "ocr_min_contrast": self.ocr_min_contrast,
            "ocr_min_confidence_percent": self.ocr_min_confidence_percent,
            "ocr_min_text_height_px": self.ocr_min_text_height_px,
            "ocr_box_expansion_percent": self.ocr_box_expansion_percent,
            "ocr_foreground_difference": self.ocr_foreground_difference,
            "ocr_foreground_cluster_radius": (
                self.ocr_foreground_cluster_radius
            ),
            "ocr_mask_growth_adjacent_difference": (
                self.ocr_mask_growth_adjacent_difference
            ),
            "ocr_mask_growth_text_difference": (
                self.ocr_mask_growth_text_difference
            ),
            "exclude_arabic_digits": self.exclude_arabic_digits,
            "exclude_single_character": self.exclude_single_character,
            "excluded_strings": self.excluded_strings,
            "next_time": next_time,
            "scan_segment_start": segment_start,
            "last_ocr_time": last_ocr_time,
            "last_ocr_frame": last_ocr_frame,
            "segments": [segment.to_dict() for segment in self.segments],
            "ocr_text_votes": self._ocr_text_votes,
            "ocr_track_anchor_texts": self._ocr_track_anchor_texts,
        }
        temporary = self.checkpoint_path.with_suffix(
            self.checkpoint_path.suffix + ".tmp"
        )
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(self.checkpoint_path)

    def _merge_detections(
        self,
        segment: TranslationSegment,
        detections: list[OverlayBox],
        timestamp: float,
    ) -> dict[int, int]:
        matched_ids: set[str] = set()
        heartbeat_by_candidate_index: dict[int, int] = {}
        for detection in detections:
            candidate_index = getattr(
                detection,
                "_ocr_candidate_index",
                None,
            )
            candidate = None
            best_score = 0.0
            pre_matched_id = getattr(
                detection,
                "_pre_matched_track_id",
                None,
            )
            if pre_matched_id:
                candidate = next(
                    (
                        current
                        for current in segment.overlays
                        if current.overlay_id == pre_matched_id
                        and not current.manual_overlay
                        and current.overlay_id not in matched_ids
                        and (
                            current.end_time is None
                            or current.end_time > timestamp
                        )
                    ),
                    None,
                )
            tracks_to_check = (
                ()
                if candidate is not None
                or getattr(detection, "_track_match_checked", False)
                else segment.overlays
            )
            for current in tracks_to_check:
                if current.manual_overlay:
                    continue
                if current.overlay_id in matched_ids:
                    continue
                if not _same_ocr_track_text(
                    current.source_text,
                    detection.source_text,
                ):
                    continue
                if current.end_time is not None and current.end_time <= timestamp:
                    continue
                detected_rect = (
                    detection.ocr_match_rect
                    if current.ocr_match_rect is not None
                    and detection.ocr_match_rect is not None
                    else detection.source_rect
                )
                anchor_rect = self._ocr_track_anchor_rects.setdefault(
                    current.overlay_id,
                    current.ocr_match_rect or current.source_rect,
                )
                anchor_text = self._ocr_track_anchor_texts.setdefault(
                    current.overlay_id,
                    current.source_text,
                )
                if not _track_geometry_matches(
                    anchor_rect,
                    anchor_text,
                    current.source_text,
                    detected_rect,
                    detection.source_text,
                    self.repair_expansion_pixels,
                    self.frame_width,
                    self.frame_height,
                ):
                    continue
                score = _iou(current, detected_rect)
                if candidate is None or score > best_score:
                    candidate, best_score = current, score
            if candidate is not None:
                candidate.end_time = None
                candidate.ocr_heartbeat = min(
                    255,
                    max(1, candidate.ocr_heartbeat) + 1,
                )
                votes = self._ocr_text_votes.get(candidate.overlay_id)
                if votes is None:
                    votes = {"total": 0, "gaps": {}}
                    _record_text_vote(votes, candidate.source_text)
                    self._ocr_text_votes[candidate.overlay_id] = votes
                candidate.source_text = _vote_text(
                    votes, candidate.source_text, detection.source_text
                )
                if pre_matched_id == candidate.overlay_id:
                    candidate.source_mask_contours = deepcopy(
                        detection.source_mask_contours
                    )
                if (
                    candidate.source_mask_contours is None
                    and detection.source_mask_contours is not None
                ):
                    (
                        candidate.x,
                        candidate.y,
                        candidate.width,
                        candidate.height,
                    ) = detection.source_rect
                    (
                        candidate.source_x,
                        candidate.source_y,
                        candidate.source_width,
                        candidate.source_height,
                    ) = detection.source_rect
                    candidate.source_mask_contours = (
                        deepcopy(detection.source_mask_contours)
                    )
                if (
                    candidate.ocr_match_rect is None
                    and detection.ocr_match_rect is not None
                ):
                    candidate.ocr_match_rect = detection.ocr_match_rect
                    self._ocr_track_anchor_rects[candidate.overlay_id] = (
                        detection.ocr_match_rect
                    )
                if candidate.source_fill_color != detection.source_fill_color:
                    candidate.source_fill = detection.source_fill_color
                self._record_text_color_sample(
                    candidate,
                    detection.text_color,
                    timestamp,
                )
                candidate.font_size = detection.font_size
                candidate.ocr_contrast = detection.ocr_contrast
                candidate.ocr_confidence_percent = (
                    detection.ocr_confidence_percent
                )
                candidate.ocr_text_height_px = detection.ocr_text_height_px
                candidate.ocr_contrast_passed = (
                    detection.ocr_contrast_passed
                )
                candidate.ocr_confidence_passed = (
                    detection.ocr_confidence_passed
                )
                candidate.ocr_height_passed = detection.ocr_height_passed
                matched_ids.add(candidate.overlay_id)
                heartbeat = candidate.ocr_heartbeat
            else:
                detection.start_time = timestamp
                detection.end_time = None
                detection.ocr_heartbeat = 1
                self._record_text_color_sample(
                    detection,
                    detection.text_color,
                    timestamp,
                )
                segment.overlays.append(detection)
                matched_ids.add(detection.overlay_id)
                votes = {"total": 0, "gaps": {}}
                _record_text_vote(votes, detection.source_text)
                self._ocr_text_votes[detection.overlay_id] = votes
                self._ocr_track_anchor_rects[detection.overlay_id] = (
                    detection.ocr_match_rect or detection.source_rect
                )
                self._ocr_track_anchor_texts[detection.overlay_id] = (
                    detection.source_text
                )
                heartbeat = detection.ocr_heartbeat
            if isinstance(candidate_index, int):
                heartbeat_by_candidate_index[candidate_index] = heartbeat

        for current in segment.overlays:
            if (
                not current.manual_overlay
                and current.overlay_id not in matched_ids
                and current.start_time is not None
                and current.start_time < timestamp
                and current.end_time is None
            ):
                current.end_time = timestamp
                self._ocr_text_votes.pop(current.overlay_id, None)
                self._ocr_track_anchor_rects.pop(current.overlay_id, None)
                self._ocr_track_anchor_texts.pop(current.overlay_id, None)
        visible_ids = {
            box.overlay_id
            for box in self._active_boxes(
                segment,
                timestamp,
                preferred_ids=matched_ids,
            )
        }
        for current in segment.overlays:
            if (
                not current.manual_overlay
                and current.overlay_id not in visible_ids
                and current.start_time is not None
                and current.start_time <= timestamp
                and (current.end_time is None or timestamp < current.end_time)
            ):
                current.end_time = timestamp
                self._ocr_text_votes.pop(current.overlay_id, None)
                self._ocr_track_anchor_rects.pop(current.overlay_id, None)
                self._ocr_track_anchor_texts.pop(current.overlay_id, None)
        return heartbeat_by_candidate_index

    @staticmethod
    def _text_color_bucket(color: tuple[int, int, int]) -> str:
        return ",".join(
            str(max(0, min(255, int(channel))) // 8)
            for channel in color[:3]
        )

    def _record_text_color_sample(
        self,
        box: OverlayBox,
        color: tuple[int, int, int] | None,
        timestamp: float,
    ) -> None:
        if color is None:
            return
        rgb = tuple(max(0, min(255, int(channel))) for channel in color[:3])
        if len(rgb) != 3:
            return

        votes = dict(box.text_color_duration_votes)
        bucket_colors = dict(box.text_color_bucket_colors)
        if (
            not votes
            and box.text_color is not None
            and box.start_time is not None
            and box.start_time < timestamp
        ):
            old_bucket = self._text_color_bucket(box.text_color)
            votes[old_bucket] = max(
                self.sample_interval,
                self.frame_interval,
                0.001,
            )
            bucket_colors[old_bucket] = box.text_color

        bucket = self._text_color_bucket(rgb)
        last_sample_time = box.text_color_last_sample_time
        if last_sample_time is None:
            duration = max(
                self.sample_interval,
                self.frame_interval,
                0.001,
            )
        else:
            elapsed = max(0.0, timestamp - last_sample_time)
            if elapsed <= 1e-6:
                return
            maximum_gap = max(
                self.sample_interval * 2,
                self.frame_interval * 2,
                0.001,
            )
            duration = min(elapsed, maximum_gap)

        votes[bucket] = votes.get(bucket, 0.0) + duration
        bucket_colors[bucket] = rgb
        winning_bucket = max(votes, key=votes.get)
        box.text_color_duration_votes = votes
        box.text_color_bucket_colors = bucket_colors
        box.text_color_last_sample_time = timestamp
        box.text_color = bucket_colors.get(winning_bucket, rgb)

    def _sample_active_text_colors(
        self,
        segment: TranslationSegment,
        frame: np.ndarray,
        timestamp: float,
    ) -> None:
        height, width = frame.shape[:2]
        active_boxes = self._active_boxes(segment, timestamp)
        for box in active_boxes:
            if box.manual_overlay:
                continue
            if (
                box.text_color_last_sample_time is not None
                and abs(box.text_color_last_sample_time - timestamp) <= 1e-6
            ):
                continue
            x0, y0, x1, y1 = _source_pixel_rect(box, width, height)
            exclude_rects = tuple(
                _source_pixel_rect(other, width, height)
                for other in active_boxes
                if other is not box
            )
            color, _font_size = estimate_text_style(
                frame,
                x0,
                y0,
                x1,
                y1,
                exclude_rects=exclude_rects,
            )
            if color is None:
                continue
            self._record_text_color_sample(box, color, timestamp)

    def _finish_segment_tracks(
        self, segment: TranslationSegment, segment_end: float
    ) -> None:
        for box in segment.overlays:
            if (
                not box.manual_overlay
                and box.start_time is not None
                and box.end_time is None
            ):
                box.end_time = segment_end
                self._ocr_text_votes.pop(box.overlay_id, None)
                self._ocr_track_anchor_rects.pop(box.overlay_id, None)
                self._ocr_track_anchor_texts.pop(box.overlay_id, None)

    @staticmethod
    def _active_boxes(
        segment: TranslationSegment,
        timestamp: float,
        preferred_ids: set[str] | None = None,
    ) -> list[OverlayBox]:
        active = [
            box
            for box in segment.overlays
            if (box.start_time is None or box.start_time <= timestamp)
            and (box.end_time is None or timestamp < box.end_time)
        ]
        unique: list[OverlayBox] = []
        for box in active:
            if box.manual_overlay:
                unique.append(box)
                continue
            duplicate_index = next(
                (
                    index
                    for index, existing in enumerate(unique)
                    if not existing.manual_overlay
                    and _same_ocr_track_text(
                        existing.source_text,
                        box.source_text,
                    )
                    and _rects_are_duplicate_detections(
                        existing.source_rect,
                        box.source_rect,
                        allow_edge_aligned_width_drift=(
                            _edge_separator_counts(existing.source_text)
                            == _edge_separator_counts(box.source_text)
                        ),
                    )
                ),
                None,
            )
            if duplicate_index is None:
                unique.append(box)
                continue
            existing = unique[duplicate_index]

            def priority(candidate: OverlayBox) -> tuple[bool, bool, float, float]:
                _x, _y, width, height = candidate.source_rect
                return (
                    preferred_ids is not None
                    and candidate.overlay_id in preferred_ids,
                    bool(getattr(candidate, "_ocr_bounds_refined", False)),
                    -width * height,
                    float(candidate.ocr_confidence_percent or 0.0),
                )

            if priority(box) > priority(existing):
                unique[duplicate_index] = box
        return unique

    def _stop_if_interrupted(
        self,
        next_sample: float,
        segment_end: float,
        segment_start: float,
        last_ocr_time: float,
        last_ocr_frame: int | None,
    ) -> bool:
        if not self.isInterruptionRequested():
            return False
        self._save_checkpoint(
            min(next_sample, segment_end),
            segment_start,
            last_ocr_time if last_ocr_time >= segment_start else None,
            last_ocr_frame
            if last_ocr_time >= segment_start
            else None,
        )
        self.cancelled.emit()
        return True

    def _restore_checkpoint_ocr_baseline(
        self,
        capture: cv2.VideoCapture,
        change_gate: _OCRFrameChangeGate,
        segment_start: float,
        resume_time: float,
        width: int,
        height: int,
    ) -> tuple[float, int | None]:
        if (
            self._resume_segment_start != segment_start
            or self._resume_last_ocr_time is None
            or self._resume_last_ocr_frame is None
            or self._resume_last_ocr_time > resume_time
        ):
            return -1e9, None
        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            self._resume_last_ocr_frame,
        )
        success, frame = capture.read()
        if not success:
            return -1e9, None
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height))
        small_width = min(360, width)
        small_height = max(1, round(height * small_width / width))
        small_bgr = cv2.resize(frame, (small_width, small_height))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        change_gate.mark_baseline(small_bgr, gray)
        return (
            self._resume_last_ocr_time,
            self._resume_last_ocr_frame,
        )

    def run(self) -> None:
        capture = cv2.VideoCapture(self.video_path)
        if not capture.isOpened():
            self.failed.emit("无法读取视频，请确认文件完整且格式受支持。")
            return
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_width = width
        self.frame_height = height
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        self.frame_interval = 1.0 / fps
        duration = frame_count / fps if frame_count > 0 else 0.0
        checkpoint_exists = (
            self.requested_start_time is None
            and self.checkpoint_path.is_file()
        )
        checkpoint_error = self._load_checkpoint(capture)
        if checkpoint_error:
            self.failed.emit(
                "未能继续上次扫描，扫描未启动。"
                f"{checkpoint_error}。断点文件已保留；"
                "如需重新扫描，请先彻底取消旧断点再开始处理。"
            )
            capture.release()
            return
        if self.requested_start_time is not None:
            self._resume_time = min(self.requested_start_time, duration)
            self.status.emit(
                f"从 {self._resume_time:.2f} 秒开始扫描。"
            )
        elif checkpoint_exists:
            if self._checkpoint_parameters_changed:
                self.status.emit(
                    "扫描参数已更新；保留断点前结果，"
                    f"从 {self._resume_time:.2f} 秒起使用新参数继续。"
                )
            else:
                self.status.emit(
                    f"断点校验通过，从 {self._resume_time:.2f} 秒继续扫描。"
                )
        if self.hardware_acceleration:
            if not directml_provider_available():
                self.status.emit(
                    "设备未提供 DirectML OCR 加速，当前使用 CPU。"
                )

        last_checkpoint_time = self._resume_time
        processed_samples = 0
        total_samples = 0
        reference_cache: dict[str, list] = {}
        before_checked: set[str] = set()
        before_suitable: set[str] = set()
        after_searched: set[str] = set()
        last_repair_status: dict[str, str] = {}
        for segment in self.segments:
            segment_end = (
                duration
                if segment.end is None
                else min(duration, segment.end)
            )
            remaining_duration = max(
                0.0,
                segment_end - max(segment.start, self._resume_time),
            )
            estimated_samples = (
                remaining_duration * fps
                if self.sample_interval == 0
                else remaining_duration / self.sample_interval
            )
            total_samples += max(0, math.ceil(estimated_samples))
        self.progress.emit(0)
        try:
            for segment in self.segments:
                change_gate = _OCRFrameChangeGate(
                    self.similarity_settings
                )
                last_ocr_time = -1e9
                last_ocr_frame = None
                last_repair_preview_timestamp = None
                last_ocr_status_timestamp = -1e9
                last_change_status_reason = None
                segment_start = max(segment.start, self._resume_time)
                segment_end = (
                    duration
                    if segment.end is None
                    else min(duration, segment.end)
                )
                repair_mode, mask_mode = resolve_repair_options(
                    segment.text_processing_mode,
                    segment.repair_mode,
                    segment.removal_mask_mode,
                    LOCAL_REPAIR,
                )
                if segment_end <= segment_start:
                    self._finish_segment_tracks(segment, segment_end)
                    continue
                (
                    last_ocr_time,
                    last_ocr_frame,
                ) = self._restore_checkpoint_ocr_baseline(
                    capture,
                    change_gate,
                    segment.start,
                    self._resume_time,
                    width,
                    height,
                )
                capture.set(cv2.CAP_PROP_POS_MSEC, segment_start * 1000)
                next_sample = segment_start
                last_active_ids: set[str] = set()
                last_active_ocr_ids: set[str] = set()
                last_ocr_candidates: list[dict] = []
                while next_sample < segment_end:
                    if self._stop_if_interrupted(
                        next_sample,
                        segment_end,
                        segment.start,
                        last_ocr_time,
                        last_ocr_frame,
                    ):
                        return
                    success, frame = capture.read()
                    if not success:
                        break
                    timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if timestamp + 0.5 / fps < next_sample:
                        next_frame = max(
                            int(capture.get(cv2.CAP_PROP_POS_FRAMES)),
                            round(next_sample * fps),
                        )
                        capture.set(cv2.CAP_PROP_POS_FRAMES, next_frame)
                        continue
                    next_sample = timestamp + self.sample_interval
                    frame_exclusions = _exclusions_at_time(
                        segment.exclusions,
                        timestamp,
                    )
                    (
                        recognition_results_visible,
                        image_changes_enabled,
                        key_difference_blocks_enabled,
                    ) = self._get_scan_display_options()
                    (
                        repair_preview_enabled,
                        mask_preview_enabled,
                        preview_interval,
                        preview_refresh_requested,
                    ) = self._get_preview_options()
                    include_display_components = (
                        image_changes_enabled
                        or key_difference_blocks_enabled
                    )
                    if frame.shape[1] != width or frame.shape[0] != height:
                        frame = cv2.resize(frame, (width, height))
                    small_width = min(360, width)
                    small_height = max(
                        1,
                        round(height * small_width / width),
                    )
                    small_bgr = cv2.resize(
                        frame,
                        (small_width, small_height),
                    )
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    active_boxes = self._active_boxes(segment, timestamp)
                    change_result = change_gate.evaluate(
                        small_bgr,
                        gray,
                        active_boxes,
                        frame_exclusions,
                        include_display_components=(
                            include_display_components
                        ),
                        include_key_differences=(
                            key_difference_blocks_enabled
                        ),
                    )
                    change_triggered = bool(change_result["triggered"])
                    fallback_due = (
                        timestamp - last_ocr_time
                        >= self.ocr_fallback_interval
                    )
                    should_recognize = _scan_ocr_is_due(
                        change_triggered,
                        fallback_due,
                        preview_refresh_requested,
                        mask_preview_enabled,
                    )
                    trigger_reasons = []
                    if change_triggered:
                        reason_labels = {
                            "first_frame": "首帧",
                            "pixel_change_threshold": "未识别区域像素变化达到门槛",
                            "recognized_box_contrast_increase": (
                                "已识别文字对比度提升达到门槛"
                            ),
                            "pixel_and_contrast_threshold": (
                                "像素变化和文字对比度均达到门槛"
                            ),
                        }
                        trigger_reasons.append(
                            reason_labels.get(
                                change_result["reason"],
                                "画面变化达到门槛",
                            )
                        )
                    if fallback_due:
                        trigger_reasons.append("兜底间隔到期")
                    previously_active_ids = {
                        box.overlay_id
                        for box in self._active_boxes(segment, timestamp)
                    }
                    raw_result_count = None
                    detections = []
                    collect_mask_diagnostics = (
                        recognition_results_visible or mask_preview_enabled
                    )
                    ocr_candidates = (
                        []
                        if collect_mask_diagnostics
                        else None
                    )
                    if should_recognize:
                        raw_result, using_directml = _run_removal_ocr(
                            frame,
                            self.hardware_acceleration,
                            self.recognition_model_path,
                            frame_exclusions,
                        )
                        if self.hardware_acceleration:
                            self.status.emit(
                                "OCR 使用 DirectML 硬件加速。"
                                if using_directml
                                else "OCR 正在使用 CPU 处理。"
                            )
                        try:
                            raw_result_count = (
                                len(raw_result)
                                if raw_result is not None
                                else 0
                            )
                        except TypeError:
                            raw_result_count = 0
                        detections = _boxes_from_ocr(
                            frame,
                            raw_result,
                            frame_exclusions,
                            timestamp,
                            segment_end,
                            self.ocr_min_contrast,
                            self.ocr_min_confidence_percent,
                            self.ocr_min_text_height_px,
                            ocr_diagnostics=ocr_candidates,
                            exclude_arabic_digits=self.exclude_arabic_digits,
                            exclude_single_character=(
                                self.exclude_single_character
                            ),
                            excluded_strings=self.excluded_strings,
                            box_expansion_percent=(
                                self.ocr_box_expansion_percent
                            ),
                            foreground_difference=(
                                self.ocr_foreground_difference
                            ),
                            foreground_cluster_radius=(
                                self.ocr_foreground_cluster_radius
                            ),
                            mask_growth_adjacent_difference=(
                                self.ocr_mask_growth_adjacent_difference
                            ),
                            mask_growth_text_difference=(
                                self.ocr_mask_growth_text_difference
                            ),
                            existing_tracks=segment.overlays,
                            match_tolerance_pixels=(
                                self.repair_expansion_pixels
                            ),
                            track_anchor_rects=self._ocr_track_anchor_rects,
                            track_anchor_texts=self._ocr_track_anchor_texts,
                            verify_foreground=True,
                            verification_hardware_acceleration=(
                                self.hardware_acceleration
                            ),
                            verification_model_path=self.recognition_model_path,
                            include_difference_contours=mask_preview_enabled,
                        )
                        last_ocr_candidates = ocr_candidates or []
                        matched_heartbeats = self._merge_detections(
                            segment,
                            detections,
                            timestamp,
                        )
                        for diagnostic in ocr_candidates or ():
                            candidate_index = diagnostic.get(
                                "candidate_index"
                            )
                            diagnostic["track_heartbeat"] = (
                                matched_heartbeats.get(candidate_index, 1)
                            )
                        last_ocr_time = timestamp
                        last_ocr_frame = max(
                            0,
                            int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1,
                        )
                        change_gate.mark_baseline(small_bgr, gray)
                    self._sample_active_text_colors(
                        segment,
                        frame,
                        timestamp,
                    )
                    if self._stop_if_interrupted(
                        next_sample,
                        segment_end,
                        segment.start,
                        last_ocr_time,
                        last_ocr_frame,
                    ):
                        return
                    active_boxes = self._active_boxes(segment, timestamp)
                    active_ocr_ids = {
                        box.overlay_id
                        for box in active_boxes
                        if not box.manual_overlay
                    }
                    recognition_boxes_changed = (
                        active_ocr_ids != last_active_ocr_ids
                    )
                    if should_recognize and repair_mode == SCENE_FRAME_REPAIR:
                        new_or_resumed_tracks = [
                            box
                            for box in segment.overlays
                            if box.overlay_id not in before_checked
                            and box.start_time is not None
                            and box.start_time <= timestamp
                        ]
                        for box in new_or_resumed_tracks:
                            before_checked.add(box.overlay_id)
                            self.status.emit(
                                "正在检查文字出现前的干净帧…"
                            )
                            before_references = find_neighbor_references(
                                self.video_path,
                                segment,
                                box,
                                width,
                                height,
                                duration,
                                initialize_ocr=True,
                                mask_mode=mask_mode,
                                expansion_pixels=self.repair_expansion_pixels,
                                include_before=True,
                                include_after=False,
                                before_candidate_count=self.before_candidate_count,
                                after_candidate_count=self.after_candidate_count,
                                cancel_check=self.isInterruptionRequested,
                            )
                            if self._stop_if_interrupted(
                                next_sample,
                                segment_end,
                                segment.start,
                                last_ocr_time,
                                last_ocr_frame,
                            ):
                                return
                            if select_suitable_reference(
                                frame,
                                box,
                                before_references,
                                active_boxes,
                                mask_mode,
                                self.repair_expansion_pixels,
                                similarity_settings=self.similarity_settings,
                            ) is not None:
                                reference_cache[box.overlay_id] = (
                                    before_references
                                )
                                before_suitable.add(box.overlay_id)
                                self.status.emit(
                                    f"{timestamp:.2f}s：前帧参考与文字出现时的"
                                    "背景相符；扫描期间仍逐帧复核。"
                                )
                            else:
                                reference_cache[box.overlay_id] = []
                                self.status.emit(
                                    f"{timestamp:.2f}s：前帧参考不适合当前背景；"
                                    "文字框仍存在时使用邻近修复，"
                                    "确认文字结束后再找后帧。"
                                )

                        ended_boxes = [
                            box
                            for box in segment.overlays
                            if box.overlay_id in previously_active_ids
                            and box.end_time is not None
                            and box.end_time <= timestamp
                        ]
                        for box in ended_boxes:
                            if (
                                box.overlay_id in before_suitable
                                or box.overlay_id in after_searched
                            ):
                                continue
                            self.status.emit(
                                f"{box.end_time:.2f}s：文字框已结束，"
                                "前帧不适合，正在搜索结束后的后帧…"
                            )
                            after_references = find_neighbor_references(
                                self.video_path,
                                segment,
                                box,
                                width,
                                height,
                                duration,
                                initialize_ocr=True,
                                mask_mode=mask_mode,
                                expansion_pixels=self.repair_expansion_pixels,
                                include_before=False,
                                include_after=True,
                                before_candidate_count=self.before_candidate_count,
                                after_candidate_count=self.after_candidate_count,
                                cancel_check=self.isInterruptionRequested,
                            )
                            if self._stop_if_interrupted(
                                next_sample,
                                segment_end,
                                segment.start,
                                last_ocr_time,
                                last_ocr_frame,
                            ):
                                return
                            reference_cache[box.overlay_id] = after_references
                            after_searched.add(box.overlay_id)
                            self.status.emit(
                                f"后帧搜索完成：找到 {len(after_references)} 个候选；"
                                "扫描预览不回溯重算已结束的帧，"
                                "导出时会逐帧验证这些候选。"
                            )
                    original_image = _bgr_to_qimage(frame)
                    any_preview_enabled = (
                        repair_preview_enabled or mask_preview_enabled
                    )
                    repaired_image = None
                    if repair_preview_is_due(
                        any_preview_enabled,
                        timestamp,
                        last_repair_preview_timestamp,
                        preview_interval,
                        force=(
                            recognition_boxes_changed
                            or preview_refresh_requested
                        ),
                    ):
                        if repair_preview_enabled:
                            def report_repair_status(
                                box: OverlayBox,
                                message: str,
                            ) -> None:
                                if last_repair_status.get(box.overlay_id) == message:
                                    return
                                last_repair_status[box.overlay_id] = message
                                source_text = " ".join(box.source_text.split())[:32]
                                self.status.emit(
                                    f"扫描 {timestamp:.2f}s："
                                    f"“{source_text}”{message}"
                                )

                            repaired = repair_frame(
                                frame,
                                active_boxes,
                                repair_mode,
                                references={
                                    box.overlay_id: reference_cache.get(
                                        box.overlay_id,
                                        [],
                                    )
                                    for box in active_boxes
                                },
                                mask_mode=mask_mode,
                                expansion_pixels=self.repair_expansion_pixels,
                                similarity_settings=self.similarity_settings,
                                status_callback=report_repair_status,
                            )
                            repaired_image = _bgr_to_qimage(repaired)
                        else:
                            repaired_image = original_image
                        last_repair_preview_timestamp = timestamp
                    self.preview_frame.emit(
                        original_image,
                        active_boxes,
                        repaired_image,
                        timestamp,
                        (
                            last_ocr_candidates
                            if collect_mask_diagnostics
                            else []
                        ),
                        (
                            change_result.get("changed_components", ())
                            if change_triggered
                            else ()
                        ),
                    )
                    if (
                        timestamp - last_ocr_status_timestamp >= 0.5
                        or last_ocr_status_timestamp < -1e8
                        or change_result["reason"]
                        != last_change_status_reason
                    ):
                        if should_recognize:
                            ocr_status = (
                                f"已触发 OCR（{'、'.join(trigger_reasons)}）；"
                                f"原始结果 {raw_result_count} 条，"
                                f"筛选后 {len(detections)} 个框，"
                                f"现存轨迹 {len(active_boxes)} 个。"
                            )
                        else:
                            ocr_status = (
                                "本帧未触发 OCR（画面变化未达到门槛，"
                                "兜底间隔未到）。"
                            )
                        self.status.emit(
                            f"扫描 {timestamp:.3f}s：{ocr_status}"
                        )
                        last_ocr_status_timestamp = timestamp
                        last_change_status_reason = change_result["reason"]
                    last_active_ids = {
                        box.overlay_id for box in active_boxes
                    }
                    last_active_ocr_ids = active_ocr_ids
                    processed_samples += 1
                    self.progress.emit(
                        min(
                            99,
                            round(
                                processed_samples
                                / max(1, total_samples)
                                * 100
                            ),
                        )
                    )
                    if timestamp - last_checkpoint_time >= 5:
                        self._save_checkpoint(
                            min(next_sample, segment_end),
                            segment.start,
                            last_ocr_time
                            if last_ocr_time >= segment.start
                            else None,
                            last_ocr_frame
                            if last_ocr_time >= segment.start
                            else None,
                        )
                        last_checkpoint_time = timestamp
                self._finish_segment_tracks(segment, segment_end)
                if repair_mode == SCENE_FRAME_REPAIR and last_active_ids:
                    for box in segment.overlays:
                        if (
                            box.overlay_id not in last_active_ids
                            or box.overlay_id in before_suitable
                            or box.overlay_id in after_searched
                        ):
                            continue
                        box.end_time = segment_end
                        self.status.emit(
                            f"{segment_end:.2f}s：文字延续到分段结束，"
                            "前帧不适合，正在搜索分段结束后的后帧…"
                        )
                        reference_cache[box.overlay_id] = (
                            find_neighbor_references(
                                self.video_path,
                                segment,
                                box,
                                width,
                                height,
                                duration,
                                initialize_ocr=True,
                                mask_mode=mask_mode,
                                expansion_pixels=self.repair_expansion_pixels,
                                include_before=False,
                                include_after=True,
                                before_candidate_count=self.before_candidate_count,
                                after_candidate_count=self.after_candidate_count,
                                cancel_check=self.isInterruptionRequested,
                            )
                        )
                        if self._stop_if_interrupted(
                            next_sample,
                            segment_end,
                            segment.start,
                            last_ocr_time,
                            last_ocr_frame,
                        ):
                            return
                        self.status.emit(
                            f"后帧搜索完成：找到 "
                            f"{len(reference_cache[box.overlay_id])} 个候选；"
                            "导出时会逐帧验证这些候选。"
                        )
                        after_searched.add(box.overlay_id)
                if self._stop_if_interrupted(
                    next_sample,
                    segment_end,
                    segment.start,
                    last_ocr_time,
                    last_ocr_frame,
                ):
                    return

            if not processed_samples:
                self.failed.emit("所选时间段内没有可处理的视频帧。")
                return
            self.checkpoint_path.unlink(missing_ok=True)
            self.reference_cache = reference_cache
            self.progress.emit(100)
            self.succeeded.emit(
                self.segments,
                width,
                height,
                reference_cache,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            capture.release()


class OCRPreviewTask(QThread):
    succeeded = Signal(object, object, object, object)
    failed = Signal(str)
    status = Signal(str)

    def __init__(
        self,
        frame: np.ndarray | None,
        timestamp: float,
        segment: TranslationSegment,
        hardware_acceleration: bool,
        recognition_model_path: str,
        video_path: str = "",
        parent=None,
        repair_expansion_pixels: int = DEFAULT_REPAIR_EXPANSION_PIXELS,
        before_candidate_count: int = DEFAULT_BEFORE_REFERENCE_CANDIDATES,
        after_candidate_count: int = DEFAULT_AFTER_REFERENCE_CANDIDATES,
        reference_agreement_percent: float = DEFAULT_REFERENCE_AGREEMENT_PERCENT,
        reference_pixel_delta: int = DEFAULT_REFERENCE_PIXEL_DELTA,
        ocr_min_contrast: float = DEFAULT_OCR_MIN_CONTRAST,
        ocr_min_confidence_percent: float = DEFAULT_OCR_MIN_CONFIDENCE_PERCENT,
        ocr_min_text_height_px: int = DEFAULT_OCR_MIN_TEXT_HEIGHT_PX,
        ocr_box_expansion_percent: float = DEFAULT_OCR_BOX_EXPANSION_PERCENT,
        exclude_arabic_digits: bool = True,
        exclude_single_character: bool = True,
        excluded_strings: list[str] | None = None,
        similarity_settings: ImageSimilaritySettings | None = None,
        ocr_foreground_difference: float = (
            DEFAULT_OCR_FOREGROUND_DIFFERENCE
        ),
        ocr_foreground_cluster_radius: float = (
            DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS
        ),
        ocr_mask_growth_adjacent_difference: float = (
            DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE
        ),
        ocr_mask_growth_text_difference: float = (
            DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE
        ),
    ) -> None:
        super().__init__(parent)
        self.frame = None if frame is None else frame.copy()
        self.video_path = video_path
        self.timestamp = timestamp
        self.segment = deepcopy(segment)
        self.hardware_acceleration = hardware_acceleration
        self.recognition_model_path = recognition_model_path
        self.repair_expansion_pixels = normalize_repair_expansion_pixels(
            repair_expansion_pixels
        )
        self.before_candidate_count = normalize_reference_candidate_count(
            before_candidate_count,
            DEFAULT_BEFORE_REFERENCE_CANDIDATES,
        )
        self.after_candidate_count = normalize_reference_candidate_count(
            after_candidate_count,
            DEFAULT_AFTER_REFERENCE_CANDIDATES,
        )
        self.similarity_settings = similarity_settings or (
            settings_from_legacy_thresholds(
                reference_agreement_percent,
                reference_pixel_delta,
            )
        )
        self.ocr_min_contrast = normalize_ocr_min_contrast(ocr_min_contrast)
        self.ocr_min_confidence_percent = normalize_ocr_min_confidence_percent(
            ocr_min_confidence_percent
        )
        self.ocr_min_text_height_px = normalize_ocr_min_text_height_px(
            ocr_min_text_height_px
        )
        self.ocr_box_expansion_percent = (
            normalize_ocr_box_expansion_percent(
                ocr_box_expansion_percent
            )
        )
        self.ocr_foreground_difference = (
            normalize_ocr_foreground_difference(
                ocr_foreground_difference
            )
        )
        self.ocr_foreground_cluster_radius = (
            normalize_ocr_foreground_cluster_radius(
                ocr_foreground_cluster_radius
            )
        )
        self.ocr_mask_growth_adjacent_difference = (
            normalize_ocr_mask_growth_difference(
                ocr_mask_growth_adjacent_difference,
                DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
            )
        )
        self.ocr_mask_growth_text_difference = (
            normalize_ocr_mask_growth_difference(
                ocr_mask_growth_text_difference,
                DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
            )
        )
        self.exclude_arabic_digits = bool(exclude_arabic_digits)
        self.exclude_single_character = bool(exclude_single_character)
        self.excluded_strings = normalize_ocr_excluded_strings(excluded_strings)

    def run(self) -> None:
        try:
            frame = self.frame
            duration = max(
                self.timestamp + 1.0,
                self.segment.end or 0.0,
            )
            if frame is None:
                capture = cv2.VideoCapture(self.video_path)
                if not capture.isOpened():
                    self.failed.emit("无法读取选中时间点的视频帧。")
                    return
                fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if frame_count > 0 and fps > 0:
                    duration = frame_count / fps
                capture.set(cv2.CAP_PROP_POS_MSEC, self.timestamp * 1000)
                success, frame = capture.read()
                capture.release()
                if not success:
                    self.failed.emit("无法解码选中时间点的视频帧。")
                    return
            raw_result, using_directml = _run_removal_ocr(
                frame,
                self.hardware_acceleration,
                self.recognition_model_path,
                _exclusions_at_time(
                    self.segment.exclusions,
                    self.timestamp,
                ),
            )
            if self.hardware_acceleration and not using_directml:
                self.status.emit("DirectML 不可用，单帧预览使用 CPU。")
            ocr_diagnostics = []
            detections = _boxes_from_ocr(
                frame,
                raw_result,
                _exclusions_at_time(
                    self.segment.exclusions,
                    self.timestamp,
                ),
                self.timestamp,
                self.timestamp,
                self.ocr_min_contrast,
                self.ocr_min_confidence_percent,
                self.ocr_min_text_height_px,
                ocr_diagnostics=ocr_diagnostics,
                exclude_arabic_digits=self.exclude_arabic_digits,
                exclude_single_character=self.exclude_single_character,
                excluded_strings=self.excluded_strings,
                box_expansion_percent=self.ocr_box_expansion_percent,
                foreground_difference=self.ocr_foreground_difference,
                foreground_cluster_radius=(
                    self.ocr_foreground_cluster_radius
                ),
                mask_growth_adjacent_difference=(
                    self.ocr_mask_growth_adjacent_difference
                ),
                mask_growth_text_difference=(
                    self.ocr_mask_growth_text_difference
                ),
                verify_foreground=True,
                verification_hardware_acceleration=self.hardware_acceleration,
                verification_model_path=self.recognition_model_path,
                include_difference_contours=True,
            )
            detections.extend(
                deepcopy(box)
                for box in self.segment.overlays
                if box.manual_overlay
                and (box.start_time is None or box.start_time <= self.timestamp)
                and (box.end_time is None or self.timestamp < box.end_time)
            )
            repair_mode, mask_mode = resolve_repair_options(
                self.segment.text_processing_mode,
                self.segment.repair_mode,
                self.segment.removal_mask_mode,
                LOCAL_REPAIR,
            )
            references = {}
            if repair_mode == SCENE_FRAME_REPAIR and self.video_path:
                for box in detections:
                    if box.manual_overlay:
                        self.status.emit(
                            f"{self.timestamp:.2f}s：正在搜索文字框前后的干净帧…"
                        )
                        references[box.overlay_id] = find_neighbor_references(
                            self.video_path,
                            self.segment,
                            box,
                            frame.shape[1],
                            frame.shape[0],
                            duration,
                            initialize_ocr=True,
                            mask_mode=mask_mode,
                            expansion_pixels=self.repair_expansion_pixels,
                            before_candidate_count=self.before_candidate_count,
                            after_candidate_count=self.after_candidate_count,
                        )
                        self.status.emit(
                            f"前后帧搜索完成：找到 "
                            f"{len(references[box.overlay_id])} 个候选。"
                        )
                        continue
                    matching_track = None
                    best_score = 0.0
                    detected_rect = box.source_rect
                    for track in self.segment.overlays:
                        if (
                            track.manual_overlay
                            or _text_key(track.source_text)
                            != _text_key(box.source_text)
                            or (
                                track.start_time is not None
                                and track.start_time > self.timestamp
                            )
                            or (
                                track.end_time is not None
                                and self.timestamp >= track.end_time
                            )
                        ):
                            continue
                        geometry_matches, _needs_separator_trim = (
                            _track_rect_matches_detection(
                                track.source_rect,
                                track.source_text,
                                detected_rect,
                                box.source_text,
                                self.repair_expansion_pixels,
                                frame.shape[1],
                                frame.shape[0],
                            )
                        )
                        if not geometry_matches:
                            continue
                        score = _rect_iou(track.source_rect, detected_rect)
                        if matching_track is None or score > best_score:
                            matching_track = track
                            best_score = score
                    has_matching_track = matching_track is not None
                    if has_matching_track:
                        box.start_time = matching_track.start_time
                        box.end_time = matching_track.end_time
                    else:
                        box.start_time = self.timestamp
                        box.end_time = self.timestamp
                    self.status.emit(
                        f"{self.timestamp:.2f}s：正在搜索文字出现前的干净帧…"
                    )
                    before_references = find_neighbor_references(
                        self.video_path,
                        self.segment,
                        box,
                        frame.shape[1],
                        frame.shape[0],
                        duration,
                        initialize_ocr=True,
                        mask_mode=mask_mode,
                        expansion_pixels=self.repair_expansion_pixels,
                        include_before=True,
                        include_after=False,
                        before_candidate_count=self.before_candidate_count,
                        after_candidate_count=self.after_candidate_count,
                    )
                    if select_suitable_reference(
                        frame,
                        box,
                        before_references,
                        self.segment.overlays + detections,
                        mask_mode,
                        self.repair_expansion_pixels,
                        similarity_settings=self.similarity_settings,
                    ) is not None:
                        references[box.overlay_id] = before_references
                        self.status.emit(
                            f"{self.timestamp:.2f}s：前帧参考适合当前画面；"
                            "不匹配时会回退邻近修复。"
                        )
                    elif (
                        has_matching_track
                        and matching_track.end_time is not None
                    ):
                        self.status.emit(
                            f"{self.timestamp:.2f}s：前帧参考不适合当前画面，"
                            "正在搜索文字结束后的后帧…"
                        )
                        references[box.overlay_id] = find_neighbor_references(
                            self.video_path,
                            self.segment,
                            box,
                            frame.shape[1],
                            frame.shape[0],
                            duration,
                            initialize_ocr=True,
                            mask_mode=mask_mode,
                            expansion_pixels=self.repair_expansion_pixels,
                            include_before=False,
                            include_after=True,
                            before_candidate_count=self.before_candidate_count,
                            after_candidate_count=self.after_candidate_count,
                        )
                        self.status.emit(
                            f"后帧搜索完成：找到 "
                            f"{len(references[box.overlay_id])} 个候选。"
                        )
                    else:
                        references[box.overlay_id] = []
                        self.status.emit(
                            f"{self.timestamp:.2f}s：前帧不适合，且尚无已确认的"
                            "文字结束时间；当前帧使用邻近修复。"
                        )
            repair = repair_frame(
                frame,
                detections,
                repair_mode,
                references=references,
                mask_mode=mask_mode,
                expansion_pixels=self.repair_expansion_pixels,
                similarity_settings=self.similarity_settings,
                status_callback=lambda box, message: self.status.emit(
                    f"预览 {self.timestamp:.2f}s："
                    f"“{' '.join(box.source_text.split())[:32]}”{message}"
                ),
            )
            original_image = _bgr_to_qimage(frame)
            repaired_image = _bgr_to_qimage(repair)
            self.succeeded.emit(
                original_image,
                detections,
                repaired_image,
                ocr_diagnostics,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
