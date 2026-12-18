from __future__ import annotations

import base64

import cv2
import numpy as np

from .models import OverlayBox
from .ocr_filters import (
    DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS,
    DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
    DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
)
from .ocr_removal import _foreground_layout_score, _grow_mask_from_seed


def _mask_contours(
    mask: np.ndarray,
    rect: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> list[dict]:
    x0, y0, _x1, _y1 = rect
    contours, hierarchy = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if hierarchy is None:
        return []
    result = []
    for index, contour in enumerate(contours):
        points = contour.reshape(-1, 2)
        is_hole = int(hierarchy[0][index][3]) >= 0
        if len(points) >= 3:
            result.append(
                {
                    "is_hole": is_hole,
                    "points": [
                        (
                            float((x0 + int(x)) / frame_width),
                            float((y0 + int(y)) / frame_height),
                        )
                        for x, y in points
                    ],
                }
            )
        elif len(points):
            if is_hole:
                continue
            component_mask = np.zeros(mask.shape, dtype=np.uint8)
            cv2.drawContours(component_mask, [contour], -1, 255, cv2.FILLED)
            py, px = np.nonzero(component_mask)
            result.append(
                {
                    "is_hole": False,
                    "pixel_values": [
                        (
                            float((x0 + int(x)) / frame_width),
                            float((y0 + int(y)) / frame_height),
                            255,
                        )
                        for x, y in zip(px, py)
                    ],
                }
            )
    return result


def build_manual_repair_overlay(
    frame_bgr: np.ndarray,
    cue_id: str,
    box: tuple[float, float, float, float],
    encoded_seed_mask: str,
    start_time: float,
    end_time: float,
) -> OverlayBox | None:
    if not encoded_seed_mask:
        return None
    try:
        payload = base64.b64decode(encoded_seed_mask, validate=True)
        seed = cv2.imdecode(
            np.frombuffer(payload, dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
    except (ValueError, TypeError):
        return None
    if seed is None or seed.size == 0:
        return None

    height, width = frame_bgr.shape[:2]
    x, y, region_width, region_height = box
    x0 = max(0, min(width - 1, int(np.floor(x * width))))
    y0 = max(0, min(height - 1, int(np.floor(y * height))))
    x1 = max(x0 + 1, min(width, int(np.ceil((x + region_width) * width))))
    y1 = max(y0 + 1, min(height, int(np.ceil((y + region_height) * height))))
    crop = frame_bgr[y0:y1, x0:x1]
    seed = cv2.resize(
        seed,
        (x1 - x0, y1 - y0),
        interpolation=cv2.INTER_NEAREST,
    ) > 0
    sampled = crop[seed]
    if not len(sampled):
        return None

    radius = DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS
    bin_size = max(
        4,
        min(32, int(round(max(4.0, radius * np.sqrt(3.0) / 2.0)))),
    )
    quantized_seed = sampled[:, ::-1].astype(np.uint8) // bin_size
    seed_bins, inverse, counts = np.unique(
        quantized_seed,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    palette = []
    for bin_index in np.argsort(counts)[::-1][:24]:
        colors = sampled[inverse == bin_index]
        palette.append(np.mean(colors, axis=0))
    palette_array = np.asarray(palette, dtype=np.float32)
    if palette_array.size == 0:
        return None

    pixels = crop.astype(np.float32)
    distances = np.sum(
        (pixels[:, :, None, :] - palette_array[None, None, :, :]) ** 2,
        axis=3,
    )
    closest_palette = np.argmin(distances, axis=2)
    minimum_distance = np.min(distances, axis=2)
    radius_squared = 3.0 * radius**2
    mask = np.zeros(seed.shape, dtype=bool)
    seen_clusters: list[np.ndarray] = []
    layout = (0, 0, crop.shape[1], crop.shape[0])
    for palette_index in range(len(palette_array)):
        cluster = minimum_distance <= radius_squared
        cluster &= closest_palette == palette_index
        if not np.any(cluster):
            continue
        brush_hits = int(np.count_nonzero(cluster & seed))
        if brush_hits == 0:
            continue
        if _foreground_layout_score(cluster, layout, None) <= 0.0:
            continue
        if any(
            np.count_nonzero(cluster & previous)
            / max(
                1,
                min(
                    int(np.count_nonzero(cluster)),
                    int(np.count_nonzero(previous)),
                ),
            )
            >= 0.9
            for previous in seen_clusters
        ):
            continue
        seen_clusters.append(cluster)
        mask |= cluster
    if not np.any(mask):
        return None

    text_distance_squared = np.min(distances, axis=2)
    mask = _grow_mask_from_seed(
        mask,
        pixels,
        text_distance_squared,
        DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
        DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
    )
    component_count, labels, stats, _centroids = (
        cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8,
        )
    )
    retained = np.zeros(mask.shape, dtype=np.uint8)
    minimum_area = max(2, round(mask.shape[0] * 0.02))
    for label in range(1, component_count):
        component = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        component_width = int(stats[label, cv2.CC_STAT_WIDTH])
        touches_brush = bool(np.any(component & seed))
        if not touches_brush and (
            area < minimum_area
            or component_height < mask.shape[0] * 0.1
            or component_height > mask.shape[0] * 1.15
            or (
                component_width > mask.shape[1] * 0.72
                and area
                > component_width * component_height * 0.55
            )
        ):
            continue
        retained[component] = 255
    if not np.any(retained):
        return None

    source_rect = (x, y, region_width, region_height)
    return OverlayBox(
        x=x,
        y=y,
        width=region_width,
        height=region_height,
        manual_overlay=True,
        start_time=start_time,
        end_time=end_time,
        overlay_id=cue_id,
        source_x=x,
        source_y=y,
        source_width=region_width,
        source_height=region_height,
        ocr_match_rect=source_rect,
        source_mask_contours=_mask_contours(
            retained,
            (x0, y0, x1, y1),
            width,
            height,
        ),
        text_processing_mode="character",
        removal_mask_mode="glyph",
    )
