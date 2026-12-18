from __future__ import annotations

import math

import numpy as np


DEFAULT_OCR_MIN_CONTRAST = 42.0
DEFAULT_OCR_MIN_CONFIDENCE_PERCENT = 50.0
LEGACY_DEFAULT_OCR_MIN_CONFIDENCE = 0.5
DEFAULT_OCR_MIN_TEXT_HEIGHT_PX = 8
DEFAULT_OCR_BOX_EXPANSION_PERCENT = 10.0
MAX_OCR_BOX_EXPANSION_PERCENT = 100.0
DEFAULT_OCR_FOREGROUND_DIFFERENCE = 42.0
DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS = 20.0
DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE = 80.0
DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE = 80.0
OCR_BACKGROUND_SAMPLE_COUNT = 500
MIN_OCR_BACKGROUND_SAMPLES = 50


def normalize_ocr_min_contrast(value: object) -> float:
    try:
        contrast = float(value)
    except (TypeError, ValueError):
        contrast = DEFAULT_OCR_MIN_CONTRAST
    if not math.isfinite(contrast):
        contrast = DEFAULT_OCR_MIN_CONTRAST
    return max(0.0, min(255.0, contrast))


def normalize_ocr_min_confidence_percent(value: object) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        confidence = DEFAULT_OCR_MIN_CONFIDENCE_PERCENT
    if not math.isfinite(confidence):
        confidence = DEFAULT_OCR_MIN_CONFIDENCE_PERCENT
    return max(0.0, min(100.0, confidence))


def load_ocr_min_confidence_percent(settings) -> float:
    value = settings.value("removal_ocr_min_confidence_percent", None)
    if value is not None:
        return normalize_ocr_min_confidence_percent(value)

    legacy_value = settings.value(
        "removal_ocr_min_confidence",
        LEGACY_DEFAULT_OCR_MIN_CONFIDENCE,
    )
    try:
        legacy_confidence = float(legacy_value)
    except (TypeError, ValueError):
        return DEFAULT_OCR_MIN_CONFIDENCE_PERCENT
    if 0.0 <= legacy_confidence <= 1.0:
        legacy_confidence *= 100.0
    return normalize_ocr_min_confidence_percent(legacy_confidence)


def normalize_ocr_min_text_height_px(value: object) -> int:
    try:
        height = int(value)
    except (TypeError, ValueError):
        height = DEFAULT_OCR_MIN_TEXT_HEIGHT_PX
    return max(0, min(4096, height))


def normalize_ocr_foreground_difference(value: object) -> float:
    try:
        difference = float(value)
    except (TypeError, ValueError, OverflowError):
        difference = DEFAULT_OCR_FOREGROUND_DIFFERENCE
    if not math.isfinite(difference):
        difference = DEFAULT_OCR_FOREGROUND_DIFFERENCE
    return max(0.0, min(255.0, difference))


def normalize_ocr_foreground_cluster_radius(value: object) -> float:
    try:
        radius = float(value)
    except (TypeError, ValueError, OverflowError):
        radius = DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS
    if not math.isfinite(radius):
        radius = DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS
    return max(0.0, min(255.0, radius))


def normalize_ocr_mask_growth_difference(value: object, default: float) -> float:
    try:
        difference = float(value)
    except (TypeError, ValueError, OverflowError):
        difference = default
    if not math.isfinite(difference):
        difference = default
    return max(0.0, min(255.0, difference))


def normalize_ocr_box_expansion_percent(value: object) -> float:
    try:
        percent = float(value)
    except (TypeError, ValueError, OverflowError):
        percent = DEFAULT_OCR_BOX_EXPANSION_PERCENT
    if not math.isfinite(percent):
        percent = DEFAULT_OCR_BOX_EXPANSION_PERCENT
    return max(0.0, min(MAX_OCR_BOX_EXPANSION_PERCENT, percent))


def ocr_candidate_pixel_rectangles(
    raw_result: object,
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[int, int, int, int], ...]:
    rectangles = []
    if not isinstance(raw_result, (list, tuple)):
        return ()
    for item in raw_result:
        if not isinstance(item, (list, tuple)) or not item:
            continue
        try:
            points = np.asarray(item[0], dtype=np.float32).reshape(-1, 2)
        except (TypeError, ValueError):
            continue
        if points.size == 0 or not np.isfinite(points).all():
            continue
        x0 = max(0, min(frame_width - 1, int(points[:, 0].min())))
        y0 = max(0, min(frame_height - 1, int(points[:, 1].min())))
        x1 = max(x0 + 1, min(frame_width, int(points[:, 0].max())))
        y1 = max(y0 + 1, min(frame_height, int(points[:, 1].max())))
        rectangles.append((x0, y0, x1, y1))
    return tuple(rectangles)


def sample_ocr_background_patch_colors(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    *,
    neighbor_rects: tuple[tuple[int, int, int, int], ...] = (),
    valid_mask: np.ndarray | None = None,
    min_samples: int = MIN_OCR_BACKGROUND_SAMPLES,
    patch_radius: int = 1,
    max_patch_size: int = 5,
    trace: dict | None = None,
) -> np.ndarray:
    frame_height, frame_width = image.shape[:2]
    if valid_mask is not None and valid_mask.shape != (frame_height, frame_width):
        return np.empty((0,), dtype=image.dtype)

    x0, y0, x1, y1 = rect
    patch_radius = max(1, int(patch_radius))
    min_samples = max(1, int(min_samples))
    max_patch_size = max(patch_radius * 2 + 1, int(max_patch_size))
    patch_shapes = sorted(
        (
            (width, depth)
            for width in range(1, max_patch_size + 1)
            for depth in range(1, max_patch_size + 1)
            if width * depth > 4
        ),
        key=lambda shape: (
            -(shape[0] * shape[1]),
            abs(shape[0] - shape[1]),
            -min(shape),
        ),
    )
    sides = ("top", "bottom", "left", "right")
    samples: list[np.ndarray] = []
    sample_points: list[tuple[int, int]] = []
    sampled_patches: set[tuple[int, int, int, int]] = set()
    sample_patch_rects: list[tuple[int, int, int, int]] = []
    radius_used = 0
    stop_reasons: dict[str, str] = {}
    max_layers = max(frame_width, frame_height) + max_patch_size + 2

    for side in sides:
        if side in ("top", "bottom"):
            positions = list(range(x0, x1))
            if len(positions) > 8:
                indices = np.linspace(0, len(positions) - 1, 8, dtype=np.int32)
                positions = [positions[int(index)] for index in indices]
            rays = [(position, y0 if side == "top" else y1) for position in positions]
        else:
            positions = list(range(y0, y1))
            if len(positions) > 8:
                indices = np.linspace(0, len(positions) - 1, 8, dtype=np.int32)
                positions = [positions[int(index)] for index in indices]
            rays = [(x0 if side == "left" else x1, position) for position in positions]

        for px, py in rays:
            crossed_neighbors: set[int] = set()
            offset = 0
            for _layer in range(1, max_layers + 1):
                blocked_candidates = []
                frame_candidates = 0
                sampled = False
                for patch_width, patch_depth in patch_shapes:
                    if side in ("top", "bottom"):
                        sx0 = px - patch_width // 2
                        sx1 = sx0 + patch_width
                        if side == "top":
                            sy1 = y0 - offset
                            sy0 = sy1 - patch_depth
                        else:
                            sy0 = y1 + offset
                            sy1 = sy0 + patch_depth
                    else:
                        sy0 = py - patch_width // 2
                        sy1 = sy0 + patch_width
                        if side == "left":
                            sx1 = x0 - offset
                            sx0 = sx1 - patch_depth
                        else:
                            sx0 = x1 + offset
                            sx1 = sx0 + patch_depth
                    if (
                        sx0 < 0
                        or sy0 < 0
                        or sx1 > frame_width
                        or sy1 > frame_height
                    ):
                        continue
                    frame_candidates += 1
                    patch_rect = (sx0, sy0, sx1, sy1)
                    intersecting = {
                        index
                        for index, (nx0, ny0, nx1, ny1) in enumerate(neighbor_rects)
                        if sx0 < nx1 and sx1 > nx0 and sy0 < ny1 and sy1 > ny0
                    }
                    if intersecting:
                        blocked_candidates.append((intersecting, patch_rect))
                        continue
                    if valid_mask is not None and not np.all(
                        valid_mask[sy0:sy1, sx0:sx1]
                    ):
                        continue
                    if patch_rect in sampled_patches:
                        continue

                    sampled_patches.add(patch_rect)
                    sample_patch_rects.append(patch_rect)
                    patch = image[sy0:sy1, sx0:sx1]
                    pixels = (
                        patch.reshape(-1, image.shape[2])
                        if image.ndim == 3
                        else patch.reshape(-1)
                    )
                    samples.append(
                        np.asarray(np.median(pixels, axis=0), dtype=np.float32)
                    )
                    sample_points.append(
                        ((sx0 + sx1 - 1) // 2, (sy0 + sy1 - 1) // 2)
                    )
                    radius_used = max(
                        radius_used,
                        offset + max(patch_width, patch_depth),
                    )
                    sampled = True
                    break
                if sampled:
                    break
                if not frame_candidates:
                    stop_reasons[side] = "frame_edge"
                    break
                if blocked_candidates:
                    intersecting, _patch_rect = min(
                        blocked_candidates,
                        key=lambda candidate: (
                            len(candidate[0] - crossed_neighbors),
                            -(candidate[1][2] - candidate[1][0])
                            * (candidate[1][3] - candidate[1][1]),
                        ),
                    )
                    newly_blocking = intersecting - crossed_neighbors
                    if crossed_neighbors or len(newly_blocking) != 1:
                        stop_reasons[side] = "more_than_one_neighbor_box"
                        break
                    crossed_neighbors.update(newly_blocking)
                    neighbor_index = next(iter(newly_blocking))
                    nx0, ny0, nx1, ny1 = neighbor_rects[neighbor_index]
                    if side == "top":
                        next_offset = y0 - ny0
                    elif side == "bottom":
                        next_offset = ny1 - y1
                    elif side == "left":
                        next_offset = x0 - nx0
                    else:
                        next_offset = nx1 - x1
                    offset = (
                        next_offset
                        if next_offset > offset
                        else offset + 1
                    )
                    continue
                offset += 1

    if trace is not None:
        trace.update(
            sample_count=len(samples),
            radius_used=radius_used,
            stop_reasons=stop_reasons,
            sample_points=sample_points,
            sample_patch_rects=sample_patch_rects,
            sampling_sufficient=len(samples) >= min_samples,
        )
    if not samples:
        return np.empty((0,), dtype=image.dtype)
    result = np.asarray(samples)
    return result if image.ndim == 3 else result.reshape(-1).astype(image.dtype)


def sample_ocr_background_single_points(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    *,
    neighbor_rects: tuple[tuple[int, int, int, int], ...] = (),
    valid_mask: np.ndarray | None = None,
    sample_count: int = OCR_BACKGROUND_SAMPLE_COUNT,
    min_samples: int = MIN_OCR_BACKGROUND_SAMPLES,
    trace: dict | None = None,
) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] < 3:
        return np.empty((0, 3), dtype=np.float32)
    frame_height, frame_width = image.shape[:2]
    if valid_mask is not None and valid_mask.shape != (frame_height, frame_width):
        return np.empty((0, 3), dtype=np.float32)

    sample_count = max(0, int(sample_count))
    min_samples = max(1, int(min_samples))
    x0, y0, x1, y1 = rect
    width = max(0, x1 - x0)
    height = max(0, y1 - y0)
    perimeter = 2 * (width + height)
    if perimeter <= 0 or sample_count <= 0:
        return np.empty((0, 3), dtype=np.float32)

    # Walk each pixel position along the four sides, then distribute rays evenly.
    perimeter_points = (
        [(x, y0 - 1, 0, -1) for x in range(x0, x1)]
        + [(x1, y, 1, 0) for y in range(y0, y1)]
        + [(x, y1, 0, 1) for x in range(x1 - 1, x0 - 1, -1)]
        + [
            (x0 - 1, y, -1, 0)
            for y in range(y1 - 1, y0 - 1, -1)
        ]
    )
    ray_indices = np.floor(
        np.arange(sample_count, dtype=np.float64)
        * perimeter
        / sample_count
    ).astype(np.int32)
    samples: list[np.ndarray] = []
    sample_points: list[tuple[int, int]] = []
    unique_points: set[tuple[int, int]] = set()
    stop_reasons: dict[str, int] = {}
    point_cache: dict[tuple[int, int, int, int], tuple[int, int] | None] = {}
    max_layers = max(frame_width, frame_height) + 1

    for ray_index in ray_indices:
        px, py, dx, dy = perimeter_points[int(ray_index)]
        ray_key = (px, py, dx, dy)
        sample_point = point_cache.get(ray_key, ...)
        if sample_point is ...:
            crossed_neighbors: set[int] = set()
            sample_point = None
            for offset in range(max_layers):
                sx = px + dx * offset
                sy = py + dy * offset
                if not (0 <= sx < frame_width and 0 <= sy < frame_height):
                    stop_reasons["frame_edge"] = (
                        stop_reasons.get("frame_edge", 0) + 1
                    )
                    break
                containing = {
                    index
                    for index, (nx0, ny0, nx1, ny1)
                    in enumerate(neighbor_rects)
                    if nx0 <= sx < nx1 and ny0 <= sy < ny1
                }
                if containing:
                    crossed_neighbors.update(containing)
                    if len(crossed_neighbors) > 1:
                        stop_reasons["more_than_one_neighbor_box"] = (
                            stop_reasons.get("more_than_one_neighbor_box", 0)
                            + 1
                        )
                        break
                    continue
                if valid_mask is not None and not valid_mask[sy, sx]:
                    continue
                sample_point = (sx, sy)
                break
            point_cache[ray_key] = sample_point

        if sample_point is None:
            continue
        sx, sy = sample_point
        unique_points.add(sample_point)
        samples.append(np.asarray(image[sy, sx, :3], dtype=np.float32))
        sample_points.append((sx, sy))

    if trace is not None:
        trace.update(
            sample_count=len(unique_points),
            sample_ray_count=len(samples),
            requested_sample_count=sample_count,
            unique_sample_point_count=len(unique_points),
            sample_points=sample_points,
            sample_patch_rects=[],
            stop_reasons=stop_reasons,
            sampling_sufficient=len(unique_points) >= min_samples,
        )
    if not samples:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(samples, dtype=np.float32)


def sample_ocr_background_pixels(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    *,
    neighbor_rects: tuple[tuple[int, int, int, int], ...] = (),
    excluded_sides: tuple[str, ...] = (),
    valid_mask: np.ndarray | None = None,
    start_radius: int = 3,
    min_samples: int = 32,
    trace: dict | None = None,
) -> np.ndarray:
    frame_height, frame_width = image.shape[:2]
    if valid_mask is not None and valid_mask.shape != (frame_height, frame_width):
        return np.empty((0,), dtype=image.dtype)

    x0, y0, x1, y1 = rect
    excluded_sides = {
        str(side).casefold() for side in excluded_sides
    }
    active_sides = {
        side: side not in excluded_sides
        for side in ("top", "bottom", "left", "right")
    }
    stop_reasons = {}
    samples = []
    sample_count = 0
    radius = max(1, start_radius)
    radius_used = 0

    while any(active_sides.values()) and sample_count < min_samples:
        radius_used = radius
        side_regions = {
            "top": (y0 - radius, y0 - radius + 1, x0, x1),
            "bottom": (y1 + radius - 1, y1 + radius, x0, x1),
            "left": (y0, y1, x0 - radius, x0 - radius + 1),
            "right": (y0, y1, x1 + radius - 1, x1 + radius),
        }
        for side, (y_start, y_end, x_start, x_end) in side_regions.items():
            if not active_sides[side]:
                continue
            if (
                y_start < 0
                or x_start < 0
                or y_end > frame_height
                or x_end > frame_width
            ):
                active_sides[side] = False
                stop_reasons[side] = "frame_edge"
                continue

            keep = np.ones((y_end - y_start, x_end - x_start), dtype=bool)
            if valid_mask is not None:
                keep &= valid_mask[y_start:y_end, x_start:x_end]

            blocked_by_neighbor = False
            for nx0, ny0, nx1, ny1 in neighbor_rects:
                if (nx0, ny0, nx1, ny1) == rect:
                    continue
                ix0, iy0 = max(x_start, nx0), max(y_start, ny0)
                ix1, iy1 = min(x_end, nx1), min(y_end, ny1)
                if ix0 < ix1 and iy0 < iy1:
                    keep[
                        iy0 - y_start:iy1 - y_start,
                        ix0 - x_start:ix1 - x_start,
                    ] = False
                    blocked_by_neighbor = True

            side_pixels = image[y_start:y_end, x_start:x_end][keep]
            if side_pixels.size:
                if image.ndim == 3:
                    side_pixels = side_pixels.reshape(-1, image.shape[2])
                else:
                    side_pixels = side_pixels.ravel()
                samples.append(side_pixels)
                sample_count += len(side_pixels)
            if blocked_by_neighbor:
                active_sides[side] = False
                stop_reasons[side] = "neighbor_box"

        radius += 1

    if trace is not None:
        trace.update(
            sample_count=sample_count,
            radius_used=radius_used,
            active_sides=[side for side, active in active_sides.items() if active],
            stop_reasons=stop_reasons,
        )
    if not samples:
        return np.empty((0,), dtype=image.dtype)
    return np.concatenate(samples, axis=0)


def sampled_color_palette(
    pixels: np.ndarray,
    max_colors: int = 256,
) -> np.ndarray:
    if pixels.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    palette = np.unique(
        pixels.reshape(-1, 3),
        axis=0,
    ).astype(np.float32)
    if len(palette) > max_colors:
        indices = np.linspace(
            0,
            len(palette) - 1,
            max_colors,
            dtype=np.int32,
        )
        palette = palette[indices]
    return palette


def nearest_palette_color_distances(
    image_bgr: np.ndarray,
    palette_bgr: np.ndarray,
) -> np.ndarray:
    pixels = image_bgr.reshape(-1, 3).astype(np.float32)
    distances = np.empty(len(pixels), dtype=np.float32)
    for start in range(0, len(pixels), 512):
        end = min(len(pixels), start + 512)
        delta = (
            pixels[start:end, np.newaxis, :]
            - palette_bgr[np.newaxis, :, :]
        )
        squared_distance = np.einsum("ijk,ijk->ij", delta, delta)
        distances[start:end] = np.sqrt(
            np.min(squared_distance, axis=1)
        )
    return distances.reshape(image_bgr.shape[:2])


def normalize_ocr_excluded_strings(value: object) -> list[str]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        return []
    normalized = []
    seen = set()
    for item in values:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if item and item not in seen:
            normalized.append(item)
            seen.add(item)
    return normalized


def measure_ocr_box_contrast(
    gray: np.ndarray,
    rect: tuple[float, float, float, float],
    valid_mask: np.ndarray | None = None,
    *,
    text_color: tuple[int, int, int] | None = None,
    color_image_bgr: np.ndarray | None = None,
    text_luminance: float | None = None,
    neighbor_rects: tuple[tuple[int, int, int, int], ...] = (),
) -> float:
    frame_height, frame_width = gray.shape[:2]
    if valid_mask is not None and valid_mask.shape != gray.shape:
        return 0.0
    if (
        color_image_bgr is not None
        and (
            color_image_bgr.ndim != 3
            or color_image_bgr.shape[2] < 3
            or color_image_bgr.shape[:2] != gray.shape
        )
    ):
        return 0.0
    x, y, width, height = rect
    x0 = max(0, min(frame_width - 1, round(x * frame_width)))
    y0 = max(0, min(frame_height - 1, round(y * frame_height)))
    x1 = max(
        x0 + 1,
        min(frame_width, round((x + width) * frame_width)),
    )
    y1 = max(
        y0 + 1,
        min(frame_height, round((y + height) * frame_height)),
    )
    crop = gray[y0:y1, x0:x1]
    crop_values = (
        crop.ravel()
        if valid_mask is None
        else crop[valid_mask[y0:y1, x0:x1]]
    )
    if crop_values.size == 0:
        return 0.0
    pixel_rect = (x0, y0, x1, y1)
    border = sample_ocr_background_pixels(
        gray,
        pixel_rect,
        neighbor_rects=neighbor_rects,
        valid_mask=valid_mask,
    )

    background = (
        float(np.median(border))
        if border.size
        else float(np.median(crop_values))
    )
    if text_color is not None and color_image_bgr is not None:
        color_border = sample_ocr_background_pixels(
            color_image_bgr,
            pixel_rect,
            neighbor_rects=neighbor_rects,
            valid_mask=valid_mask,
        )
        if color_border.size == 0:
            return 0.0

        color_crop = color_image_bgr[y0:y1, x0:x1, :3]
        local_background_palette = sampled_color_palette(color_border)
        text_bgr = np.asarray(text_color[::-1], dtype=np.float32)
        crop_values_bgr = color_crop.reshape(-1, 3).astype(np.float32)
        if valid_mask is not None:
            crop_values_bgr = crop_values_bgr[
                valid_mask[y0:y1, x0:x1].ravel()
            ]
        text_color_bin = (text_bgr.astype(np.uint8) // 16).astype(np.uint8)
        appears_in_crop = bool(
            np.any(
                np.all(
                    (crop_values_bgr.astype(np.uint8) // 16)
                    == text_color_bin,
                    axis=1,
                )
            )
        )
        appears_in_background = bool(
            np.any(
                np.all(
                    (local_background_palette.astype(np.uint8) // 16)
                    == text_color_bin,
                    axis=1,
                )
            )
        )
        if appears_in_crop and appears_in_background:
            local_distances = nearest_palette_color_distances(
                color_crop,
                local_background_palette,
            ).ravel()
            if valid_mask is not None:
                local_distances = local_distances[
                    valid_mask[y0:y1, x0:x1].ravel()
                ]
            threshold = float(np.percentile(local_distances, 65))
            foreground_distances = local_distances[
                local_distances > threshold
            ]
            if (
                foreground_distances.size == 0
                or foreground_distances.size > local_distances.size * 0.5
            ):
                return 0.0
            return min(
                255.0,
                float(np.median(foreground_distances) / np.sqrt(3.0)),
            )

        # Measure each sampled background pixel before taking the median.
        # Taking a per-channel median first can synthesize a color that is
        # absent from a multi-colored background.
        background_rgb = color_border.astype(np.float64)[:, ::-1]
        text_rgb = np.asarray(text_color, dtype=np.float64)
        contrast = np.linalg.norm(
            background_rgb - text_rgb,
            axis=1,
        ) / np.sqrt(3.0)
        return min(255.0, float(np.median(contrast)))

    if text_luminance is not None and math.isfinite(text_luminance):
        return abs(float(text_luminance) - background)

    contrast = np.abs(crop_values.astype(np.float32) - background)
    foreground = contrast >= max(12.0, float(np.percentile(contrast, 65)))
    if int(foreground.sum()) < max(4, crop_values.size // 100):
        return 0.0
    return float(np.median(contrast[foreground]))


def evaluate_ocr_quality(
    gray: np.ndarray,
    rect: tuple[float, float, float, float],
    confidence: float,
    min_contrast: float,
    min_confidence_percent: float,
    min_text_height_px: int,
    *,
    text_color: tuple[int, int, int] | None = None,
    color_image_bgr: np.ndarray | None = None,
    neighbor_rects: tuple[tuple[int, int, int, int], ...] = (),
    contrast_override: float | None = None,
) -> dict:
    min_contrast = normalize_ocr_min_contrast(min_contrast)
    min_confidence_percent = normalize_ocr_min_confidence_percent(
        min_confidence_percent
    )
    min_text_height_px = normalize_ocr_min_text_height_px(
        min_text_height_px
    )
    confidence_percent = confidence * 100.0
    text_height_px = round(rect[3] * gray.shape[0])
    contrast = (
        measure_ocr_box_contrast(
            gray,
            rect,
            text_color=text_color,
            color_image_bgr=color_image_bgr,
            neighbor_rects=neighbor_rects,
        )
        if contrast_override is None
        else max(0.0, min(255.0, float(contrast_override)))
    )
    confidence_passed = confidence_percent > min_confidence_percent
    height_passed = text_height_px > min_text_height_px
    contrast_passed = contrast > min_contrast
    return {
        "confidence_percent": confidence_percent,
        "min_confidence_percent": min_confidence_percent,
        "confidence_passed": confidence_passed,
        "text_height_px": text_height_px,
        "min_text_height_px": min_text_height_px,
        "height_passed": height_passed,
        "contrast": contrast,
        "min_contrast": min_contrast,
        "contrast_passed": contrast_passed,
        "thresholds_passed": (
            confidence_passed and height_passed and contrast_passed
        ),
        "rejection_reason": (
            None
            if confidence_passed and height_passed and contrast_passed
            else "confidence_not_above_threshold"
            if not confidence_passed
            else "text_height_not_above_threshold"
            if not height_passed
            else "contrast_not_above_threshold"
        ),
    }
