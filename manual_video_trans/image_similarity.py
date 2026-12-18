from dataclasses import dataclass

import cv2
import numpy as np


DEFAULT_COLOR_DELTA_PERCENT = 12 / 255 * 100
DEFAULT_NOISE_COMPONENT_FRAME_PERCENT = 9 / (1920 * 1080) * 100
DEFAULT_MAX_SINGLE_COMPONENT_PERCENT = 0.1
DEFAULT_MAX_TOTAL_DIFFERENCE_PERCENT = 0.1


@dataclass(frozen=True)
class ImageSimilaritySettings:
    color_delta_percent: float = DEFAULT_COLOR_DELTA_PERCENT
    noise_component_frame_percent: float = (
        DEFAULT_NOISE_COMPONENT_FRAME_PERCENT
    )
    max_single_component_percent: float = (
        DEFAULT_MAX_SINGLE_COMPONENT_PERCENT
    )
    max_total_difference_percent: float = (
        DEFAULT_MAX_TOTAL_DIFFERENCE_PERCENT
    )

    @property
    def color_delta(self) -> int:
        return round(255 * self.color_delta_percent / 100)


@dataclass(frozen=True)
class ChangedImageComponent:
    contour: tuple[tuple[int, int], ...]
    area_pixels: int
    area_percent: float
    min_pixel_difference: int = 0
    max_pixel_difference: int = 0
    min_pixel_difference_percent: float = 0.0
    max_pixel_difference_percent: float = 0.0


@dataclass(frozen=True)
class ImageSimilarityResult:
    is_same: bool
    changed_pixel_count: int
    changed_pixel_ratio: float
    largest_component_ratio: float
    total_difference_ratio: float
    percentile_95: float
    changed_regions: tuple[tuple[int, int, int, int], ...] = ()
    changed_contours: tuple[tuple[tuple[int, int], ...], ...] = ()
    changed_components: tuple[ChangedImageComponent, ...] = ()


def settings_from_legacy_thresholds(
    agreement_percent: float,
    pixel_delta: int,
) -> ImageSimilaritySettings:
    return ImageSimilaritySettings(
        color_delta_percent=max(0.0, min(100.0, pixel_delta / 255 * 100)),
        max_single_component_percent=DEFAULT_MAX_SINGLE_COMPONENT_PERCENT,
        max_total_difference_percent=max(
            0.0,
            min(100.0, 100.0 - agreement_percent),
        ),
    )


def normalize_percent(value: object, fallback: float) -> float:
    try:
        percent = float(value)
    except (TypeError, ValueError, OverflowError):
        percent = fallback
    if not np.isfinite(percent):
        percent = fallback
    return max(0.0, min(100.0, percent))


def load_image_similarity_settings(settings) -> ImageSimilaritySettings:
    legacy_delta = settings.value("reference_pixel_delta", None)
    try:
        legacy_delta_percent = (
            DEFAULT_COLOR_DELTA_PERCENT
            if legacy_delta is None
            else float(legacy_delta) / 255 * 100
        )
    except (TypeError, ValueError, OverflowError):
        legacy_delta_percent = DEFAULT_COLOR_DELTA_PERCENT

    legacy_agreement = settings.value("reference_agreement_percent", None)
    if legacy_agreement is None:
        legacy_total_limit = DEFAULT_MAX_TOTAL_DIFFERENCE_PERCENT
    else:
        try:
            legacy_total_limit = 100.0 - float(legacy_agreement)
        except (TypeError, ValueError, OverflowError):
            legacy_total_limit = DEFAULT_MAX_TOTAL_DIFFERENCE_PERCENT
    legacy_total_limit = normalize_percent(
        legacy_total_limit,
        DEFAULT_MAX_TOTAL_DIFFERENCE_PERCENT,
    )

    return ImageSimilaritySettings(
        color_delta_percent=normalize_percent(
            settings.value("image_similarity_color_delta_percent", None),
            legacy_delta_percent,
        ),
        noise_component_frame_percent=normalize_percent(
            settings.value(
                "image_similarity_noise_component_frame_percent",
                None,
            ),
            DEFAULT_NOISE_COMPONENT_FRAME_PERCENT,
        ),
        max_single_component_percent=normalize_percent(
            settings.value(
                "image_similarity_max_single_component_percent",
                None,
            ),
            DEFAULT_MAX_SINGLE_COMPONENT_PERCENT,
        ),
        max_total_difference_percent=normalize_percent(
            settings.value(
                "image_similarity_max_total_difference_percent",
                None,
            ),
            legacy_total_limit,
        ),
    )


def compare_images(
    reference_bgr: np.ndarray,
    current_bgr: np.ndarray,
    valid_mask: np.ndarray | None = None,
    frame_area_pixels: int | None = None,
    settings: ImageSimilaritySettings | None = None,
    include_regions: bool = False,
    ratio_area_pixels: int | None = None,
    include_pixel_difference_extrema: bool = True,
    include_percentile_95: bool = True,
) -> ImageSimilarityResult:
    if (
        reference_bgr.shape != current_bgr.shape
        or reference_bgr.ndim != 3
        or reference_bgr.shape[2] != 3
    ):
        return ImageSimilarityResult(
            False,
            0,
            1.0,
            1.0,
            1.0,
            255.0,
        )

    settings = settings or ImageSimilaritySettings()
    height, width = current_bgr.shape[:2]
    if valid_mask is None:
        valid = np.ones((height, width), dtype=bool)
    else:
        if valid_mask.ndim != 2 or valid_mask.shape != (height, width):
            return ImageSimilarityResult(
                False,
                0,
                1.0,
                1.0,
                1.0,
                255.0,
            )
        valid = valid_mask.astype(bool, copy=False)
    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        return ImageSimilarityResult(True, 0, 0.0, 0.0, 0.0, 0.0)

    ratio_area = max(
        1,
        int(ratio_area_pixels or valid_count),
    )
    frame_area = max(
        1,
        int(frame_area_pixels or width * height),
    )
    noise_area_limit = (
        frame_area * settings.noise_component_frame_percent / 100
    )
    channel_difference = np.max(
        cv2.absdiff(reference_bgr, current_bgr),
        axis=2,
    )
    mismatch = (
        (channel_difference > settings.color_delta)
        & valid
    ).astype(np.uint8)

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mismatch,
        connectivity=8,
    )
    retained_labels = stats[:, cv2.CC_STAT_AREA] > noise_area_limit
    retained_labels[0] = False
    retained_mismatch = retained_labels[labels]
    component_areas = stats[retained_labels, cv2.CC_STAT_AREA]

    changed_pixel_count = int(np.count_nonzero(retained_mismatch))
    changed_ratio = changed_pixel_count / ratio_area
    largest_component_ratio = (
        int(np.max(component_areas, initial=0)) / ratio_area
    )
    total_difference_ratio = changed_ratio
    if include_percentile_95:
        retained_differences = channel_difference[
            valid & ~((mismatch > 0) & ~retained_mismatch)
        ]
        percentile_95 = (
            float(np.percentile(retained_differences, 95))
            if retained_differences.size
            else 0.0
        )
    else:
        percentile_95 = 0.0
    is_same = (
        largest_component_ratio
        <= settings.max_single_component_percent / 100
        and total_difference_ratio
        <= settings.max_total_difference_percent / 100
    )
    changed_regions = ()
    changed_contours = ()
    changed_components = ()
    if include_regions:
        retained_component_labels = np.flatnonzero(retained_labels)
        changed_regions = tuple(
            (
                int(stats[label, cv2.CC_STAT_LEFT]),
                int(stats[label, cv2.CC_STAT_TOP]),
                int(stats[label, cv2.CC_STAT_WIDTH]),
                int(stats[label, cv2.CC_STAT_HEIGHT]),
            )
            for label in retained_component_labels
        )
        contours, _ = cv2.findContours(
            retained_mismatch.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        components = []
        for contour in contours:
            points = tuple(
                (int(point[0][0]), int(point[0][1]))
                for point in cv2.approxPolyDP(
                    contour,
                    epsilon=0.5,
                    closed=True,
                )
            )
            if not points:
                continue
            label = int(labels[points[0][1], points[0][0]])
            if not retained_labels[label]:
                continue
            area_pixels = int(stats[label, cv2.CC_STAT_AREA])
            left = int(stats[label, cv2.CC_STAT_LEFT])
            top = int(stats[label, cv2.CC_STAT_TOP])
            if include_pixel_difference_extrema:
                component_width = int(stats[label, cv2.CC_STAT_WIDTH])
                component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
                component_slice = np.s_[
                    top:top + component_height,
                    left:left + component_width,
                ]
                component_pixels = labels[component_slice] == label
                component_differences = channel_difference[
                    component_slice
                ][component_pixels]
                min_pixel_difference = int(np.min(component_differences))
                max_pixel_difference = int(np.max(component_differences))
            else:
                min_pixel_difference = 0
                max_pixel_difference = 0
            components.append(
                ChangedImageComponent(
                    contour=points,
                    area_pixels=area_pixels,
                    area_percent=area_pixels / ratio_area * 100,
                    min_pixel_difference=min_pixel_difference,
                    max_pixel_difference=max_pixel_difference,
                    min_pixel_difference_percent=(
                        min_pixel_difference / 255 * 100
                    ),
                    max_pixel_difference_percent=(
                        max_pixel_difference / 255 * 100
                    ),
                )
            )
        changed_components = tuple(components)
        changed_contours = tuple(
            component.contour for component in changed_components
        )
    return ImageSimilarityResult(
        is_same=is_same,
        changed_pixel_count=changed_pixel_count,
        changed_pixel_ratio=changed_ratio,
        largest_component_ratio=largest_component_ratio,
        total_difference_ratio=total_difference_ratio,
        percentile_95=percentile_95,
        changed_regions=changed_regions,
        changed_contours=changed_contours,
        changed_components=changed_components,
    )
