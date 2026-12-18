import unittest

import numpy as np

from manual_video_trans.image_similarity import (
    DEFAULT_COLOR_DELTA_PERCENT,
    DEFAULT_MAX_TOTAL_DIFFERENCE_PERCENT,
    ImageSimilaritySettings,
    compare_images,
    load_image_similarity_settings,
)


class FakeSettings:
    def __init__(self, values=None):
        self.values = values or {}

    def value(self, key, default=None):
        return self.values.get(key, default)


class ImageSimilarityTests(unittest.TestCase):
    def test_fresh_settings_use_new_defaults(self):
        settings = load_image_similarity_settings(FakeSettings())

        self.assertEqual(
            settings.color_delta_percent,
            DEFAULT_COLOR_DELTA_PERCENT,
        )
        self.assertEqual(
            settings.max_total_difference_percent,
            DEFAULT_MAX_TOTAL_DIFFERENCE_PERCENT,
        )

    def test_legacy_settings_are_converted_without_tightening_total_limit(self):
        settings = load_image_similarity_settings(
            FakeSettings(
                {
                    "reference_pixel_delta": 12,
                    "reference_agreement_percent": 99.5,
                }
            )
        )

        self.assertAlmostEqual(settings.color_delta_percent, 12 / 255 * 100)
        self.assertEqual(settings.max_total_difference_percent, 0.5)

    def test_color_threshold_is_strict_and_uses_max_bgr_channel_delta(self):
        reference = np.zeros((10, 10, 3), dtype=np.uint8)
        at_threshold = reference.copy()
        at_threshold[0, 0] = (12, 0, 0)
        above_threshold = reference.copy()
        above_threshold[0, 0] = (0, 13, 0)

        settings = ImageSimilaritySettings(
            max_single_component_percent=100,
            max_total_difference_percent=100,
        )
        equal_result = compare_images(reference, at_threshold, settings=settings)
        different_result = compare_images(
            reference,
            above_threshold,
            settings=settings,
        )

        self.assertEqual(equal_result.changed_pixel_count, 0)
        self.assertEqual(different_result.changed_pixel_count, 1)

    def test_noise_cutoff_uses_full_frame_area_not_valid_region(self):
        reference = np.zeros((30, 20, 3), dtype=np.uint8)
        current = reference.copy()
        current[0:10, 0:10, 0] = 20
        current[12:23, 0:10, 0] = 20
        valid = np.zeros((30, 20), dtype=bool)
        valid[:, :12] = True

        settings = ImageSimilaritySettings(
            color_delta_percent=0,
            noise_component_frame_percent=1.0,
            max_single_component_percent=100,
            max_total_difference_percent=100,
        )
        result = compare_images(
            reference,
            current,
            valid_mask=valid,
            frame_area_pixels=10_000,
            settings=settings,
            include_regions=True,
        )

        self.assertEqual(result.changed_pixel_count, 110)
        self.assertAlmostEqual(result.changed_pixel_ratio, 110 / 360)
        self.assertEqual(len(result.changed_components), 1)
        self.assertEqual(result.changed_components[0].area_pixels, 110)
        self.assertAlmostEqual(
            result.changed_components[0].area_percent,
            110 / 360 * 100,
        )

    def test_ratio_area_can_use_full_frame_with_a_masked_comparison_region(self):
        reference = np.zeros((30, 20, 3), dtype=np.uint8)
        current = reference.copy()
        current[0:10, 0:10, 0] = 20
        valid = np.zeros((30, 20), dtype=bool)
        valid[:, :12] = True
        settings = ImageSimilaritySettings(
            color_delta_percent=0,
            noise_component_frame_percent=0,
            max_single_component_percent=100,
            max_total_difference_percent=100,
        )

        result = compare_images(
            reference,
            current,
            valid_mask=valid,
            frame_area_pixels=600,
            settings=settings,
            include_regions=True,
            ratio_area_pixels=600,
        )

        self.assertEqual(result.changed_pixel_count, 100)
        self.assertAlmostEqual(result.changed_pixel_ratio, 100 / 600)
        self.assertAlmostEqual(result.largest_component_ratio, 100 / 600)
        self.assertAlmostEqual(
            result.changed_components[0].area_percent,
            100 / 600 * 100,
        )

    def test_noise_filter_keeps_small_components_when_threshold_is_fractional(self):
        reference = np.zeros((8, 8, 3), dtype=np.uint8)
        current = reference.copy()
        current[2, 2, 0] = 40

        settings = ImageSimilaritySettings(
            color_delta_percent=0,
            noise_component_frame_percent=0.5,
            max_single_component_percent=100,
            max_total_difference_percent=100,
        )
        result = compare_images(
            reference,
            current,
            frame_area_pixels=100,
            settings=settings,
        )

        self.assertEqual(result.changed_pixel_count, 1)

    def test_comparison_can_return_retained_component_regions(self):
        reference = np.zeros((12, 16, 3), dtype=np.uint8)
        current = reference.copy()
        current[3:6, 5:9, 0] = 40
        settings = ImageSimilaritySettings(
            color_delta_percent=0,
            noise_component_frame_percent=0,
            max_single_component_percent=100,
            max_total_difference_percent=100,
        )

        result = compare_images(
            reference,
            current,
            settings=settings,
            include_regions=True,
        )

        self.assertEqual(result.changed_regions, ((5, 3, 4, 3),))
        self.assertEqual(len(result.changed_contours), 1)
        self.assertEqual(len(result.changed_components), 1)
        self.assertEqual(result.changed_components[0].area_pixels, 12)
        self.assertEqual(result.changed_components[0].area_percent, 6.25)
        contour = set(result.changed_contours[0])
        self.assertIn((5, 3), contour)
        self.assertIn((8, 5), contour)

    def test_component_returns_minimum_and_maximum_pixel_difference(self):
        reference = np.zeros((6, 8, 3), dtype=np.uint8)
        current = reference.copy()
        current[2, 2:5, 0] = (13, 20, 40)
        settings = ImageSimilaritySettings(
            noise_component_frame_percent=0,
            max_single_component_percent=100,
            max_total_difference_percent=100,
        )

        result = compare_images(
            reference,
            current,
            settings=settings,
            include_regions=True,
        )

        self.assertEqual(len(result.changed_components), 1)
        self.assertEqual(
            result.changed_components[0].min_pixel_difference,
            13,
        )
        self.assertEqual(
            result.changed_components[0].max_pixel_difference,
            40,
        )
        self.assertAlmostEqual(
            result.changed_components[0].min_pixel_difference_percent,
            13 / 255 * 100,
        )
        self.assertAlmostEqual(
            result.changed_components[0].max_pixel_difference_percent,
            40 / 255 * 100,
        )

    def test_display_extrema_and_percentile_can_be_skipped(self):
        reference = np.zeros((6, 8, 3), dtype=np.uint8)
        current = reference.copy()
        current[2, 2:5, 0] = (13, 20, 40)
        settings = ImageSimilaritySettings(
            noise_component_frame_percent=0,
            max_single_component_percent=100,
            max_total_difference_percent=100,
        )

        result = compare_images(
            reference,
            current,
            settings=settings,
            include_regions=True,
            include_pixel_difference_extrema=False,
            include_percentile_95=False,
        )

        self.assertTrue(result.is_same)
        self.assertEqual(result.changed_pixel_count, 3)
        self.assertEqual(len(result.changed_contours), 1)
        self.assertEqual(result.percentile_95, 0.0)
        self.assertEqual(
            result.changed_components[0].min_pixel_difference,
            0,
        )
        self.assertEqual(
            result.changed_components[0].max_pixel_difference,
            0,
        )

    def test_single_component_and_total_area_limits_are_both_applied(self):
        reference = np.zeros((100, 100, 3), dtype=np.uint8)
        one_large_block = reference.copy()
        one_large_block[0:2, 0:2, 0] = 20
        many_small_blocks = reference.copy()
        for y, x in ((0, 0), (0, 10), (0, 20), (0, 30)):
            many_small_blocks[y, x, 0] = 20

        settings = ImageSimilaritySettings(
            color_delta_percent=0,
            noise_component_frame_percent=0,
            max_single_component_percent=0.03,
            max_total_difference_percent=0.05,
        )
        large_result = compare_images(reference, one_large_block, settings=settings)
        total_result = compare_images(
            reference,
            many_small_blocks,
            settings=settings,
        )

        self.assertFalse(large_result.is_same)
        self.assertTrue(total_result.is_same)

        stricter_total = ImageSimilaritySettings(
            color_delta_percent=0,
            noise_component_frame_percent=0,
            max_single_component_percent=0.1,
            max_total_difference_percent=0.03,
        )
        total_result = compare_images(
            reference,
            many_small_blocks,
            settings=stricter_total,
        )
        self.assertFalse(total_result.is_same)

    def test_area_ratios_use_only_the_valid_comparison_region(self):
        reference = np.zeros((10, 10, 3), dtype=np.uint8)
        current = reference.copy()
        current[0, :2, 0] = 30
        valid = np.zeros((10, 10), dtype=bool)
        valid[:, :5] = True
        settings = ImageSimilaritySettings(
            color_delta_percent=0,
            noise_component_frame_percent=0,
            max_single_component_percent=5,
            max_total_difference_percent=5,
        )

        result = compare_images(
            reference,
            current,
            valid_mask=valid,
            settings=settings,
        )

        self.assertEqual(result.changed_pixel_count, 2)
        self.assertAlmostEqual(result.changed_pixel_ratio, 2 / 50)
        self.assertAlmostEqual(result.largest_component_ratio, 2 / 50)


if __name__ == "__main__":
    unittest.main()
