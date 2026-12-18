from dataclasses import asdict
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from manual_video_trans.background_repair import (
    GLYPH_MASK,
    _build_overlay_mask,
)
from manual_video_trans.models import OverlayBox, TranslationSegment
from manual_video_trans.ocr_filters import (
    DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS,
    DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
    DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
    evaluate_ocr_quality,
    load_ocr_min_confidence_percent,
    nearest_palette_color_distances,
    normalize_ocr_excluded_strings,
    normalize_ocr_foreground_cluster_radius,
    normalize_ocr_foreground_difference,
    normalize_ocr_mask_growth_difference,
    sample_ocr_background_patch_colors,
    sample_ocr_background_single_points,
)
from manual_video_trans.ocr_removal import (
    TextRemovalScanTask,
    _adaptive_uniform_grid_points,
    _expanded_ocr_rect,
    _foreground_from_local_samples,
    _grow_mask_from_seed,
    _mask_contours_for_frame,
    _boxes_from_ocr,
)


class OcrFilterTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.frame[40:49, 40:52] = 255
        self.frame[42:47, 43:45] = 0
        self.frame[42:47, 48:50] = 0
        self.points = np.array(
            [[40, 40], [52, 40], [52, 49], [40, 49]],
            dtype=np.float32,
        )

    def detect(
        self,
        frame=None,
        points=None,
        confidence=0.9,
        score=True,
        min_contrast=42.0,
        min_confidence_percent=50.0,
        min_text_height_px=8,
        text="TEST",
        exclude_arabic_digits=True,
        exclude_single_character=True,
        excluded_strings=None,
    ):
        item = [self.points if points is None else points, text]
        if score:
            item.append(confidence)
        return _boxes_from_ocr(
            self.frame if frame is None else frame,
            [item],
            [],
            0.0,
            1.0,
            min_contrast=min_contrast,
            min_confidence_percent=min_confidence_percent,
            min_text_height_px=min_text_height_px,
            exclude_arabic_digits=exclude_arabic_digits,
            exclude_single_character=exclude_single_character,
            excluded_strings=excluded_strings,
        )

    def test_all_three_thresholds_must_pass(self):
        self.assertEqual(len(self.detect()), 1)

        self.assertEqual(len(self.detect(confidence=0.5)), 0)
        self.assertEqual(len(self.detect(confidence=0.49)), 0)
        self.assertEqual(len(self.detect(frame=np.zeros_like(self.frame))), 0)
        self.assertEqual(len(self.detect(min_contrast=255.0)), 0)

        short_points = np.array(
            [[40, 40], [52, 40], [52, 48], [40, 48]],
            dtype=np.float32,
        )
        short_frame = self.frame.copy()
        short_frame[48, 40:52] = 0
        self.assertEqual(
            len(self.detect(frame=short_frame, points=short_points)),
            0,
        )
        self.assertEqual(len(self.detect(score=False)), 0)

    def test_ocr_box_expansion_is_symmetric_and_relative_to_box_height(self):
        self.assertEqual(
            _expanded_ocr_rect((20, 30, 40, 50), 10.0, 100, 100),
            (18, 28, 42, 52),
        )
        self.assertEqual(
            _expanded_ocr_rect((20, 30, 40, 50), 0.0, 100, 100),
            (20, 30, 40, 50),
        )
        self.assertEqual(
            _expanded_ocr_rect((20, 30, 40, 50), 0.1, 100, 100),
            (19, 29, 41, 51),
        )

    def test_patch_sampling_starts_at_box_edge_and_skips_neighbor_outward(self):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        rect = (30, 50, 60, 70)
        trace = {}
        samples = sample_ocr_background_patch_colors(
            frame,
            rect,
            neighbor_rects=((30, 20, 60, 50),),
            trace=trace,
        )

        self.assertEqual(samples.shape, (32, 3))
        self.assertGreater(trace["radius_used"], 32)
        for sx0, sy0, sx1, sy1 in trace["sample_patch_rects"]:
            self.assertFalse(
                sx0 < rect[2]
                and sx1 > rect[0]
                and sy0 < rect[3]
                and sy1 > rect[1]
            )
            self.assertFalse(
                sx0 < 60
                and sx1 > 30
                and sy0 < 50
                and sy1 > 20
            )

        nearby_trace = {}
        nearby_samples = sample_ocr_background_patch_colors(
            frame,
            rect,
            neighbor_rects=((30, 20, 60, 50),),
            trace=nearby_trace,
        )
        self.assertEqual(len(nearby_samples), 32)
        self.assertEqual(nearby_trace["sample_count"], 32)

        two_neighbors_trace = {}
        two_neighbors = sample_ocr_background_patch_colors(
            frame,
            rect,
            neighbor_rects=(
                (30, 20, 60, 50),
                (30, 10, 60, 20),
            ),
            trace=two_neighbors_trace,
        )
        self.assertEqual(len(two_neighbors), 24)
        self.assertTrue(
            all(
                not (
                    sx0 < 60
                    and sx1 > 30
                    and sy0 < 20
                    and sy1 > 10
                )
                for sx0, sy0, sx1, sy1
                in two_neighbors_trace["sample_patch_rects"]
            )
        )

        adjacent_trace = {}
        sample_ocr_background_patch_colors(
            frame,
            rect,
            trace=adjacent_trace,
        )
        self.assertTrue(
            any(
                sy1 == rect[1] and sy0 == rect[1] - 5
                for _sx0, sy0, _sx1, sy1
                in adjacent_trace["sample_patch_rects"]
            )
        )

    def test_single_point_sampling_is_uniform_and_avoids_neighbor_boxes(self):
        frame = np.zeros((120, 140, 3), dtype=np.uint8)
        rect = (40, 45, 90, 70)
        neighbor = (40, 20, 90, 45)
        trace = {}

        samples = sample_ocr_background_single_points(
            frame,
            rect,
            neighbor_rects=(neighbor,),
            trace=trace,
        )

        self.assertEqual(len(samples), 500)
        self.assertGreaterEqual(len(samples), 50)
        self.assertEqual(trace["requested_sample_count"], 500)
        self.assertTrue(trace["sampling_sufficient"])
        self.assertGreater(trace["unique_sample_point_count"], 100)
        self.assertTrue(
            all(
                not (
                    rect[0] <= x < rect[2]
                    and rect[1] <= y < rect[3]
                )
                and not (
                    neighbor[0] <= x < neighbor[2]
                    and neighbor[1] <= y < neighbor[3]
                )
                for x, y in trace["sample_points"]
            )
        )
        self.assertTrue(any(y < neighbor[1] for _x, y in trace["sample_points"]))

        tiny_trace = {}
        tiny_samples = sample_ocr_background_single_points(
            frame,
            (70, 80, 71, 81),
            trace=tiny_trace,
        )
        self.assertEqual(len(tiny_samples), 500)
        self.assertEqual(tiny_trace["unique_sample_point_count"], 4)
        self.assertFalse(tiny_trace["sampling_sufficient"])

    def test_background_mean_requires_fifty_samples_and_is_channel_average(self):
        frame = np.full((20, 20, 3), (20, 30, 40), dtype=np.uint8)
        frame[5:15, 5:15] = 255
        frame[8:12, 8:12] = (20, 30, 40)

        def return_samples(_image, _rect, *, trace, **_kwargs):
            trace["sample_points"] = [(1, 10)] * 50
            return np.vstack(
                [
                    np.tile([[10, 20, 30]], (25, 1)),
                    np.tile([[30, 40, 50]], (25, 1)),
                ]
            ).astype(np.float32)

        with patch(
            "manual_video_trans.ocr_removal.sample_ocr_background_single_points",
            side_effect=return_samples,
        ):
            (
                mask,
                _distances,
                contrast,
                count,
                background,
                text_color,
                _mask_rect,
                contrast_sample_count,
                text_color_sample_count,
            ) = (
                _foreground_from_local_samples(
                    frame,
                    (2, 2, 18, 18),
                    (),
                    42.0,
                )
            )

        self.assertEqual(count, 50)
        self.assertEqual(background, (40, 30, 20))
        self.assertGreater(contrast, 42.0)
        expected_contrast = float(
            np.sqrt(
                np.sum((np.array([255, 255, 255]) - [20, 30, 40]) ** 2)
                / 3.0
            )
        )
        self.assertAlmostEqual(contrast, expected_contrast, places=4)
        self.assertEqual(contrast_sample_count, 16)
        self.assertEqual(text_color_sample_count, 84)
        self.assertTrue(np.any(mask))
        self.assertEqual(text_color, (255, 255, 255))

        points = np.array(
            [[2, 2], [18, 2], [18, 18], [2, 18]],
            dtype=np.float32,
        )
        with patch(
            "manual_video_trans.ocr_removal.sample_ocr_background_single_points",
            side_effect=return_samples,
        ):
            boxes = _boxes_from_ocr(
                frame,
                [[points, "TEXT", 0.9]],
                [],
                0.0,
                1.0,
            )
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].source_fill_color, (40, 30, 20))

        def return_insufficient_samples(_image, _rect, *, trace, **_kwargs):
            trace["sample_points"] = [(1, 10)] * 49
            return np.tile([[10, 20, 30]], (49, 1)).astype(np.float32)

        with patch(
            "manual_video_trans.ocr_removal.sample_ocr_background_single_points",
            side_effect=return_insufficient_samples,
        ):
            (
                mask,
                _distances,
                contrast,
                count,
                background,
                text_color,
                _rect,
                _contrast_sample_count,
                _text_color_sample_count,
            ) = (
                _foreground_from_local_samples(
                    frame,
                    (2, 2, 18, 18),
                    (),
                    42.0,
                )
            )

        self.assertEqual(count, 49)
        self.assertEqual(contrast, 1.0)
        self.assertEqual(background, (30, 20, 10))
        self.assertFalse(np.any(mask))
        self.assertIsNone(text_color)

    def test_foreground_difference_threshold_is_normalized_and_applied(self):
        self.assertEqual(normalize_ocr_foreground_difference(-2), 0.0)
        self.assertEqual(normalize_ocr_foreground_difference(400), 255.0)
        self.assertEqual(
            normalize_ocr_mask_growth_difference(
                "bad",
                DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
            ),
            DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
        )
        self.assertEqual(
            normalize_ocr_mask_growth_difference(-2, 80.0),
            0.0,
        )
        self.assertEqual(
            normalize_ocr_mask_growth_difference(400, 80.0),
            255.0,
        )
        self.assertEqual(DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE, 80.0)
        frame = np.full((80, 100, 3), 100, dtype=np.uint8)
        rect = (20, 25, 80, 50)
        frame[32:43, 35:65] = (180, 180, 180)
        low_mask, *_ = _foreground_from_local_samples(
            frame,
            rect,
            (),
            42.0,
        )
        high_mask, *_ = _foreground_from_local_samples(
            frame,
            rect,
            (),
            120.0,
        )
        self.assertGreater(np.count_nonzero(low_mask), 0)
        self.assertEqual(np.count_nonzero(high_mask), 0)

    def test_foreground_cluster_radius_controls_color_grouping(self):
        self.assertEqual(
            normalize_ocr_foreground_cluster_radius("invalid"),
            DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS,
        )
        frame = np.full((90, 120, 3), 100, dtype=np.uint8)
        rect = (15, 15, 105, 75)
        frame[35:45, 40:50] = (0, 0, 255)
        frame[35:45, 50:60] = (0, 0, 195)

        (
            _narrow_mask,
            *_rest,
            narrow_text_color,
            _narrow_rect,
            _narrow_contrast_count,
            _narrow_text_count,
        ) = (
            _foreground_from_local_samples(
                frame,
                rect,
                (),
                42.0,
                20.0,
            )
        )
        (
            _wide_mask,
            *_rest,
            wide_text_color,
            _wide_rect,
            _wide_contrast_count,
            _wide_text_count,
        ) = (
            _foreground_from_local_samples(
                frame,
                rect,
                (),
                42.0,
                40.0,
            )
        )

        self.assertIn(narrow_text_color, ((255, 0, 0), (195, 0, 0)))
        self.assertEqual(wide_text_color, (225, 0, 0))

    def test_uniform_grid_densifies_until_region_has_fifty_hits(self):
        region = np.zeros((40, 40), dtype=bool)
        region[15:25, 15:25] = True

        sampled_y, sampled_x = _adaptive_uniform_grid_points(region)

        self.assertGreaterEqual(len(sampled_y), 50)
        self.assertEqual(len(sampled_y), len(sampled_x))
        self.assertEqual(len(set(zip(sampled_y, sampled_x))), len(sampled_y))

        frame = np.full((150, 150, 3), 100, dtype=np.uint8)
        frame[30:110, 30:110] = (0, 255, 0)
        frame[32:108, 32:108] = 100
        diagnostics = []
        points = np.array(
            [[20, 20], [120, 20], [120, 120], [20, 120]],
            dtype=np.float32,
        )
        _boxes_from_ocr(
            frame,
            [[points, "FRAME", 0.95]],
            [],
            0.0,
            0.0,
            min_contrast=10.0,
            ocr_diagnostics=diagnostics,
        )

        self.assertGreaterEqual(
            diagnostics[0]["text_color_sample_count"],
            50,
        )
        self.assertGreaterEqual(
            diagnostics[0]["contrast_sample_count"],
            50,
        )

    def test_text_like_local_color_cluster_supplies_text_color(self):
        frame = np.full((100, 120, 3), 100, dtype=np.uint8)
        rect = (15, 15, 105, 85)
        frame[25:30, 25:30] = (0, 0, 255)
        frame[45:60, 65:82] = (0, 255, 0)

        (
            mask,
            _distances,
            _contrast,
            count,
            _background,
            text_color,
            mask_rect,
            _contrast_sample_count,
            text_color_sample_count,
        ) = (
            _foreground_from_local_samples(
                frame,
                rect,
                (),
                42.0,
            )
        )

        self.assertGreaterEqual(count, 50)
        self.assertEqual(text_color, (0, 255, 0))
        self.assertGreaterEqual(text_color_sample_count, 50)
        mask_y = 45 - mask_rect[1]
        mask_x = 65 - mask_rect[0]
        self.assertGreater(
            np.count_nonzero(mask[mask_y:mask_y + 15, mask_x:mask_x + 17]),
            0,
        )

    def test_text_layout_beats_a_larger_background_color_band(self):
        frame = np.full((90, 140, 3), 100, dtype=np.uint8)
        expanded_rect = (16, 20, 114, 60)
        text_rect = (20, 24, 110, 56)
        glyph_color = (240, 240, 240)
        band_color = (145, 145, 185)
        for glyph_x in (25, 40, 55, 70, 85):
            frame[26:42, glyph_x:glyph_x + 7] = glyph_color
        frame[44:56, 20:110] = band_color
        self.assertGreater(
            np.count_nonzero(
                np.all(frame == band_color, axis=2)
            ),
            np.count_nonzero(
                np.all(frame == glyph_color, axis=2)
            ),
        )

        def return_samples(_image, _rect, *, trace, **_kwargs):
            trace["unique_sample_point_count"] = 50
            return np.full((50, 3), 100, dtype=np.float32)

        with patch(
            "manual_video_trans.ocr_removal.sample_ocr_background_single_points",
            side_effect=return_samples,
        ):
            mask, *_rest, mask_rect, _, _ = _foreground_from_local_samples(
                frame,
                expanded_rect,
                (),
                40.0,
                40.0,
                0.0,
                0.0,
                layout_rect=text_rect,
                expected_text="ABCDE",
            )

        self.assertEqual(mask_rect, expanded_rect)
        local_band = (
            slice(44 - mask_rect[1], 56 - mask_rect[1]),
            slice(20 - mask_rect[0], 110 - mask_rect[0]),
        )
        self.assertFalse(np.any(mask[local_band]))
        for glyph_x in (25, 40, 55, 70, 85):
            local_glyph = (
                slice(26 - mask_rect[1], 42 - mask_rect[1]),
                slice(glyph_x - mask_rect[0], glyph_x + 7 - mask_rect[0]),
            )
            self.assertTrue(np.all(mask[local_glyph] == 255))

    def test_mask_growth_stays_inside_expanded_box_and_measures_background(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        rect = (40, 30, 60, 50)
        frame[35:45, 45:73] = 255
        frame[38:42, 48:68] = 0

        def return_samples(_image, _rect, *, trace, **_kwargs):
            trace["unique_sample_point_count"] = 50
            return np.zeros((50, 3), dtype=np.float32)

        with patch(
            "manual_video_trans.ocr_removal.sample_ocr_background_single_points",
            side_effect=return_samples,
        ):
            (
                mask,
                _distances,
                contrast,
                _,
                _,
                text_color,
                mask_rect,
                contrast_sample_count,
                _text_color_sample_count,
            ) = (
                _foreground_from_local_samples(
                    frame,
                    rect,
                    (),
                    42.0,
                )
            )

        self.assertEqual(mask_rect, rect)
        ys, xs = np.nonzero(mask)
        global_xs = xs + mask_rect[0]
        global_ys = ys + mask_rect[1]
        self.assertGreaterEqual(int(global_xs.min()), rect[0])
        self.assertLessEqual(int(global_xs.max()) + 1, rect[2])
        self.assertGreaterEqual(int(global_ys.min()), rect[1])
        self.assertLessEqual(int(global_ys.max()) + 1, rect[3])
        self.assertEqual(text_color, (255, 255, 255))
        self.assertAlmostEqual(contrast, 255.0, places=5)
        self.assertEqual(contrast_sample_count, 48)

    def test_mask_growth_keeps_connected_antialiased_edge_ring(self):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        rect = (30, 30, 50, 50)
        frame[35:45, 35:45] = 180
        frame[36:44, 36:44] = 255

        def return_samples(_image, _rect, *, trace, **_kwargs):
            trace["unique_sample_point_count"] = 50
            return np.zeros((50, 3), dtype=np.float32)

        with patch(
            "manual_video_trans.ocr_removal.sample_ocr_background_single_points",
            side_effect=return_samples,
        ):
            mask, _distances, _, _, _, _, mask_rect, _, _ = (
                _foreground_from_local_samples(
                    frame,
                    rect,
                    (),
                    42.0,
                )
            )

        mask_y = 35 - mask_rect[1]
        mask_x = 35 - mask_rect[0]
        self.assertTrue(np.all(mask[mask_y:mask_y + 10, mask_x:mask_x + 10]))

    def test_mask_growth_does_not_depend_on_estimated_background_color(self):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        rect = (30, 30, 40, 40)
        frame[29:41, 29:41] = 180
        frame[30:40, 30:40] = 255

        def return_samples(color):
            def sample(_image, _rect, *, trace, **_kwargs):
                trace["unique_sample_point_count"] = 50
                return np.full((50, 3), color, dtype=np.float32)

            return sample

        masks = []
        for estimated_background in (0, 180):
            with patch(
                "manual_video_trans.ocr_removal.sample_ocr_background_single_points",
                side_effect=return_samples(estimated_background),
            ):
                mask, *_rest, mask_rect, _, _ = (
                    _foreground_from_local_samples(
                        frame,
                        rect,
                        (),
                        42.0,
                    )
                )
            masks.append((mask, mask_rect))

        np.testing.assert_array_equal(masks[0][0], masks[1][0])
        self.assertEqual(masks[0][1], rect)
        self.assertTrue(np.all(masks[0][0]))

    def test_mask_growth_stops_at_either_configured_color_difference(self):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        rect = (30, 30, 40, 40)
        frame[29:41, 29:41] = 180
        frame[30:40, 30:40] = 255

        def return_samples(_image, _rect, *, trace, **_kwargs):
            trace["unique_sample_point_count"] = 50
            return np.zeros((50, 3), dtype=np.float32)

        for adjacent_limit, text_limit in ((50.0, 80.0), (80.0, 50.0)):
            with patch(
                "manual_video_trans.ocr_removal.sample_ocr_background_single_points",
                side_effect=return_samples,
            ):
                mask, *_rest, mask_rect, _, _ = (
                    _foreground_from_local_samples(
                        frame,
                        rect,
                        (),
                        42.0,
                        growth_adjacent_difference=adjacent_limit,
                        growth_text_difference=text_limit,
                    )
                )

            seed_y = rect[1] - mask_rect[1]
            seed_x = rect[0] - mask_rect[0]
            self.assertTrue(np.all(mask[seed_y:seed_y + 10, seed_x:seed_x + 10]))
            self.assertFalse(
                np.any(mask[seed_y - 1:seed_y, seed_x - 1:seed_x + 11])
            )

    def test_short_grown_mask_is_rejected_without_refining_expanded_box(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        cases = (
            (
                [[20, 30], [80, 30], [80, 50], [20, 50]],
                (20, 30, 80, 50),
                (slice(8, 12), slice(10, 39)),
            ),
            (
                [[30, 20], [50, 20], [50, 80], [30, 80]],
                (30, 20, 50, 80),
                (slice(10, 39), slice(8, 12)),
            ),
        )

        for points, expanded_rect, short_slice in cases:
            with self.subTest(expanded_rect=expanded_rect):
                def short_mask_result(
                    _frame,
                    rect,
                    *_args,
                    **_kwargs,
                ):
                    self.assertEqual(rect, expanded_rect)
                    x0, y0, x1, y1 = rect
                    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                    mask[short_slice] = 255
                    return (
                        mask,
                        np.zeros(mask.shape, dtype=np.float32),
                        200.0,
                        500,
                        (0, 0, 0),
                        (255, 255, 255),
                        rect,
                        100,
                        100,
                    )

                diagnostics = []
                with patch(
                    "manual_video_trans.ocr_removal."
                    "_foreground_from_local_samples",
                    side_effect=short_mask_result,
                ):
                    boxes = _boxes_from_ocr(
                        frame,
                        [
                            [
                                np.asarray(points, dtype=np.float32),
                                "TEST",
                                0.95,
                            ]
                        ],
                        [],
                        0.0,
                        1.0,
                        min_contrast=0.0,
                        min_text_height_px=1,
                        box_expansion_percent=0.0,
                        ocr_diagnostics=diagnostics,
                    )

                self.assertEqual(boxes, [])
                diagnostic = diagnostics[0]
                x0, y0, _x1, _y1 = expanded_rect
                expected_mask_rect = [
                    x0 + short_slice[1].start,
                    y0 + short_slice[0].start,
                    x0 + short_slice[1].stop,
                    y0 + short_slice[0].stop,
                ]
                self.assertEqual(
                    diagnostic["pixel_rect"],
                    expected_mask_rect,
                )
                self.assertIsNone(diagnostic["contrast"])
                self.assertFalse(diagnostic["thresholds_passed"])
                self.assertTrue(diagnostic["mask_too_short"])
                self.assertFalse(diagnostic["accepted"])
                self.assertEqual(
                    diagnostic["rejection_reason"],
                    "扩散后的字符 Mask 长度不足扩大框的一半",
                )

    def test_mask_growth_accepts_a_match_with_any_real_adjacent_pixel(self):
        seed = np.zeros((5, 5), dtype=bool)
        seed[2, 1] = True
        seed[1, 2] = True
        colors = np.zeros((5, 5, 3), dtype=np.float32)
        colors[2, 1] = 255
        colors[2, 2] = 230
        text_distances = np.full((5, 5), 1_000_000, dtype=np.float32)
        text_distances[2, 2] = 0

        grown = _grow_mask_from_seed(
            seed,
            colors,
            text_distances,
            adjacent_limit=30.0,
            text_limit=255.0,
        )

        self.assertTrue(grown[2, 2])

    def test_mask_growth_routes_around_blocked_pixel_and_rejoins(self):
        seed = np.zeros((7, 7), dtype=bool)
        seed[3, 1] = True
        colors = np.zeros((7, 7, 3), dtype=np.float32)
        text_distances = np.full((7, 7), 1_000_000, dtype=np.float32)
        route = (
            (3, 1),
            (3, 2),
            (2, 3),
            (1, 4),
            (2, 5),
            (3, 5),
            (4, 3),
            (5, 4),
            (4, 5),
        )
        for y, x in route:
            colors[y, x] = 255
            text_distances[y, x] = 0

        grown = _grow_mask_from_seed(
            seed,
            colors,
            text_distances,
            adjacent_limit=20.0,
            text_limit=20.0,
        )

        self.assertTrue(grown[2, 3])
        self.assertTrue(grown[4, 3])
        self.assertTrue(grown[3, 5])
        self.assertFalse(grown[3, 3])

    def test_saved_mask_contours_preserve_every_cleaned_pixel(self):
        y, x = np.indices((64, 80))
        left = 8 + np.abs(y - 32) // 4
        right = 72 - np.abs(y - 32) // 5
        mask = (
            ((y >= 4) & (y < 60) & (x >= left) & (x < right)) * 255
        ).astype(np.uint8)
        mask[20:44, 30:46] = 0

        cleaned, contours = _mask_contours_for_frame(
            mask,
            (0, 0, 80, 64),
            80,
            64,
            minimum_component_area=1,
        )
        restored = _build_overlay_mask(
            np.zeros((64, 80, 3), dtype=np.uint8),
            0,
            0,
            80,
            64,
            GLYPH_MASK,
            saved_contours=contours,
        )

        np.testing.assert_array_equal(cleaned, mask)
        np.testing.assert_array_equal(restored, cleaned)

    def test_short_mask_contours_survive_model_round_trip(self):
        mask = np.zeros((30, 40), dtype=np.uint8)
        mask[3, 4] = 255
        mask[10, 10:20] = 255
        mask[15:22, 25:33] = 255

        cleaned, contours = _mask_contours_for_frame(
            mask,
            (0, 0, 40, 30),
            40,
            30,
            minimum_component_area=1,
        )
        box = OverlayBox(
            0.0,
            0.0,
            1.0,
            1.0,
            source_mask_contours=contours,
        )
        restored_box = OverlayBox.from_dict(asdict(box))
        restored = _build_overlay_mask(
            np.zeros((30, 40, 3), dtype=np.uint8),
            0,
            0,
            40,
            30,
            GLYPH_MASK,
            saved_contours=restored_box.source_mask_contours,
        )

        self.assertTrue(
            any(contour.get("pixel_values") for contour in contours)
        )
        np.testing.assert_array_equal(cleaned, mask)
        np.testing.assert_array_equal(restored, cleaned)

    def test_rectangular_sample_is_used_when_square_patch_is_blocked(self):
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        trace = {}

        samples = sample_ocr_background_patch_colors(
            frame,
            (20, 20, 30, 30),
            neighbor_rects=((24, 15, 27, 19),),
            trace=trace,
        )

        self.assertGreater(len(samples), 0)
        self.assertTrue(
            any(
                (sx1 - sx0) * (sy1 - sy0) == 5
                and (sx1 - sx0) != (sy1 - sy0)
                for sx0, sy0, sx1, sy1 in trace["sample_patch_rects"]
            )
        )

    def test_high_color_difference_is_foreground_without_edge_reversal(self):
        frame = np.full((100, 100, 3), 255, dtype=np.uint8)
        frame[40:60, 30:60] = (0, 255, 0)
        frame[45:55, 40:50] = 255
        points = np.array(
            [[30, 40], [60, 40], [60, 60], [30, 60]],
            dtype=np.float32,
        )
        diagnostics = []

        boxes = self.detect(
            frame=frame,
            points=points,
            min_contrast=42.0,
        )

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].source_rect, (0.3, 0.4, 0.3, 0.2))
        self.assertTrue(boxes[0].source_mask_contours)
        self.assertEqual(boxes[0].text_color, (0, 255, 0))

    def test_no_difference_and_insufficient_samples_have_distinct_scores(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        points = np.array(
            [[20, 20], [40, 20], [40, 40], [20, 40]],
            dtype=np.float32,
        )
        diagnostics = []
        boxes = _boxes_from_ocr(
            frame,
            [[points, "TEST", 0.9]],
            [],
            0.0,
            1.0,
            ocr_diagnostics=diagnostics,
            include_difference_contours=True,
        )
        self.assertEqual(boxes, [])
        self.assertIsNone(diagnostics[0]["contrast"])
        self.assertFalse(diagnostics[0]["mask_available"])
        self.assertFalse(diagnostics[0]["contrast_passed"])
        self.assertEqual(diagnostics[0]["pixel_rect"], [18, 18, 42, 42])
        self.assertTrue(diagnostics[0]["sampling_sufficient"])
        self.assertEqual(
            diagnostics[0]["color_difference_contours"],
            [],
        )

        neighbors = (
            (0, 0, 100, 20),
            (0, 40, 100, 100),
            (0, 20, 20, 40),
            (40, 20, 100, 40),
        )
        (
            mask,
            _distances,
            contrast,
            sample_count,
            background,
            text_color,
            _mask_rect,
            _contrast_sample_count,
            _text_color_sample_count,
        ) = (
            _foreground_from_local_samples(
                frame,
                (20, 20, 40, 40),
                neighbors,
                42.0,
            )
        )
        self.assertEqual(sample_count, 0)
        self.assertEqual(contrast, 1.0)
        self.assertIsNone(background)
        self.assertIsNone(text_color)
        self.assertFalse(np.any(mask))

    def test_detection_without_character_mask_cannot_become_track_box(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        points = np.array(
            [[20, 20], [40, 20], [40, 40], [20, 40]],
            dtype=np.float32,
        )
        diagnostics = []

        with patch(
            "manual_video_trans.ocr_removal._passes_ocr_thresholds",
            return_value=True,
        ):
            boxes = _boxes_from_ocr(
                frame,
                [[points, "TEST", 0.9]],
                [],
                0.0,
                1.0,
                min_contrast=0.0,
                min_text_height_px=1,
                ocr_diagnostics=diagnostics,
            )

        self.assertEqual(boxes, [])
        self.assertFalse(diagnostics[0]["mask_available"])
        self.assertFalse(diagnostics[0]["thresholds_passed"])
        self.assertFalse(diagnostics[0]["accepted"])
        self.assertEqual(
            diagnostics[0]["rejection_reason"],
            "字符 Mask 不可用，无法生成最终轨迹框",
        )

    def test_palette_distances_match_rgb_euclidean_reference(self):
        pixels = np.arange(60 * 80 * 3, dtype=np.uint8).reshape(60, 80, 3)
        palette = np.array(
            [[0, 0, 0], [64, 128, 192], [255, 255, 255]],
            dtype=np.float32,
        )

        actual = nearest_palette_color_distances(pixels, palette)
        delta = pixels.astype(np.float32)[:, :, np.newaxis, :] - palette
        expected = np.min(np.linalg.norm(delta, axis=3), axis=2)

        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-5)

    def test_ocr_diagnostics_capture_candidate_quality_without_changing_filter(self):
        diagnostics = []
        item = [self.points, "TEST", 0.9]

        boxes = _boxes_from_ocr(
            self.frame,
            [item],
            [],
            0.0,
            1.0,
            ocr_diagnostics=diagnostics,
            include_difference_contours=True,
        )

        self.assertEqual(len(boxes), 1)
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0]["text"], "TEST")
        self.assertAlmostEqual(diagnostics[0]["confidence_percent"], 90.0)
        self.assertEqual(diagnostics[0]["pixel_rect"], [40, 40, 52, 49])
        self.assertEqual(diagnostics[0]["pixel_width"], 12)
        self.assertEqual(diagnostics[0]["pixel_height"], 9)
        self.assertEqual(diagnostics[0]["text_height_px"], 9)
        self.assertEqual(diagnostics[0]["contrast"], 255.0)
        self.assertEqual(diagnostics[0]["background_color"], [0, 0, 0])
        self.assertTrue(diagnostics[0]["accepted"])
        self.assertIsNone(diagnostics[0]["rejection_reason"])
        self.assertGreater(
            len(diagnostics[0]["color_difference_contours"]),
            0,
        )

    def test_removal_box_uses_confident_word_alignment_to_trim_horizontal_padding(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[40:49, 45:70] = 255
        frame[42:47, 53:60] = 0
        raw_box = np.array(
            [[30, 40], [80, 40], [80, 49], [30, 49]],
            dtype=np.float32,
        )
        char_boxes = [
            [[45, 40], [51, 40], [51, 49], [45, 49]],
            [[51, 40], [57, 40], [57, 49], [51, 49]],
            [[57, 40], [63, 40], [63, 49], [57, 49]],
            [[63, 40], [70, 40], [70, 49], [63, 49]],
        ]
        item = [
            raw_box,
            "TEST",
            0.9,
            char_boxes,
            ["T", "E", "S", "T"],
            [0.95, 0.94, 0.93, 0.92],
        ]
        diagnostics = []

        boxes = _boxes_from_ocr(
            frame,
            [item],
            [
                {
                    "x": 30 / 100,
                    "y": 40 / 100,
                    "width": 15 / 100,
                    "height": 9 / 100,
                }
            ],
            0.0,
            1.0,
            min_contrast=10.0,
            min_text_height_px=8,
            box_expansion_percent=0.0,
            ocr_diagnostics=diagnostics,
        )

        self.assertEqual(len(boxes), 1)
        self.assertTrue(diagnostics[0]["mask_available"])
        self.assertEqual(diagnostics[0]["raw_pixel_rect"], [30, 40, 80, 49])
        self.assertEqual(diagnostics[0]["pixel_rect"], [45, 40, 70, 49])
        self.assertTrue(boxes[0].source_mask_contours)

    def test_removal_box_trims_vertical_padding_from_word_alignment(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[45:55, 45:70] = 255
        frame[47:53, 53:60] = 0
        raw_box = np.array(
            [[30, 30], [80, 30], [80, 70], [30, 70]],
            dtype=np.float32,
        )
        char_boxes = [
            [[45, 45], [51, 45], [51, 55], [45, 55]],
            [[51, 45], [57, 45], [57, 55], [51, 55]],
            [[57, 45], [63, 45], [63, 55], [57, 55]],
            [[63, 45], [70, 45], [70, 55], [63, 55]],
        ]
        item = [
            raw_box,
            "TEST",
            0.9,
            char_boxes,
            ["T", "E", "S", "T"],
            [0.95, 0.94, 0.93, 0.92],
        ]
        diagnostics = []

        boxes = _boxes_from_ocr(
            frame,
            [item],
            [],
            0.0,
            1.0,
            min_contrast=10.0,
            min_text_height_px=8,
            box_expansion_percent=0.0,
            ocr_diagnostics=diagnostics,
        )

        self.assertEqual(len(boxes), 1)
        self.assertTrue(diagnostics[0]["mask_available"])
        self.assertEqual(diagnostics[0]["raw_pixel_rect"], [30, 30, 80, 70])
        self.assertEqual(diagnostics[0]["pixel_rect"], [45, 45, 70, 55])
        self.assertTrue(boxes[0].source_mask_contours)

    def test_removal_box_expands_to_connected_glyph_pixels_outside_detector_box(self):
        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        frame[25:35, 20:30] = 255
        frame[28:32, 23:27] = 0
        frame[29:32, 19] = 235
        raw_box = np.array(
            [[20, 20], [40, 20], [40, 40], [20, 40]],
            dtype=np.float32,
        )
        diagnostics = []

        boxes = _boxes_from_ocr(
            frame,
            [[raw_box, "TEST", 0.9]],
            [],
            0.0,
            1.0,
            min_contrast=10.0,
            min_text_height_px=8,
            box_expansion_percent=5.0,
            ocr_diagnostics=diagnostics,
        )

        self.assertEqual(len(boxes), 1)
        self.assertTrue(diagnostics[0]["mask_available"])
        self.assertTrue(diagnostics[0]["edge_pixels_expanded"])
        self.assertEqual(diagnostics[0]["pixel_rect"], [19, 25, 30, 35])
        self.assertEqual(boxes[0].source_rect, (0.19, 0.3125, 0.11, 0.125))

    def test_removal_box_keeps_detector_bounds_when_word_alignment_is_uncertain(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[40:49, 45:70] = 255
        frame[42:47, 53:60] = 0
        raw_box = np.array(
            [[30, 40], [80, 40], [80, 49], [30, 49]],
            dtype=np.float32,
        )
        char_boxes = [
            [[45, 40], [51, 40], [51, 49], [45, 49]],
            [[51, 40], [57, 40], [57, 49], [51, 49]],
            [[57, 40], [63, 40], [63, 49], [57, 49]],
            [[63, 40], [70, 40], [70, 49], [63, 49]],
        ]
        item = [
            raw_box,
            "TEST",
            0.9,
            char_boxes,
            ["T", "E", "S", "T"],
            [0.95, 0.94, 0.2, 0.92],
        ]
        diagnostics = []

        boxes = _boxes_from_ocr(
            frame,
            [item],
            [],
            0.0,
            1.0,
            min_contrast=10.0,
            min_text_height_px=8,
            box_expansion_percent=0.0,
            ocr_diagnostics=diagnostics,
        )

        self.assertEqual(len(boxes), 1)
        self.assertTrue(diagnostics[0]["mask_available"])
        self.assertEqual(diagnostics[0]["pixel_rect"], [45, 40, 70, 49])
        self.assertEqual(boxes[0].source_rect, (0.45, 0.4, 0.25, 0.09))

    def test_unmatched_low_confidence_suffix_does_not_extend_box(self):
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        frame[40:50, 40:68] = 255
        frame[43:47, 48:59] = 0
        raw_box = np.array(
            [[30, 35], [85, 35], [85, 55], [30, 55]],
            dtype=np.float32,
        )
        char_boxes = [
            [[40, 40], [46, 40], [46, 50], [40, 50]],
            [[46, 40], [52, 40], [52, 50], [46, 50]],
            [[52, 40], [58, 40], [58, 50], [52, 50]],
            [[58, 40], [68, 40], [68, 50], [58, 50]],
            [[75, 40], [84, 40], [84, 50], [75, 50]],
        ]
        item = [
            raw_box,
            "TESTX",
            0.9,
            char_boxes,
            ["T", "E", "S", "T", "X"],
            [0.95, 0.95, 0.95, 0.95, 0.6],
        ]
        diagnostics = []

        boxes = _boxes_from_ocr(
            frame,
            [item],
            [],
            0.0,
            1.0,
            min_contrast=10.0,
            min_text_height_px=8,
            box_expansion_percent=0.0,
            ocr_diagnostics=diagnostics,
        )

        self.assertEqual(len(boxes), 1)
        self.assertTrue(diagnostics[0]["mask_available"])
        self.assertEqual(diagnostics[0]["text"], "TESTX")
        self.assertEqual(diagnostics[0]["pixel_rect"], [40, 40, 68, 50])

    def test_tall_middle_line_is_clipped_between_neighbor_text_rows(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[18:28, 10:40] = 255
        frame[45:55, 10:70] = 255
        frame[72:82, 10:40] = 255
        frame[21:25, 20:26] = 0
        frame[47:53, 35:45] = 0
        frame[75:79, 20:26] = 0
        candidates = []
        for text, rect, text_rect in (
            ("TOP", (10, 15, 50, 32), (10, 18, 40, 28)),
            ("MIDDLE", (10, 18, 70, 62), (10, 19, 70, 61)),
            ("END", (10, 68, 40, 86), (10, 72, 40, 82)),
        ):
            x0, y0, x1, y1 = rect
            text_x0, text_y0, text_x1, text_y1 = text_rect
            char_width = (text_x1 - text_x0) / len(text)
            char_boxes = [
                [
                    [text_x0 + index * char_width, text_y0],
                    [text_x0 + (index + 1) * char_width, text_y0],
                    [text_x0 + (index + 1) * char_width, text_y1],
                    [text_x0 + index * char_width, text_y1],
                ]
                for index in range(len(text))
            ]
            candidates.append(
                [
                    np.array(
                        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                        dtype=np.float32,
                    ),
                    text,
                    0.95,
                    char_boxes,
                    list(text),
                    [0.95] * len(text),
                ]
            )
        diagnostics = []

        boxes = _boxes_from_ocr(
            frame,
            candidates,
            [],
            0.0,
            1.0,
            min_contrast=10.0,
            min_text_height_px=8,
            ocr_diagnostics=diagnostics,
        )

        self.assertEqual(len(boxes), 3)
        self.assertTrue(
            all("expanded_pixel_rect" in item for item in diagnostics)
        )
        self.assertTrue(
            all(not item["line_bounds_clipped"] for item in diagnostics)
        )

    def test_removal_box_keeps_visible_glyphs_outside_recognized_word_bounds(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[40:49, 45:63] = 255
        frame[40:49, 70:77] = 255
        frame[42:47, 51:57] = 0
        frame[42:47, 72:75] = 0
        raw_box = np.array(
            [[30, 40], [80, 40], [80, 49], [30, 49]],
            dtype=np.float32,
        )
        char_boxes = [
            [[45, 40], [51, 40], [51, 49], [45, 49]],
            [[51, 40], [57, 40], [57, 49], [51, 49]],
            [[57, 40], [63, 40], [63, 49], [57, 49]],
        ]
        item = [
            raw_box,
            "HOW",
            0.9,
            char_boxes,
            ["H", "O", "W"],
            [0.95, 0.94, 0.93],
        ]
        diagnostics = []

        boxes = _boxes_from_ocr(
            frame,
            [item],
            [],
            0.0,
            1.0,
            min_contrast=10.0,
            min_text_height_px=8,
            ocr_diagnostics=diagnostics,
        )

        self.assertEqual(len(boxes), 1)
        self.assertTrue(diagnostics[0]["mask_available"])
        self.assertEqual(diagnostics[0]["pixel_rect"], [45, 40, 77, 49])

    def test_color_contrast_accounts_for_saturated_text(self):
        gray = np.full((30, 30), 100, dtype=np.uint8)
        color = np.full((30, 30, 3), 100, dtype=np.uint8)
        color[10:20, 10:20] = (0, 0, 255)

        quality = evaluate_ocr_quality(
            gray,
            (10 / 30, 10 / 30, 10 / 30, 10 / 30),
            0.9,
            42.0,
            50.0,
            8,
            text_color=(255, 0, 0),
            color_image_bgr=color,
        )

        expected = np.linalg.norm(
            np.array((255, 0, 0), dtype=np.float32)
            - np.array((100, 100, 100), dtype=np.float32)
        ) / np.sqrt(3.0)
        self.assertAlmostEqual(quality["contrast"], float(expected), places=5)
        self.assertTrue(quality["contrast_passed"])

    def test_color_contrast_takes_median_of_pixel_distances(self):
        gray = np.full((30, 30), 128, dtype=np.uint8)
        color = np.zeros((30, 30, 3), dtype=np.uint8)
        color[10:20, 10:20] = (128, 128, 128)
        color[7, 7:22] = (255, 255, 255)
        color[22, 7:22] = (255, 255, 255)

        quality = evaluate_ocr_quality(
            gray,
            (10 / 30, 10 / 30, 10 / 30, 10 / 30),
            0.9,
            42.0,
            50.0,
            8,
            text_color=(255, 255, 255),
            color_image_bgr=color,
        )

        self.assertAlmostEqual(quality["contrast"], 127.5, places=5)
        self.assertTrue(quality["contrast_passed"])

    def test_contrast_border_does_not_reach_adjacent_text_rows(self):
        gray = np.zeros((60, 230), dtype=np.uint8)
        color = np.zeros((60, 230, 3), dtype=np.uint8)
        color[25:35, 80:140] = (255, 255, 255)
        color[16:19, 10:210] = (255, 255, 255)
        color[41:44, 10:210] = (255, 255, 255)

        quality = evaluate_ocr_quality(
            gray,
            (10 / 230, 20 / 60, 200 / 230, 20 / 60),
            0.9,
            42.0,
            50.0,
            8,
            text_color=(255, 255, 255),
            color_image_bgr=color,
            neighbor_rects=((10, 16, 210, 19), (10, 41, 210, 44)),
        )

        self.assertAlmostEqual(quality["contrast"], 255.0, places=5)
        self.assertTrue(quality["contrast_passed"])

    def test_contrast_sampling_expands_until_enough_pixels_are_found(self):
        gray = np.zeros((30, 30), dtype=np.uint8)
        color = np.zeros((30, 30, 3), dtype=np.uint8)
        rect = (10, 10, 12, 12)
        ring_values = (0, 55, 105, 155)
        for radius, value in enumerate(ring_values, start=3):
            color[10 - radius, 10:12] = value
            color[12 + radius - 1, 10:12] = value
            color[10:12, 10 - radius] = value
            color[10:12, 12 + radius - 1] = value

        quality = evaluate_ocr_quality(
            gray,
            (10 / 30, 10 / 30, 2 / 30, 2 / 30),
            0.9,
            42.0,
            50.0,
            1,
            text_color=(255, 255, 255),
            color_image_bgr=color,
        )

        self.assertAlmostEqual(quality["contrast"], 175.0, places=5)
        self.assertTrue(quality["contrast_passed"])

    def test_contrast_sampling_excludes_neighboring_ocr_boxes(self):
        gray = np.zeros((100, 230), dtype=np.uint8)
        color = np.zeros((100, 230, 3), dtype=np.uint8)
        color[35:65, 80:140] = (255, 255, 255)
        color[17:20, 10:210] = (255, 255, 255)
        color[80:83, 10:210] = (255, 255, 255)
        neighbors = ((10, 17, 210, 20), (10, 80, 210, 83))

        quality = evaluate_ocr_quality(
            gray,
            (10 / 230, 20 / 100, 200 / 230, 60 / 100),
            0.9,
            42.0,
            50.0,
            8,
            text_color=(255, 255, 255),
            color_image_bgr=color,
            neighbor_rects=neighbors,
        )

        self.assertAlmostEqual(quality["contrast"], 255.0, places=5)
        self.assertTrue(quality["contrast_passed"])

    def test_ocr_diagnostics_can_be_skipped_without_changing_detection(self):
        item = [self.points, "TEST", 0.9]

        boxes = _boxes_from_ocr(
            self.frame,
            [item],
            [],
            0.0,
            1.0,
            ocr_diagnostics=None,
        )

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].source_text, "TEST")

    def test_rejected_candidates_keep_all_three_metrics_for_preview(self):
        diagnostics = []
        item = [self.points, "TEST", 0.4]

        boxes = _boxes_from_ocr(
            self.frame,
            [item],
            [],
            0.0,
            1.0,
            min_contrast=42.0,
            min_confidence_percent=50.0,
            min_text_height_px=12,
            ocr_diagnostics=diagnostics,
        )

        self.assertEqual(boxes, [])
        self.assertEqual(len(diagnostics), 1)
        diagnostic = diagnostics[0]
        self.assertEqual(diagnostic["contrast"], 255.0)
        self.assertEqual(diagnostic["confidence_percent"], 40.0)
        self.assertEqual(diagnostic["text_height_px"], 9)
        self.assertTrue(diagnostic["contrast_passed"])
        self.assertFalse(diagnostic["confidence_passed"])
        self.assertFalse(diagnostic["height_passed"])
        self.assertFalse(diagnostic["thresholds_passed"])

    def test_small_center_text_passes_without_area_or_corner_rule(self):
        self.assertLess((12 * 9) / (100 * 100), 0.02)
        self.assertEqual(len(self.detect()), 1)

    def test_numeric_and_single_character_filters_are_configurable(self):
        self.assertEqual(len(self.detect(text="123")), 0)
        self.assertEqual(
            len(self.detect(text="123", exclude_arabic_digits=False)),
            1,
        )
        self.assertEqual(len(self.detect(text="A")), 0)
        self.assertEqual(
            len(self.detect(text="A", exclude_single_character=False)),
            1,
        )

    def test_numeric_filter_ignores_punctuation_and_whitespace(self):
        for text in ("3.5", "3,5", "3 5", "٣٫٥", "١٢٣"):
            with self.subTest(text=text):
                self.assertEqual(len(self.detect(text=text)), 0)
        self.assertEqual(len(self.detect(text="MODEL 3.5")), 1)

    def test_excluded_strings_match_case_sensitively(self):
        self.assertEqual(
            len(self.detect(text="Brand", excluded_strings=["Brand"])),
            0,
        )
        self.assertEqual(
            len(self.detect(text="brand", excluded_strings=["Brand"])),
            1,
        )

    def test_excluded_string_normalization_preserves_case(self):
        self.assertEqual(
            normalize_ocr_excluded_strings(
                [" Logo ", "logo", "", " Logo ", None]
            ),
            ["Logo", "logo"],
        )

    def test_confidence_setting_uses_percent_and_migrates_old_value(self):
        class Settings:
            def __init__(self, values):
                self.values = values

            def value(self, key, default=None):
                return self.values.get(key, default)

        self.assertEqual(
            load_ocr_min_confidence_percent(
                Settings({"removal_ocr_min_confidence": 0.5})
            ),
            50.0,
        )
        self.assertEqual(
            load_ocr_min_confidence_percent(
                Settings(
                    {
                        "removal_ocr_min_confidence": 0.5,
                        "removal_ocr_min_confidence_percent": 72.5,
                    }
                )
            ),
            72.5,
        )

    def test_checkpoint_is_not_resumed_with_different_thresholds(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0.0, end=10.0)
            original = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
            )
            original.segments[0].overlays.append(
                OverlayBox(0.2, 0.2, 0.2, 0.1, source_text="TEXT")
            )
            original._save_checkpoint(3.0)

            previous_manual = OverlayBox(
                0.4,
                0.4,
                0.1,
                0.1,
                source_text="MANUAL",
                manual_overlay=True,
            )
            previous_segment = TranslationSegment(
                start=0.0,
                end=10.0,
                overlays=[
                    OverlayBox(
                        0.2,
                        0.2,
                        0.2,
                        0.1,
                        source_text="OLD",
                    ),
                    previous_manual,
                ],
            )
            changed = TextRemovalScanTask(
                str(video),
                [previous_segment],
                str(checkpoint),
                ocr_min_confidence_percent=70.0,
            )
            changed._load_checkpoint(None)

            self.assertEqual(changed._resume_time, 0.0)
            self.assertEqual(changed.segments[0].overlays, [previous_manual])

    def test_checkpoint_is_not_resumed_with_different_exclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0.0, end=10.0)
            original = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                excluded_strings=["Brand"],
            )
            original._save_checkpoint(3.0)
            changed = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                excluded_strings=["brand"],
            )

            changed._load_checkpoint(None)

            self.assertEqual(changed._resume_time, 0.0)

    def test_fresh_scan_clears_old_ocr_boxes_but_keeps_manual_boxes(self):
        automatic = OverlayBox(0.2, 0.2, 0.2, 0.1, source_text="OLD")
        manual = OverlayBox(
            0.4,
            0.4,
            0.1,
            0.1,
            source_text="MANUAL",
            manual_overlay=True,
        )
        segment = TranslationSegment(
            start=0.0,
            end=10.0,
            overlays=[automatic, manual],
        )
        task = TextRemovalScanTask("", [segment], "missing-checkpoint")

        task._load_checkpoint(None)

        self.assertEqual(task.segments[0].overlays, [manual])


if __name__ == "__main__":
    unittest.main()
