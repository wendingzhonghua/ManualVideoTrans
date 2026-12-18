import unittest
from unittest.mock import patch

import cv2
import numpy as np

from manual_video_trans import background_repair
from manual_video_trans.background_repair import (
    FrameReference,
    GLYPH_MASK,
    LOCAL_REPAIR,
    LOCAL_REPAIR_SOURCE_PAD_PIXELS,
    RECTANGLE_MASK,
    SCENE_FRAME_REPAIR,
    _glyph_component_repair_masks,
    _inpaint_from_local_sources,
    _local_inpaint_domain_mask,
    _comparison_valid_mask,
    overlay_repair_mask,
    repair_frame,
    repair_region_rect,
)
from manual_video_trans.models import OverlayBox


def make_masked_box(
    frame_width,
    frame_height,
    box_rect,
    glyph_rect,
    text,
):
    x0, y0, x1, y1 = box_rect
    gx0, gy0, gx1, gy1 = glyph_rect
    return OverlayBox(
        x0 / frame_width,
        y0 / frame_height,
        (x1 - x0) / frame_width,
        (y1 - y0) / frame_height,
        source_text=text,
        source_mask_contours=[
            {
                "is_hole": False,
                "points": [
                    (gx0 / frame_width, gy0 / frame_height),
                    (gx1 / frame_width, gy0 / frame_height),
                    (gx1 / frame_width, gy1 / frame_height),
                    (gx0 / frame_width, gy1 / frame_height),
                ],
            }
        ],
    )


class SceneFrameFallbackTests(unittest.TestCase):
    def test_saved_contour_mask_raster_is_cached_across_frames(self):
        contours = [
            {
                "is_hole": False,
                "points": [
                    (0.2, 0.2),
                    (0.6, 0.2),
                    (0.6, 0.6),
                    (0.2, 0.6),
                ],
            }
        ]
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        background_repair._cached_saved_contour_mask.cache_clear()
        self.addCleanup(
            background_repair._cached_saved_contour_mask.cache_clear
        )
        original = background_repair.mask_from_saved_contours
        with patch.object(
            background_repair,
            "mask_from_saved_contours",
            wraps=original,
        ) as rasterize:
            first = background_repair._build_overlay_mask(
                frame,
                10,
                10,
                80,
                80,
                GLYPH_MASK,
                saved_contours=contours,
            )
            second = background_repair._build_overlay_mask(
                frame.copy(),
                10,
                10,
                80,
                80,
                GLYPH_MASK,
                saved_contours=contours,
            )

        self.assertIs(first, second)
        self.assertFalse(first.flags.writeable)
        rasterize.assert_called_once()

    def test_expanded_repair_mask_is_cached_for_a_fixed_track(self):
        contours = [
            {
                "is_hole": False,
                "points": [
                    (0.3, 0.3),
                    (0.5, 0.3),
                    (0.5, 0.5),
                    (0.3, 0.5),
                ],
            }
        ]
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        box = OverlayBox(
            0.2,
            0.2,
            0.4,
            0.4,
            source_text="TEST",
            source_mask_contours=contours,
        )
        background_repair._cached_glyph_repair_mask.cache_clear()
        self.addCleanup(
            background_repair._cached_glyph_repair_mask.cache_clear
        )

        first_rect, first = overlay_repair_mask(
            frame,
            box,
            GLYPH_MASK,
            LOCAL_REPAIR,
            expansion_pixels=3,
            protected_overlays=[],
        )
        second_rect, second = overlay_repair_mask(
            frame.copy(),
            box,
            GLYPH_MASK,
            LOCAL_REPAIR,
            expansion_pixels=3,
            protected_overlays=[],
        )

        self.assertEqual(first_rect, second_rect)
        self.assertIs(first, second)
        self.assertFalse(first.flags.writeable)

    def make_frame(self):
        y, x = np.indices((96, 160))
        frame = np.stack(
            (
                80 + x % 40,
                90 + y % 35,
                100 + (x + y) % 30,
            ),
            axis=2,
        ).astype(np.uint8)
        frame[27:40, 30:120] = (20, 20, 230)
        frame[42:55, 30:120] = (20, 220, 20)
        return frame

    def test_glyph_repair_uses_saved_ocr_foreground_contours(self):
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        contours = [
            {
                "is_hole": False,
                "points": [
                    (0.2, 0.2),
                    (0.8, 0.2),
                    (0.8, 0.8),
                    (0.2, 0.8),
                ],
            },
            {
                "is_hole": True,
                "points": [
                    (0.4, 0.4),
                    (0.6, 0.4),
                    (0.6, 0.6),
                    (0.4, 0.6),
                ],
            },
        ]

        mask = background_repair._build_overlay_mask(
            frame,
            0,
            0,
            20,
            20,
            GLYPH_MASK,
            saved_contours=contours,
        )

        self.assertEqual(mask[5, 5], 255)
        self.assertEqual(mask[10, 10], 0)
        self.assertEqual(mask[1, 1], 0)

    def make_nearby_boxes(self):
        return [
            OverlayBox(
                30 / 160,
                27 / 96,
                90 / 160,
                13 / 96,
                source_text="UPPER",
            ),
            OverlayBox(
                30 / 160,
                42 / 96,
                90 / 160,
                13 / 96,
                source_text="LOWER",
            ),
        ]

    def test_no_reference_fallback_matches_local_repair_for_nearby_boxes(self):
        frame = self.make_frame()
        boxes = self.make_nearby_boxes()
        fallback_statuses = []

        local_result = repair_frame(
            frame,
            boxes,
            LOCAL_REPAIR,
            mask_mode=RECTANGLE_MASK,
            expansion_pixels=0,
            context_overlays=boxes,
        )
        fallback_statuses.clear()
        fallback_result = repair_frame(
            frame,
            boxes,
            SCENE_FRAME_REPAIR,
            references={},
            mask_mode=RECTANGLE_MASK,
            expansion_pixels=0,
            context_overlays=boxes,
            status_callback=lambda _box, message: fallback_statuses.append(
                message
            ),
        )

        np.testing.assert_array_equal(fallback_result, local_result)
        self.assertEqual(
            fallback_statuses,
            ["没有可用的前后参考帧，改用单帧邻近修复"] * len(boxes),
        )

    def test_usable_reference_still_takes_precedence_over_fallback(self):
        frame = np.full((60, 80, 3), 100, dtype=np.uint8)
        box = OverlayBox(
            0.25,
            0.25,
            0.25,
            0.2,
            source_text="TEXT",
        )
        reference = FrameReference(
            left=20,
            top=15,
            image=np.full((12, 20, 3), (7, 11, 19), dtype=np.uint8),
            phase="after",
        )
        reported_statuses = []

        with patch.object(
            background_repair,
            "select_suitable_reference",
            return_value=reference,
        ):
            result = repair_frame(
                frame,
                [box],
                SCENE_FRAME_REPAIR,
                references={box.overlay_id: [reference]},
                mask_mode=RECTANGLE_MASK,
                expansion_pixels=0,
                status_callback=lambda _box, message: reported_statuses.append(
                    message
                ),
            )

        np.testing.assert_array_equal(
            result[15:27, 20:40],
            np.full((12, 20, 3), (7, 11, 19), dtype=np.uint8),
        )
        self.assertTrue(np.all((result[14, 20:40] > 7) & (result[14, 20:40] < 100)))
        np.testing.assert_array_equal(result[12, 20:40], frame[12, 20:40])
        self.assertEqual(reported_statuses, ["采用后帧参考修复"])

    def test_scene_reference_does_not_overwrite_another_repair_region(self):
        frame = np.zeros((60, 100, 3), dtype=np.uint8)
        target = make_masked_box(
            100,
            60,
            (10, 15, 30, 35),
            (15, 20, 18, 30),
            "A",
        )
        neighbor = make_masked_box(
            100,
            60,
            (25, 15, 45, 35),
            (30, 20, 33, 30),
            "B",
        )
        reference = FrameReference(
            left=10,
            top=15,
            image=np.full((20, 20, 3), (7, 11, 19), dtype=np.uint8),
            phase="after",
        )

        with patch.object(
            background_repair,
            "select_suitable_reference",
            return_value=reference,
        ):
            result = repair_frame(
                frame,
                [target],
                SCENE_FRAME_REPAIR,
                references={target.overlay_id: [reference]},
                mask_mode=RECTANGLE_MASK,
                expansion_pixels=0,
                context_overlays=[target, neighbor],
            )

        np.testing.assert_array_equal(result[20, 20], (7, 11, 19))
        np.testing.assert_array_equal(result[20, 27], frame[20, 27])

    def test_reference_comparison_excludes_neighbor_glyph_not_its_box(self):
        frame = np.zeros((60, 100, 3), dtype=np.uint8)
        target = make_masked_box(
            100,
            60,
            (10, 15, 30, 35),
            (15, 20, 18, 30),
            "A",
        )
        neighbor = make_masked_box(
            100,
            60,
            (37, 15, 57, 35),
            (37, 20, 40, 30),
            "B",
        )

        valid = _comparison_valid_mask(
            frame.shape,
            [target, neighbor],
            frame.shape[1],
            frame.shape[0],
            0,
            0,
            target.overlay_id,
            GLYPH_MASK,
            0,
            frame,
        )

        self.assertEqual(valid[25, 41], 0)
        self.assertEqual(valid[25, 50], 255)

    def test_local_repair_inpaints_masked_region(self):
        frame = self.make_frame()
        box = self.make_nearby_boxes()[0]

        with patch.object(
            background_repair.cv2,
            "inpaint",
            side_effect=lambda image, *_args: image.copy(),
        ) as inpaint:
            result = repair_frame(
                frame,
                [box],
                LOCAL_REPAIR,
                mask_mode=RECTANGLE_MASK,
                expansion_pixels=0,
            )

        self.assertEqual(result.shape, frame.shape)
        self.assertTrue(inpaint.called)

    def test_glyph_expansion_avoids_neighbor_overlay_glyphs(self):
        frame = np.zeros((50, 70, 3), dtype=np.uint8)
        frame[20:30, 18:20] = 255
        frame[20:30, 22:24] = 255
        target = OverlayBox(
            10 / 70,
            15 / 50,
            10 / 70,
            20 / 50,
            source_text="A",
        )
        neighbor = OverlayBox(
            22 / 70,
            15 / 50,
            10 / 70,
            20 / 50,
            source_text="B",
        )

        rect, unprotected = overlay_repair_mask(
            frame,
            target,
            GLYPH_MASK,
            expansion_pixels=4,
        )
        _, protected = overlay_repair_mask(
            frame,
            target,
            GLYPH_MASK,
            expansion_pixels=4,
            protected_overlays=[target, neighbor],
        )
        x0, y0, _, _ = rect
        neighbor_slice = (
            slice(20 - y0, 30 - y0),
            slice(22 - x0, 24 - x0),
        )
        target_slice = (
            slice(20 - y0, 30 - y0),
            slice(18 - x0, 20 - x0),
        )

        self.assertGreater(
            int(np.count_nonzero(unprotected[neighbor_slice])),
            0,
        )
        self.assertEqual(
            int(np.count_nonzero(protected[neighbor_slice])),
            0,
        )
        self.assertGreater(int(np.count_nonzero(protected[target_slice])), 0)

    def test_glyph_expansion_keeps_same_box_components_separate(self):
        frame = np.zeros((50, 70, 3), dtype=np.uint8)
        frame[20:30, 15:18] = 255
        frame[20:30, 20:23] = 255
        box = OverlayBox(
            10 / 70,
            15 / 50,
            20 / 70,
            20 / 50,
            source_text="AB",
        )
        rect = repair_region_rect(
            box,
            frame.shape[1],
            frame.shape[0],
            LOCAL_REPAIR,
            GLYPH_MASK,
            4,
        )

        components, all_glyphs = _glyph_component_repair_masks(
            frame,
            box,
            rect,
            4,
            [box],
            {},
        )

        self.assertEqual(len(components), 2)
        x0, y0, _, _ = rect
        first_glyph = (
            slice(20 - y0, 30 - y0),
            slice(15 - x0, 18 - x0),
        )
        second_glyph = (
            slice(20 - y0, 30 - y0),
            slice(20 - x0, 23 - x0),
        )
        self.assertGreater(int(np.count_nonzero(all_glyphs[first_glyph])), 0)
        self.assertGreater(int(np.count_nonzero(all_glyphs[second_glyph])), 0)
        self.assertEqual(
            int(np.count_nonzero(components[0][0][second_glyph])),
            0,
        )
        self.assertEqual(
            int(np.count_nonzero(components[1][0][first_glyph])),
            0,
        )
        self.assertGreater(
            int(np.count_nonzero(components[0][0][first_glyph])),
            0,
        )
        self.assertGreater(
            int(np.count_nonzero(components[1][0][second_glyph])),
            0,
        )

    def test_block_repair_excludes_other_regions_beyond_six_pixels(self):
        frame = np.zeros((60, 100, 3), dtype=np.uint8)
        target = make_masked_box(
            100,
            60,
            (10, 15, 30, 35),
            (15, 20, 18, 30),
            "A",
        )
        neighbor = make_masked_box(
            100,
            60,
            (38, 15, 58, 35),
            (40, 20, 43, 30),
            "B",
        )
        inpaint_masks = []
        inpaint_bounds = []
        original_inpaint_runner = (
            background_repair._inpaint_selected_source_domain
        )

        def record_inpaint_bounds(
            image,
            target_mask,
            protected_context,
            source_domain_mask,
            radius,
        ):
            points = np.argwhere(
                (target_mask > 0) | (source_domain_mask == 0)
            )
            inpaint_bounds.append(
                (
                    int(points[:, 1].min()),
                    int(points[:, 0].min()),
                    int(points[:, 1].max()) + 1,
                    int(points[:, 0].max()) + 1,
                )
            )
            return original_inpaint_runner(
                image,
                target_mask,
                protected_context,
                source_domain_mask,
                radius,
            )

        with patch.object(
            background_repair.cv2,
            "inpaint",
            side_effect=lambda image, mask, *_args: (
                inpaint_masks.append(mask.copy()) or image.copy()
            ),
        ), patch.object(
            background_repair,
            "_inpaint_selected_source_domain",
            side_effect=record_inpaint_bounds,
        ):
            repair_frame(
                frame,
                [target, neighbor],
                LOCAL_REPAIR,
                mask_mode=RECTANGLE_MASK,
                expansion_pixels=0,
            )

        self.assertGreaterEqual(len(inpaint_masks), 2)
        self.assertLess(
            np.count_nonzero(inpaint_masks[0]),
            inpaint_masks[0].size,
        )
        roi_left = max(0, 10 - LOCAL_REPAIR_SOURCE_PAD_PIXELS)
        self.assertLessEqual(roi_left + inpaint_bounds[0][2], 37)

    def test_glyph_repair_uses_box_background_and_excludes_neighbor_mask(self):
        frame = np.zeros((60, 100, 3), dtype=np.uint8)
        target = make_masked_box(
            100,
            60,
            (10, 15, 30, 35),
            (15, 20, 18, 30),
            "A",
        )
        neighbor = make_masked_box(
            100,
            60,
            (37, 15, 57, 35),
            (37, 20, 40, 30),
            "B",
        )
        inpaint_masks = []
        inpaint_bounds = []
        original_inpaint_runner = (
            background_repair._inpaint_selected_source_domain
        )

        def record_inpaint_bounds(
            image,
            target_mask,
            protected_context,
            source_domain_mask,
            radius,
        ):
            points = np.argwhere(
                (target_mask > 0) | (source_domain_mask == 0)
            )
            inpaint_bounds.append(
                (
                    int(points[:, 1].min()),
                    int(points[:, 0].min()),
                    int(points[:, 1].max()) + 1,
                    int(points[:, 0].max()) + 1,
                )
            )
            return original_inpaint_runner(
                image,
                target_mask,
                protected_context,
                source_domain_mask,
                radius,
            )

        with patch.object(
            background_repair.cv2,
            "inpaint",
            side_effect=lambda image, mask, *_args: (
                inpaint_masks.append(mask.copy()) or image.copy()
            ),
        ), patch.object(
            background_repair,
            "_inpaint_selected_source_domain",
            side_effect=record_inpaint_bounds,
        ):
            repair_frame(
                frame,
                [target, neighbor],
                LOCAL_REPAIR,
                mask_mode=GLYPH_MASK,
                expansion_pixels=0,
            )

        self.assertGreaterEqual(len(inpaint_masks), 2)
        first_mask = inpaint_masks[0]
        self.assertGreater(np.count_nonzero(first_mask), 0)
        self.assertLess(
            np.count_nonzero(first_mask),
            first_mask.size * 2 // 3,
        )
        roi_left = max(0, 10 - LOCAL_REPAIR_SOURCE_PAD_PIXELS)
        self.assertLessEqual(roi_left + inpaint_bounds[0][2], 37)

    def test_inpaint_uses_nearest_adequate_band_and_blocks_far_pixels(self):
        target = np.zeros((40, 40), dtype=np.uint8)
        target[15:25, 15:25] = 255
        protected = np.zeros_like(target)
        protected[14, 20] = 255

        domain = _local_inpaint_domain_mask(
            target,
            protected,
        )

        self.assertIsNotNone(domain)
        self.assertEqual(domain[20, 20], 255)
        self.assertEqual(domain[14, 16], 0)
        self.assertEqual(domain[14, 20], 255)
        self.assertEqual(domain[12, 20], 255)

    def test_inpaint_source_band_expands_until_enough_nearby_pixels_exist(self):
        target = np.zeros((24, 24), dtype=np.uint8)
        target[12, 12] = 255
        protected = np.zeros_like(target)
        protected[11:14, 11:14] = 255
        protected[12, 12] = 0
        image = np.full((24, 24, 3), 90, dtype=np.uint8)
        captured_masks = []

        with patch.object(
            background_repair.cv2,
            "inpaint",
            side_effect=lambda source, mask, *_args: (
                captured_masks.append(mask.copy()) or source.copy()
            ),
        ):
            repaired = _inpaint_from_local_sources(
                image,
                target,
                protected,
                radius=2,
            )

        self.assertIsNotNone(repaired)
        self.assertEqual(len(captured_masks), 1)
        domain = captured_masks[0]
        self.assertEqual(domain.shape, (9, 9))
        self.assertEqual(domain[4, 4], 255)
        self.assertEqual(domain[4, 3], 255)
        self.assertEqual(domain[4, 6], 0)
        self.assertEqual(np.count_nonzero(domain), 9)

    def test_inpaint_expands_to_full_frame_when_local_sources_are_blocked(self):
        frame = np.full((40, 40, 3), (30, 60, 90), dtype=np.uint8)
        frame[14:20, 14:20] = (245, 245, 245)
        frame[0:2, 0:2] = (240, 240, 10)
        local_image = frame[8:24, 8:24]
        local_target = np.zeros((16, 16), dtype=np.uint8)
        local_target[6:12, 6:12] = 255
        local_protected = np.full((16, 16), 255, dtype=np.uint8)

        repaired = _inpaint_from_local_sources(
            local_image,
            local_target,
            local_protected,
            radius=3,
            fallback_frame=frame,
            fallback_origin=(8, 8),
            fallback_protected_context=np.zeros((40, 40), dtype=np.uint8),
        )

        self.assertIsNotNone(repaired)
        self.assertEqual(repaired.shape, local_image.shape)
        np.testing.assert_array_equal(
            repaired[6:12, 6:12],
            np.full((6, 6, 3), (30, 60, 90), dtype=np.uint8),
        )

    def test_inpaint_uses_one_nearby_safe_pixel_before_frame_fallback(self):
        local_image = np.full((9, 9, 3), 90, dtype=np.uint8)
        local_target = np.zeros((9, 9), dtype=np.uint8)
        local_target[4, 4] = 255
        local_protected = np.full((9, 9), 255, dtype=np.uint8)
        local_protected[4, 5] = 0
        fallback_frame = np.full((30, 30, 3), 120, dtype=np.uint8)
        captured_masks = []

        with patch.object(
            background_repair.cv2,
            "inpaint",
            side_effect=lambda source, mask, *_args: (
                captured_masks.append(mask.copy()) or source.copy()
            ),
        ) as inpaint, patch.object(
            background_repair,
            "_nearest_safe_source_domain_mask",
            wraps=background_repair._nearest_safe_source_domain_mask,
        ) as fallback_domain_builder:
            repaired = _inpaint_from_local_sources(
                local_image,
                local_target,
                local_protected,
                radius=2,
                fallback_frame=fallback_frame,
                fallback_origin=(10, 10),
                fallback_protected_context=np.zeros((30, 30), dtype=np.uint8),
            )

        self.assertIsNotNone(repaired)
        inpaint.assert_called_once()
        fallback_domain_builder.assert_not_called()
        self.assertEqual(len(captured_masks), 1)
        self.assertEqual(captured_masks[0].shape, (1, 2))
        self.assertEqual(captured_masks[0][0, 0], 255)
        self.assertEqual(captured_masks[0][0, 1], 0)

    def test_inpaint_does_not_use_target_or_distant_source_colors(self):
        target = np.zeros((64, 64), dtype=np.uint8)
        target[22:42, 22:42] = 255
        protected = np.zeros_like(target)
        first = np.full((64, 64, 3), 80, dtype=np.uint8)
        first[target > 0] = (15, 25, 240)
        second = first.copy()
        second[target > 0] = (240, 25, 15)
        second[4:12, 4:12] = (240, 240, 10)

        repaired_first = _inpaint_from_local_sources(
            first,
            target,
            protected,
            radius=5,
        )
        repaired_second = _inpaint_from_local_sources(
            second,
            target,
            protected,
            radius=5,
        )

        self.assertIsNotNone(repaired_first)
        self.assertIsNotNone(repaired_second)
        np.testing.assert_array_equal(
            repaired_first[target > 0],
            repaired_second[target > 0],
        )

    def test_inpaint_continues_a_smooth_background_gradient(self):
        height, width = 120, 220
        y, x = np.indices((height, width))
        background = np.stack(
            (
                35 + 0.55 * x + 0.18 * y,
                60 + 0.22 * x + 0.48 * y,
                85 + 0.35 * x + 0.27 * y,
            ),
            axis=2,
        )
        background = np.clip(background, 0, 255).astype(np.uint8)
        frame = background.copy()
        target = np.zeros((height, width), dtype=np.uint8)
        cv2.putText(
            frame,
            "WORD",
            (25, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (245, 245, 245),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            target,
            "WORD",
            (25, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            255,
            4,
            cv2.LINE_AA,
        )
        target = cv2.dilate(
            target,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )

        repaired = _inpaint_from_local_sources(
            frame,
            target,
            np.zeros_like(target),
            radius=4,
        )

        self.assertIsNotNone(repaired)
        mean_absolute_error = np.abs(
            repaired[target > 0].astype(np.float32)
            - background[target > 0].astype(np.float32)
        ).mean()
        self.assertLess(float(mean_absolute_error), 2.0)

    def test_local_repair_ignores_mask_and_far_colors_in_both_mask_modes(self):
        frame_height = frame_width = 64
        box = make_masked_box(
            frame_width,
            frame_height,
            (20, 20, 44, 44),
            (26, 26, 34, 38),
            "A",
        )
        base = np.full((frame_height, frame_width, 3), (70, 80, 90), dtype=np.uint8)

        for mask_mode in (RECTANGLE_MASK, GLYPH_MASK):
            rect, repair_mask = overlay_repair_mask(
                base,
                box,
                mask_mode,
                expansion_pixels=2,
            )
            x0, y0, x1, y1 = rect
            global_mask = np.zeros((frame_height, frame_width), dtype=bool)
            global_mask[y0:y1, x0:x1] = repair_mask > 0
            first = base.copy()
            first[global_mask] = (15, 25, 240)
            second = first.copy()
            second[global_mask] = (240, 25, 15)

            repaired_first = repair_frame(
                first,
                [box],
                LOCAL_REPAIR,
                mask_mode=mask_mode,
                expansion_pixels=2,
            )
            repaired_second = repair_frame(
                second,
                [box],
                LOCAL_REPAIR,
                mask_mode=mask_mode,
                expansion_pixels=2,
            )

            mismatch = np.argwhere(
                np.any(repaired_first != repaired_second, axis=2)
                & global_mask
            )
            self.assertEqual(
                len(mismatch),
                0,
                f"{mask_mode}: changed pixels {mismatch.tolist()}",
            )

    def test_reference_noise_cleanup_only_updates_noise_mask(self):
        image = np.full((28, 28, 3), (80, 90, 100), dtype=np.uint8)
        image[14, 14] = (255, 255, 255)
        replacement = np.full((16, 16, 3), (10, 20, 30), dtype=np.uint8)

        with (
            patch.object(
                background_repair,
                "REFERENCE_NOISE_BASE_AREA",
                1000,
            ),
            patch.object(
                background_repair,
                "_inpaint_from_local_sources",
                return_value=replacement,
            ) as inpaint,
        ):
            cleaned = background_repair._reject_candidate_outliers(
                image,
                (6, 6, 22, 22),
                image.shape[1],
                image.shape[0],
            )

        self.assertIsNotNone(cleaned)
        self.assertTrue(inpaint.called)
        noise_mask = inpaint.call_args.args[1] > 0
        self.assertTrue(np.any(noise_mask))
        expected = image.copy()
        roi = expected[6:22, 6:22]
        roi[noise_mask] = replacement[noise_mask]
        np.testing.assert_array_equal(cleaned, expected)

    def test_glyph_mask_uses_known_text_color_on_textured_background(self):
        height, width = 90, 280
        y, x = np.indices((height, width))
        texture = (((x // 4 + y // 3) % 2) * 120 + 60).astype(np.uint8)
        background = np.repeat(texture[:, :, None], 3, axis=2)
        frame = background.copy()
        cv2.putText(
            frame,
            "POWER",
            (14, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (25, 30, 235),
            4,
            cv2.LINE_AA,
        )
        box = OverlayBox(
            8 / width,
            18 / height,
            200 / width,
            55 / height,
            source_text="POWER",
            text_color=(235, 30, 25),
        )
        rect, mask = overlay_repair_mask(
            frame,
            box,
            GLYPH_MASK,
            expansion_pixels=0,
        )
        x0, y0, x1, y1 = rect
        text_pixels = np.max(
            np.abs(frame.astype(np.int16) - background.astype(np.int16)),
            axis=2,
        )[y0:y1, x0:x1] > 12
        selected = mask > 0

        self.assertGreater(float(selected[text_pixels].mean()), 0.8)
        self.assertLess(float(selected[~text_pixels].mean()), 0.01)

    def test_character_repair_removes_antialiased_red_text(self):
        height, width = 90, 280
        y, x = np.indices((height, width))
        texture = (((x // 4 + y // 3) % 2) * 120 + 60).astype(np.uint8)
        background = np.repeat(texture[:, :, None], 3, axis=2)
        frame = background.copy()
        cv2.putText(
            frame,
            "POWER",
            (14, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (25, 30, 235),
            4,
            cv2.LINE_AA,
        )
        box = OverlayBox(
            8 / width,
            18 / height,
            200 / width,
            55 / height,
            source_text="POWER",
            text_color=(235, 30, 25),
        )

        repaired = repair_frame(
            frame,
            [box],
            LOCAL_REPAIR,
            mask_mode=GLYPH_MASK,
            expansion_pixels=2,
        )
        original_text = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1] > 20
        )
        remaining_text = (
            cv2.cvtColor(repaired, cv2.COLOR_BGR2HSV)[:, :, 1] > 20
        )
        residual_ratio = (
            np.count_nonzero(original_text & remaining_text)
            / np.count_nonzero(original_text)
        )

        self.assertLess(residual_ratio, 0.05)

    def test_local_repair_feathers_outward_without_shrinking_the_mask(self):
        frame = np.zeros((40, 60, 3), dtype=np.uint8)
        box = OverlayBox(
            16 / 60,
            10 / 40,
            8 / 60,
            12 / 40,
            source_text="X",
        )
        source_shapes = []

        def fake_inpaint(source, *_args):
            source_shapes.append(source.shape[:2])
            return np.full_like(source, 255)

        with patch.object(
            background_repair,
            "_inpaint_from_local_sources",
            side_effect=fake_inpaint,
        ):
            repaired = repair_frame(
                frame,
                [box],
                LOCAL_REPAIR,
                mask_mode=RECTANGLE_MASK,
                expansion_pixels=0,
            )

        np.testing.assert_array_equal(repaired[10:22, 16:24], 255)
        self.assertTrue(np.all((repaired[9, 16:24] > 0) & (repaired[9, 16:24] < 255)))
        np.testing.assert_array_equal(repaired[7, 16:24], 0)
        self.assertEqual(source_shapes, [(32, 28)])

    def test_outward_antialias_mask_preserves_core_coverage(self):
        mask = np.zeros((12, 12), dtype=np.uint8)
        mask[4:8, 4:8] = 255

        softened = background_repair._outward_antialias_mask(mask)

        np.testing.assert_array_equal(softened[mask > 0], 255)
        self.assertGreater(softened[3, 5], 0)
        self.assertLess(softened[3, 5], 255)
        self.assertEqual(softened[1, 5], 0)

    def test_local_repair_falls_back_to_safe_sources_across_the_frame(self):
        frame = np.zeros((40, 60, 3), dtype=np.uint8)
        frame[10:22, 16:24] = 255
        box = OverlayBox(
            16 / 60,
            10 / 40,
            8 / 60,
            12 / 40,
            source_text="X",
        )
        original_domain_builder = _local_inpaint_domain_mask
        calls = 0

        def reject_local_domain_once(target, protected):
            nonlocal calls
            calls += 1
            if calls == 1:
                return None
            return original_domain_builder(target, protected)

        with patch.object(
            background_repair,
            "_local_inpaint_domain_mask",
            side_effect=reject_local_domain_once,
        ), patch.object(
            background_repair,
            "_nearest_safe_source_domain_mask",
            wraps=background_repair._nearest_safe_source_domain_mask,
        ) as fallback_domain_builder:
            repaired = repair_frame(
                frame,
                [box],
                LOCAL_REPAIR,
                mask_mode=RECTANGLE_MASK,
                expansion_pixels=0,
            )

        self.assertEqual(calls, 1)
        fallback_domain_builder.assert_called_once()
        self.assertFalse(np.any(repaired[10:22, 16:24]))
        outside_mask = np.ones(frame.shape[:2], dtype=bool)
        outside_mask[10:22, 16:24] = False
        np.testing.assert_array_equal(
            repaired[outside_mask],
            frame[outside_mask],
        )

    def test_local_glyph_repair_runs_each_disconnected_glyph_separately(self):
        frame = np.zeros((50, 70, 3), dtype=np.uint8)
        frame[20:30, 15:18] = 255
        frame[20:30, 20:23] = 255
        box = OverlayBox(
            10 / 70,
            15 / 50,
            20 / 70,
            20 / 50,
            source_text="AB",
        )

        with patch(
            "manual_video_trans.background_repair.cv2.inpaint",
            side_effect=lambda image, *_args: image.copy(),
        ) as inpaint:
            repair_frame(
                frame,
                [box],
                mode=LOCAL_REPAIR,
                mask_mode=GLYPH_MASK,
                expansion_pixels=4,
                context_overlays=[box],
            )

        self.assertEqual(inpaint.call_count, 2)

    def test_cancellation_stops_scene_reference_selection(self):
        frame = self.make_frame()
        boxes = self.make_nearby_boxes()
        cancelled = False
        selected = []

        def select(*_args):
            nonlocal cancelled
            selected.append(True)
            cancelled = True
            return None

        with patch.object(
            background_repair, "select_suitable_reference", side_effect=select,
        ):
            result = repair_frame(
                frame, boxes, SCENE_FRAME_REPAIR, references={},
                cancel_check=lambda: cancelled,
            )

        self.assertEqual(len(selected), 1)
        np.testing.assert_array_equal(result, frame)


if __name__ == "__main__":
    unittest.main()
