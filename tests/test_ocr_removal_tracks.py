import io
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from manual_video_trans import exporter
from manual_video_trans.background_repair import (
    DEFAULT_REPAIR_EXPANSION_PIXELS,
    LOCAL_REPAIR,
    RECTANGLE_MASK,
    mask_from_saved_contours,
    normalize_repair_expansion_pixels,
    repair_region_rect,
    repair_frame,
)
from manual_video_trans.ocr_removal import (
    DEFAULT_REPAIR_PREVIEW_INTERVAL_SECONDS,
    _boxes_from_ocr,
    _foreground_from_local_samples,
    _foreground_layout_score,
    _foreground_verification_matches,
    _foreground_verification_targets,
    _scan_ocr_is_due,
    _track_rect_matches_detection,
    build_removal_ass,
    normalize_repair_preview_interval_seconds,
    repair_preview_is_due,
)
from manual_video_trans.image_similarity import ImageSimilaritySettings
from manual_video_trans.models import OverlayBox, TranslationSegment
from manual_video_trans.ocr_removal import TextRemovalScanTask


def detection(text="ENGINE"):
    return OverlayBox(0.1, 0.1, 0.2, 0.1, source_text=text)


class ForegroundPeakDiagnosticsTests(unittest.TestCase):
    def test_verification_targets_only_trim_uncertain_edge_characters(self):
        boxes = [
            [[i * 10, 0], [i * 10 + 9, 0],
             [i * 10 + 9, 20], [i * 10, 20]]
            for i in range(4)
        ]
        targets, polygons = _foreground_verification_targets(
            [None, "ABCD", 0.9, boxes, list("ABCD"), [0.95, 0.5, 0.95, 0.5]],
            85.0,
        )
        self.assertEqual(targets, {"abcd", "abc"})
        self.assertEqual(len(polygons), 2)
        self.assertNotIn("ac", targets)

    def test_verification_does_not_reduce_a_word_to_one_character(self):
        boxes = [
            [[i * 10, 0], [i * 10 + 9, 0],
             [i * 10 + 9, 20], [i * 10, 20]]
            for i in range(4)
        ]
        targets, _polygons = _foreground_verification_targets(
            [None, "ABCD", 0.9, boxes, list("ABCD"), [0.5, 0.5, 0.95, 0.5]],
            85.0,
        )
        self.assertEqual(targets, {"abcd"})

    def test_verification_can_correct_only_uncertain_edge_characters(self):
        boxes = [
            [[i * 10, 0], [i * 10 + 9, 0],
             [i * 10 + 9, 20], [i * 10, 20]]
            for i in range(4)
        ]
        item = [
            None, "HOWI", 0.93, boxes, list("HOWI"),
            [0.99, 0.98, 0.99, 0.73],
        ]
        targets, _ = _foreground_verification_targets(item, 85.0)

        for text in ("howa", "how"):
            self.assertTrue(
                _foreground_verification_matches(item, 85.0, text, targets)
            )
        for text in ("hova", "howabc", "xhow"):
            self.assertFalse(
                _foreground_verification_matches(item, 85.0, text, targets)
            )

    def test_verification_can_correct_both_uncertain_edges(self):
        boxes = [
            [[i * 10, 0], [i * 10 + 9, 0],
             [i * 10 + 9, 20], [i * 10, 20]]
            for i in range(5)
        ]
        item = [
            None, "XABCY", 0.93, boxes, list("XABCY"),
            [0.7, 0.99, 0.99, 0.99, 0.7],
        ]
        targets, _ = _foreground_verification_targets(item, 85.0)

        self.assertTrue(
            _foreground_verification_matches(item, 85.0, "pabcq", targets)
        )
        for text in ("paxcq", "ppabcq"):
            self.assertFalse(
                _foreground_verification_matches(item, 85.0, text, targets)
            )

    def test_verification_does_not_accept_fuzzy_text_matches(self):
        for original, recognized in (
            ("By Jadob O'Neal", "byjacoboneal"),
            ("By/acob O'Neal", "byjacoboneal"),
            ("HOWAN", "howa"),
            ("ANIMAGRAFF", "animagraffs"),
            ("By Jacob O'Néal", "byjacoboneal"),
            ("文字识别测试", "文字識别测试"),
        ):
            with self.subTest(original=original, recognized=recognized):
                item = [None, original, 0.9]
                targets, _ = _foreground_verification_targets(item, 85.0)
                self.assertFalse(
                    _foreground_verification_matches(item, 85.0, recognized, targets)
                )

    def test_verification_rejects_short_or_distant_matches(self):
        for original, recognized in (
            ("ABCD", "abce"),
            ("ABCD", "abc"),
            ("WORKS", "waxes"),
            ("By Jadob O'Neal", "byjohnsmith"),
            ("文字识别", "文字識别"),
            ("ANIMAGRAFF", "animagrafzzz"),
        ):
            with self.subTest(original=original, recognized=recognized):
                item = [None, original, 0.9]
                targets, _ = _foreground_verification_targets(item, 85.0)
                self.assertFalse(
                    _foreground_verification_matches(item, 85.0, recognized, targets)
                )

    def test_geometry_selects_text_even_when_ocr_would_disagree(self):
        frame = np.full((130, 360, 3), 80, dtype=np.uint8)
        cv2.line(frame, (20, 33), (330, 33), (255, 255, 0), 9)
        cv2.putText(
            frame, "STROKE", (35, 82), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (245, 245, 245), 3, cv2.LINE_8,
        )
        trace = {}
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            side_effect=AssertionError("Mask selection must not depend on OCR"),
        ) as verify_ocr:
            mask, _, _, _, _, color, _, _, _ = _foreground_from_local_samples(
                frame, (15, 25, 340, 105), (), 42.0,
                layout_rect=(15, 25, 340, 105), expected_text="STROKE",
                peak_diagnostics=trace,
                verification_item=[None, "STROKE", 0.99],
                verification_min_confidence=85.0,
                verification_min_contrast=10.0,
            )

        verify_ocr.assert_not_called()
        self.assertTrue(all(channel >= 240 for channel in color))
        self.assertGreater(np.count_nonzero(mask), 0)
        self.assertEqual(
            trace["status"], "selected_geometry_verified_color_peak"
        )
        self.assertTrue(any(
            peak["representative_rgb"][0] >= 240
            and peak["status"] == "geometry_verified"
            for peak in trace["peak_evaluations"]
        ))
        self.assertFalse(trace["ocr_text_match_used"])

    def test_ocr_character_count_does_not_change_layout_score(self):
        text_mask = np.zeros((80, 325), dtype=np.uint8)
        cv2.putText(
            text_mask, "STROKE", (20, 58), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, 255, 3, cv2.LINE_8,
        )
        rect = (0, 0, 325, 80)
        scores = [
            _foreground_layout_score(text_mask, rect, text)
            for text in ("STROKE", "S", "STROKEXYZ")
        ]
        self.assertEqual(scores[0], scores[1])
        self.assertEqual(scores[1], scores[2])

    def test_wrong_character_box_count_cannot_outrank_text_layout(self):
        frame = np.full((130, 360, 3), 80, dtype=np.uint8)
        cv2.line(frame, (20, 33), (330, 33), (255, 255, 0), 9)
        cv2.putText(
            frame, "STROKE", (35, 82), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (245, 245, 245), 3, cv2.LINE_8,
        )
        trace = {}
        item = [
            None, "X", 0.99,
            [[[300, 35], [320, 35], [320, 92], [300, 92]]],
            ["X"], [0.99],
        ]
        mask, _, _, _, _, color, _, _, _ = _foreground_from_local_samples(
            frame, (15, 25, 340, 105), (), 42.0,
            layout_rect=(15, 25, 340, 105), expected_text="X",
            peak_diagnostics=trace, verification_item=item,
            verification_min_confidence=85.0,
            verification_min_contrast=10.0,
        )

        self.assertTrue(all(channel >= 240 for channel in color))
        self.assertGreater(np.count_nonzero(mask), 0)
        selected = next(p for p in trace["peak_evaluations"] if p["selected"])
        cyan = next(
            p for p in trace["peak_evaluations"]
            if (
                p.get("representative_rgb")
                and p["representative_rgb"][0] < 80
                and p["representative_rgb"][1] > 150
                and p["representative_rgb"][2] > 150
            )
        )
        self.assertGreater(selected["layout_score"], cyan["layout_score"])

    def test_text_layout_precedes_background_without_ocr_confirmation(self):
        frame = np.full((130, 360, 3), 80, dtype=np.uint8)
        cv2.rectangle(frame, (20, 20), (220, 99), (30, 30, 30), -1)
        cv2.putText(
            frame, "WORKS", (35, 78), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (245, 245, 245), 3, cv2.LINE_8,
        )
        trace = {}
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            side_effect=AssertionError("Mask selection must not depend on OCR"),
        ) as verify_ocr:
            mask, _, _, _, _, color, _, _, _ = _foreground_from_local_samples(
                frame, (20, 15, 220, 105), (), 10.0,
                growth_adjacent_difference=0, growth_text_difference=0,
                layout_rect=(30, 20, 205, 90), expected_text="WORKS",
                peak_diagnostics=trace,
                verification_item=[None, "WORKS", 0.99],
                verification_min_confidence=85.0,
                verification_min_contrast=10.0,
            )

        verify_ocr.assert_not_called()
        self.assertTrue(all(channel >= 240 for channel in color))
        self.assertGreater(np.count_nonzero(mask), 0)
        selected = next(p for p in trace["peak_evaluations"] if p["selected"])
        dark = next(
            p for p in trace["peak_evaluations"]
            if max(p.get("representative_rgb", (255,))) < 60
            and p["layout_score"] is not None
        )
        self.assertGreater(selected["layout_score"], dark["layout_score"])

    def test_geometry_selects_text_despite_one_character_ocr_mismatch(self):
        for background, foreground in ((30, 245), (245, 30)):
            with self.subTest(foreground=foreground):
                frame = np.full((130, 360, 3), 120, dtype=np.uint8)
                cv2.rectangle(
                    frame, (20, 20), (220, 99), (background,) * 3, -1
                )
                cv2.putText(
                    frame, "JACOB", (35, 78), cv2.FONT_HERSHEY_SIMPLEX,
                    1.6, (foreground,) * 3, 3, cv2.LINE_8,
                )
                with patch(
                    "manual_video_trans.ocr_removal._run_ocr",
                    side_effect=AssertionError(
                        "Mask selection must not depend on OCR"
                    ),
                ) as verify_ocr:
                    mask, _, _, _, _, color, _, _, _ = (
                        _foreground_from_local_samples(
                            frame, (20, 15, 220, 105), (), 10.0,
                            growth_adjacent_difference=0,
                            growth_text_difference=0,
                            layout_rect=(30, 20, 205, 90),
                            expected_text="JADOB",
                            verification_item=[None, "JADOB", 0.99],
                            verification_min_confidence=85.0,
                            verification_min_contrast=10.0,
                        )
                    )
                verify_ocr.assert_not_called()
                self.assertTrue(all(abs(c - foreground) <= 10 for c in color))
                self.assertGreater(np.count_nonzero(mask), 0)

    def test_matching_mask_text_does_not_reuse_original_confidence_threshold(self):
        frame = np.full((130, 360, 3), 80, dtype=np.uint8)
        cv2.putText(
            frame, "HOWA", (35, 82), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (245, 245, 245), 3, cv2.LINE_8,
        )
        trace = {}
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            return_value=(([["HOW A.", 0.78]], 0.0), False),
        ):
            mask, _, contrast, _, _, color, _, _, _ = (
                _foreground_from_local_samples(
                    frame, (20, 15, 220, 105), (), 42.0,
                    growth_adjacent_difference=0, growth_text_difference=0,
                    layout_rect=(30, 20, 205, 90), expected_text="HOWA",
                    peak_diagnostics=trace,
                    verification_item=[None, "HOWA", 0.99],
                    verification_min_confidence=85.0,
                    verification_min_contrast=10.0,
                )
            )

        self.assertGreater(np.count_nonzero(mask), 0)
        self.assertGreater(contrast, 10)
        self.assertTrue(all(channel >= 240 for channel in color))
        self.assertEqual(
            trace["status"], "selected_geometry_verified_color_peak"
        )

    def test_text_layout_also_selects_dark_text_on_light_background(self):
        frame = np.full((130, 360, 3), 180, dtype=np.uint8)
        cv2.rectangle(frame, (20, 20), (220, 99), (245, 245, 245), -1)
        cv2.putText(
            frame, "WORKS", (35, 78), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (30, 30, 30), 3, cv2.LINE_8,
        )
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            return_value=(([["WORKS", 0.95]], 0.0), False),
        ):
            mask, _, _, _, _, color, _, _, _ = _foreground_from_local_samples(
                frame, (20, 15, 220, 105), (), 10.0,
                growth_adjacent_difference=0, growth_text_difference=0,
                layout_rect=(30, 20, 205, 90), expected_text="WORKS",
                verification_item=[None, "WORKS", 0.99],
                verification_min_confidence=85.0,
                verification_min_contrast=10.0,
            )

        self.assertTrue(all(channel < 60 for channel in color))
        self.assertGreater(np.count_nonzero(mask), 0)

    def test_enclosing_background_is_not_a_fallback_for_short_text(self):
        frame = np.full((130, 360, 3), 80, dtype=np.uint8)
        cv2.rectangle(frame, (20, 20), (339, 99), (30, 30, 30), -1)
        cv2.putText(
            frame, "WORKS", (35, 78), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (245, 245, 245), 3, cv2.LINE_8,
        )
        trace = {}
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            return_value=(([["WORKS", 0.95]], 0.0), False),
        ):
            mask, _, _, _, _, color, _, _, _ = _foreground_from_local_samples(
                frame, (10, 10, 350, 110), (), 10.0,
                growth_adjacent_difference=0, growth_text_difference=0,
                layout_rect=(20, 20, 340, 100), expected_text="WORKS",
                peak_diagnostics=trace,
                verification_item=[None, "WORKS", 0.99],
                verification_min_confidence=85.0,
                verification_min_contrast=10.0,
            )

        self.assertEqual(np.count_nonzero(mask), 0)
        self.assertIsNone(color)
        self.assertTrue(any(
            p["status"] == "rejected_enclosing_background"
            for p in trace["peak_evaluations"]
        ))

    def test_single_block_character_is_not_rejected_as_background(self):
        frame = np.full((80, 80, 3), 80, dtype=np.uint8)
        cv2.rectangle(frame, (25, 15), (54, 64), (245, 245, 245), -1)
        cv2.circle(frame, (40, 40), 6, (80, 80, 80), -1)
        trace = {}
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            return_value=(([["I", 0.9]], 0.0), False),
        ):
            mask, _, _, _, _, color, _, _, _ = _foreground_from_local_samples(
                frame, (20, 10, 60, 70), (), 10.0,
                growth_adjacent_difference=0, growth_text_difference=0,
                layout_rect=(25, 15, 55, 65), expected_text="I",
                peak_diagnostics=trace,
                verification_item=[None, "I", 0.99],
                verification_min_confidence=85.0,
                verification_min_contrast=10.0,
            )

        self.assertTrue(all(channel >= 240 for channel in color))
        self.assertGreater(np.count_nonzero(mask), 0)
        self.assertEqual(
            trace["status"], "selected_geometry_verified_color_peak"
        )

    def test_background_can_surround_text_without_covering_all_corners(self):
        frame = np.full((130, 360, 3), 80, dtype=np.uint8)
        cv2.rectangle(frame, (35, 20), (339, 99), (30, 30, 30), -1)
        cv2.putText(
            frame, "WORKS", (40, 78), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (245, 245, 245), 3, cv2.LINE_8,
        )
        trace = {}
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            return_value=(([["WORKS", 0.95]], 0.0), False),
        ):
            mask, _, _, _, _, color, _, _, _ = _foreground_from_local_samples(
                frame, (10, 10, 350, 110), (), 10.0,
                growth_adjacent_difference=0, growth_text_difference=0,
                layout_rect=(20, 20, 340, 100), expected_text="WORKS",
                peak_diagnostics=trace,
                verification_item=[None, "WORKS", 0.99],
                verification_min_confidence=85.0,
                verification_min_contrast=10.0,
            )

        self.assertEqual(np.count_nonzero(mask), 0)
        self.assertIsNone(color)
        self.assertTrue(any(
            p["status"] == "rejected_enclosing_background"
            for p in trace["peak_evaluations"]
        ))

    def test_zero_confidence_does_not_override_valid_geometry(self):
        frame = np.full((130, 360, 3), 80, dtype=np.uint8)
        cv2.putText(
            frame, "HOWA", (35, 82), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (245, 245, 245), 3, cv2.LINE_8,
        )
        trace = {}
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            side_effect=AssertionError("Mask selection must not depend on OCR"),
        ) as verify_ocr:
            mask, _, _, _, _, color, _, _, _ = _foreground_from_local_samples(
                frame, (20, 15, 220, 105), (), 42.0,
                growth_adjacent_difference=0, growth_text_difference=0,
                layout_rect=(30, 20, 205, 90), expected_text="HOWA",
                peak_diagnostics=trace,
                verification_item=[None, "HOWA", 0.99],
                verification_min_confidence=85.0,
                verification_min_contrast=10.0,
            )

        verify_ocr.assert_not_called()
        self.assertGreater(np.count_nonzero(mask), 0)
        self.assertTrue(all(channel >= 240 for channel in color))

    def test_font_styles_and_polarities_select_character_color(self):
        fonts = (
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
            cv2.FONT_HERSHEY_SIMPLEX | cv2.FONT_ITALIC,
            cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
        )
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            return_value=(([["WORKS", 0.95]], 0.0), False),
        ):
            for font in fonts:
                for thickness in (1, 3, 6):
                    for middle, background, foreground in (
                        (80, 30, 245),
                        (180, 245, 30),
                    ):
                        with self.subTest(
                            font=font,
                            thickness=thickness,
                            foreground=foreground,
                        ):
                            (width, height), baseline = cv2.getTextSize(
                                "WORKS", font, 1.4, thickness
                            )
                            x, y = 30, 85
                            layout = (
                                x - thickness,
                                y - height - thickness,
                                x + width + thickness,
                                y + baseline + thickness,
                            )
                            rect = (
                                layout[0] - 8,
                                layout[1] - 8,
                                layout[2] + 8,
                                layout[3] + 8,
                            )
                            frame = np.full((160, 400, 3), middle, np.uint8)
                            cv2.rectangle(
                                frame, layout[:2],
                                (layout[2] - 1, layout[3] - 1),
                                (background,) * 3, -1,
                            )
                            cv2.putText(
                                frame, "WORKS", (x, y), font, 1.4,
                                (foreground,) * 3, thickness, cv2.LINE_8,
                            )
                            mask, _, _, _, _, color, _, _, _ = (
                                _foreground_from_local_samples(
                                    frame, rect, (), 10.0,
                                    growth_adjacent_difference=0,
                                    growth_text_difference=0,
                                    layout_rect=layout,
                                    expected_text="WORKS",
                                    verification_item=[None, "WORKS", 0.99],
                                    verification_min_confidence=85.0,
                                    verification_min_contrast=10.0,
                                )
                            )
                            self.assertIsNotNone(color)
                            self.assertTrue(all(
                                abs(channel - foreground) <= 10
                                for channel in color
                            ))
                            self.assertGreater(np.count_nonzero(mask), 0)

    def test_wrong_ocr_text_does_not_veto_valid_character_geometry(self):
        frame = np.full((130, 360, 3), 80, dtype=np.uint8)
        cv2.putText(
            frame, "STROKE", (35, 82), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (245, 245, 245), 3, cv2.LINE_8,
        )
        trace = {}
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            side_effect=AssertionError("Mask selection must not depend on OCR"),
        ) as verify_ocr:
            mask, _, _, _, _, color, _, _, _ = _foreground_from_local_samples(
                frame, (15, 25, 340, 105), (), 42.0,
                layout_rect=(15, 25, 340, 105), expected_text="STROKE",
                peak_diagnostics=trace,
                verification_item=[None, "STROKE", 0.99],
                verification_min_confidence=85.0,
                verification_min_contrast=10.0,
            )

        verify_ocr.assert_not_called()
        self.assertGreater(np.count_nonzero(mask), 0)
        self.assertTrue(all(channel >= 240 for channel in color))
        self.assertEqual(
            trace["status"], "selected_geometry_verified_color_peak"
        )

    def test_ocr_misread_does_not_reject_a_geometric_mask(self):
        frame = np.full((130, 360, 3), 80, dtype=np.uint8)
        cv2.putText(
            frame, "STROKE", (35, 82), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (245, 245, 245), 3, cv2.LINE_8,
        )
        diagnostics = []
        item = [
            [[15, 25], [340, 25], [340, 105], [15, 105]],
            "STROKE",
            0.99,
        ]
        with patch(
            "manual_video_trans.ocr_removal._run_ocr",
            side_effect=AssertionError("Mask selection must not depend on OCR"),
        ) as verify_ocr:
            boxes = _boxes_from_ocr(
                frame, [item], [], 0.0, 1.0, min_contrast=10,
                min_confidence_percent=85, box_expansion_percent=0,
                ocr_diagnostics=diagnostics, verify_foreground=True,
            )

        verify_ocr.assert_not_called()
        self.assertEqual(len(boxes), 1)
        self.assertEqual(len(diagnostics), 1)
        self.assertTrue(diagnostics[0]["accepted"])
        self.assertTrue(diagnostics[0]["mask_available"])

    def test_layout_score_favors_distributed_text_over_narrow_bar(self):
        text = np.zeros((80, 325), dtype=np.uint8)
        cv2.putText(
            text, "STROKE", (20, 58), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, 255, 3, cv2.LINE_8,
        )
        bar = np.zeros_like(text)
        cv2.rectangle(bar, (295, 15), (300, 65), 255, -1)
        rect = (0, 0, 325, 80)

        self.assertGreater(
            _foreground_layout_score(text, rect, "STROKE"),
            _foreground_layout_score(bar, rect, "STROKE"),
        )

    def test_layout_score_does_not_reward_only_distant_endpoints(self):
        sparse = np.zeros((80, 325), dtype=np.uint8)
        cv2.rectangle(sparse, (5, 15), (10, 65), 255, -1)
        cv2.rectangle(sparse, (310, 15), (315, 65), 255, -1)
        text = np.zeros_like(sparse)
        cv2.putText(
            text, "STROKE", (20, 58), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, 255, 3, cv2.LINE_8,
        )
        rect = (0, 0, 325, 80)

        self.assertGreater(
            _foreground_layout_score(text, rect, "STROKE"),
            _foreground_layout_score(sparse, rect, "STROKE"),
        )

    def test_narrow_candidate_does_not_outrank_white_text(self):
        frame = np.full((130, 360, 3), (80, 80, 80), dtype=np.uint8)
        cv2.putText(
            frame, "STROKE", (35, 82), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (245, 245, 245), 3, cv2.LINE_8,
        )
        cv2.line(frame, (310, 42), (310, 90), (255, 255, 0), 5)
        trace = {}

        mask, _, _, _, _, text_color, _, _, _ = (
            _foreground_from_local_samples(
                frame, (15, 25, 340, 105), (), 42.0,
                layout_rect=(15, 25, 340, 105),
                expected_text="STROKE", peak_diagnostics=trace,
            )
        )
        peaks = trace["peak_evaluations"]
        white = next(
            peak for peak in peaks
            if min(peak.get("representative_rgb", (0, 0, 0))) >= 200
            and peak["layout_score"] is not None
        )
        cyan = next(
            peak for peak in peaks
            if peak.get("representative_rgb") == [0, 255, 255]
            and peak["layout_score"] is not None
        )
        self.assertGreater(white["layout_score"], cyan["layout_score"])
        self.assertTrue(white["selected"])
        self.assertTrue(all(channel >= 240 for channel in text_color))
        self.assertGreater(np.count_nonzero(mask), 0)
        self.assertEqual(mask[57, 295], 0)

    def test_trace_reports_white_candidate_and_scored_color_peaks(self):
        frame = np.full((130, 360, 3), (80, 80, 80), dtype=np.uint8)
        cv2.putText(
            frame,
            "STROKE",
            (35, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            (245, 245, 245),
            3,
            cv2.LINE_AA,
        )
        cv2.line(frame, (310, 42), (310, 90), (255, 255, 0), 5)
        trace = {}

        _foreground_from_local_samples(
            frame,
            (15, 25, 340, 105),
            (),
            42.0,
            layout_rect=(15, 25, 340, 105),
            expected_text="STROKE",
            peak_diagnostics=trace,
        )

        self.assertGreater(
            trace["bright_neutral_pixels_after_color_filter"],
            0,
        )
        peaks = trace["peak_evaluations"]
        self.assertGreater(len(peaks), 0)
        self.assertLessEqual(len(peaks), 24)
        self.assertTrue(
            any(
                min(peak.get("representative_rgb", (0, 0, 0))) >= 200
                for peak in peaks
            )
        )
        self.assertIsNotNone(trace["selected_peak_rank"])
        self.assertTrue(any(peak["selected"] for peak in peaks))


class TrackTests(unittest.TestCase):
    def setUp(self):
        self.task = TextRemovalScanTask("", [], "unused")
        self.task.repair_expansion_pixels = 10
        self.task.frame_width = 1000
        self.task.frame_height = 1000
        self.segment = TranslationSegment(start=0, end=20)

    def test_enabling_mask_preview_requests_an_immediate_refresh(self):
        self.task.set_preview_options(False, True, 1.25)

        self.assertEqual(
            self.task._get_preview_options(),
            (False, True, 1.25, True),
        )
        self.assertTrue(_scan_ocr_is_due(False, False, True, True))
        self.assertFalse(_scan_ocr_is_due(False, False, True, False))

    def test_track_ends_on_first_unmatched_ocr_result(self):
        self.task._merge_detections(self.segment, [detection()], 1)
        box = self.segment.overlays[0]
        self.assertEqual(box.ocr_heartbeat, 1)
        self.assertIsNone(box.end_time)
        self.assertIn(box, self.task._active_boxes(self.segment, 3))
        self.task._merge_detections(self.segment, [], 4)
        self.assertEqual(box.end_time, 4)
        self.assertNotIn(box, self.task._active_boxes(self.segment, 4))

    def test_track_heartbeat_increments_caps_and_restarts_for_new_track(self):
        first = detection()
        setattr(first, "_ocr_candidate_index", 0)
        heartbeats = self.task._merge_detections(
            self.segment,
            [first],
            1,
        )
        track = self.segment.overlays[0]
        self.assertEqual(heartbeats[0], 1)

        repeated = detection()
        setattr(repeated, "_ocr_candidate_index", 0)
        heartbeats = self.task._merge_detections(
            self.segment,
            [repeated],
            2,
        )
        self.assertEqual(track.ocr_heartbeat, 2)
        self.assertEqual(heartbeats[0], 2)

        track.ocr_heartbeat = 254
        repeated = detection()
        setattr(repeated, "_ocr_candidate_index", 0)
        heartbeats = self.task._merge_detections(
            self.segment,
            [repeated],
            3,
        )
        self.assertEqual(track.ocr_heartbeat, 255)
        self.assertEqual(heartbeats[0], 255)
        repeated = detection()
        setattr(repeated, "_ocr_candidate_index", 0)
        self.task._merge_detections(self.segment, [repeated], 4)
        self.assertEqual(track.ocr_heartbeat, 255)

        self.task._merge_detections(self.segment, [], 5)
        self.task._merge_detections(self.segment, [detection()], 6)
        self.assertEqual(len(self.segment.overlays), 2)
        self.assertEqual(self.segment.overlays[1].ocr_heartbeat, 1)

    def test_legacy_dynamic_mask_data_is_ignored_on_load(self):
        contours = [
            {
                "is_hole": False,
                "points": [(0.1, 0.2), (0.4, 0.2), (0.4, 0.5), (0.1, 0.5)],
            },
            {
                "is_hole": True,
                "points": [(0.2, 0.3), (0.3, 0.3), (0.3, 0.4), (0.2, 0.4)],
            },
        ]
        legacy_exclusion = {
            "is_hole": False,
            "ocr_exclusion": True,
            "pixel_values": [(0.25, 0.25, 0)],
        }
        box = OverlayBox(
            0.1,
            0.2,
            0.3,
            0.3,
            source_text="TEST",
            ocr_match_rect=(0.1, 0.2, 0.3, 0.3),
            source_mask_contours=[*contours, legacy_exclusion],
            ocr_heartbeat=255,
        )
        legacy_data = asdict(box)
        legacy_data["ocr_mask_reference_pixels"] = "compressed-reference"

        restored = OverlayBox.from_dict(legacy_data)

        self.assertEqual(restored.source_mask_contours, contours)
        self.assertEqual(restored.ocr_match_rect, box.ocr_match_rect)
        self.assertEqual(restored.ocr_heartbeat, 255)
        self.assertFalse(hasattr(restored, "ocr_mask_reference_pixels"))

    def test_matched_track_keeps_its_initial_geometry_and_mask(self):
        first = OverlayBox(
            0.1,
            0.2,
            0.2,
            0.1,
            source_text="ENGINE",
            source_mask_contours=[
                {
                    "is_hole": False,
                    "points": [
                        (0.1, 0.2),
                        (0.3, 0.2),
                        (0.3, 0.3),
                        (0.1, 0.3),
                    ],
                }
            ],
        )
        setattr(first, "_ocr_mask_bounds", True)
        self.task._merge_detections(self.segment, [first], 1.0)
        track = self.segment.overlays[0]

        latest = OverlayBox(
            0.105,
            0.205,
            0.2,
            0.1,
            source_text="ENGINE",
            source_mask_contours=[
                {
                    "is_hole": False,
                    "points": [
                        (0.105, 0.205),
                        (0.305, 0.205),
                        (0.305, 0.305),
                        (0.105, 0.305),
                    ],
                }
            ],
        )
        setattr(latest, "_ocr_mask_bounds", True)
        self.task._merge_detections(self.segment, [latest], 2.0)

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(track.source_rect, first.source_rect)
        self.assertEqual(
            self.task._ocr_track_anchor_rects[track.overlay_id],
            first.source_rect,
        )
        self.assertEqual(
            track.source_mask_contours,
            first.source_mask_contours,
        )

    def test_matching_raw_ocr_box_reuses_track_mask_before_mask_generation(self):
        contours = [
            {
                "is_hole": False,
                "points": [
                    (0.12, 0.12),
                    (0.22, 0.12),
                    (0.22, 0.15),
                    (0.12, 0.15),
                ],
            }
        ]
        track = OverlayBox(
            0.12,
            0.12,
            0.1,
            0.03,
            source_text="ENGINE",
            fill=(40, 30, 20),
            source_fill=(40, 30, 20),
            start_time=0,
            end_time=20,
            ocr_match_rect=(0.1, 0.1, 0.2, 0.05),
            source_mask_contours=contours,
            ocr_contrast_passed=True,
        )
        raw_result = [
            (
                [[100, 100], [300, 100], [300, 150], [100, 150]],
                "ENGINE",
                0.99,
            )
        ]
        diagnostics = []

        with patch(
            "manual_video_trans.ocr_removal._foreground_from_local_samples",
            side_effect=AssertionError("matched track should reuse its mask"),
        ):
            boxes = _boxes_from_ocr(
                np.zeros((1000, 1000, 3), dtype=np.uint8),
                raw_result,
                [],
                1.0,
                20.0,
                existing_tracks=[track],
                match_tolerance_pixels=10,
                ocr_diagnostics=diagnostics,
            )

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].source_rect, track.source_rect)
        self.assertEqual(boxes[0].source_mask_contours, contours)
        self.assertEqual(
            getattr(boxes[0], "_pre_matched_track_id"),
            track.overlay_id,
        )
        self.assertTrue(diagnostics[0]["mask_reused"])
        self.assertEqual(diagnostics[0]["background_color"], [40, 30, 20])
        self.segment.overlays.append(track)
        self.task._ocr_track_anchor_rects[track.overlay_id] = (
            track.ocr_match_rect
        )
        self.task._ocr_track_anchor_texts[track.overlay_id] = track.source_text
        self.task._merge_detections(self.segment, boxes, 1.0)
        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(track.source_rect, (0.12, 0.12, 0.1, 0.03))
        self.assertEqual(track.source_mask_contours, contours)

    def test_overlapping_track_match_reuses_fixed_mask(self):
        contours = [{
            "is_hole": False,
            "points": [(0.1, 0.1), (0.3, 0.1), (0.3, 0.15), (0.1, 0.15)],
        }]
        track = OverlayBox(
            0.1, 0.1, 0.2, 0.05,
            source_text="HOWA",
            start_time=0,
            ocr_match_rect=(0.1, 0.1, 0.2, 0.05),
            source_mask_contours=contours,
            ocr_contrast_passed=True,
            ocr_heartbeat=7,
        )
        self.segment.overlays.append(track)
        raw_result = [
            ([[101, 100], [301, 100], [301, 150], [101, 150]], "HOWA", 0.99)
        ]
        diagnostics = []
        with patch(
            "manual_video_trans.ocr_removal._foreground_from_local_samples",
            side_effect=AssertionError("matched track must not recalculate mask"),
        ):
            boxes = _boxes_from_ocr(
                np.zeros((1000, 1000, 3), dtype=np.uint8),
                raw_result,
                [],
                1,
                20,
                existing_tracks=self.segment.overlays,
                match_tolerance_pixels=0,
                ocr_diagnostics=diagnostics,
            )

        self.assertEqual(len(boxes), 1)
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0]["pixel_rect"], [100, 100, 300, 150])
        self.assertEqual(diagnostics[0]["mask_contours"], contours)
        heartbeats = self.task._merge_detections(self.segment, boxes, 1)
        self.assertEqual(heartbeats, {0: 8})
        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(track.source_rect, (0.1, 0.1, 0.2, 0.05))

    def test_checked_unmatched_candidate_cannot_merge_again(self):
        first = detection()
        self.task._merge_detections(self.segment, [first], 1)
        later = detection()
        setattr(later, "_track_match_checked", True)
        setattr(later, "_ocr_candidate_index", 0)

        heartbeats = self.task._merge_detections(self.segment, [later], 2)

        self.assertEqual(heartbeats, {0: 1})
        self.assertEqual(len(self.segment.overlays), 2)
        self.assertEqual(first.end_time, 2)

    def test_matching_track_keeps_its_mask_when_pixels_change(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[20:30, 20:40] = 255
        frame[22:25, 22:25] = 0
        frame[26, 26] = 250
        contours = [
            {
                "is_hole": False,
                "points": [
                    (0.2, 0.2),
                    (0.4, 0.2),
                    (0.4, 0.3),
                    (0.2, 0.3),
                ],
            }
        ]
        track = OverlayBox(
            0.2,
            0.2,
            0.2,
            0.1,
            source_text="ENGINE",
            start_time=0,
            ocr_match_rect=(0.2, 0.2, 0.2, 0.1),
            source_mask_contours=contours,
            ocr_contrast_passed=True,
        )
        raw_result = [
            (
                [[20, 20], [40, 20], [40, 30], [20, 30]],
                "ENGINE",
                0.99,
            )
        ]

        diagnostics = []
        with patch(
            "manual_video_trans.ocr_removal._foreground_from_local_samples",
            side_effect=AssertionError("matched track must reuse its mask"),
        ):
            detections = _boxes_from_ocr(
                frame,
                raw_result,
                [],
                1,
                20,
                existing_tracks=[track],
                match_tolerance_pixels=10,
                ocr_diagnostics=diagnostics,
            )

        self.assertEqual(len(detections), 1)
        self.assertTrue(diagnostics[0]["mask_reused"])
        self.assertNotIn("mask_pixel_changed", diagnostics[0])
        self.assertEqual(getattr(detections[0], "_pre_matched_track_id"), track.overlay_id)

        self.segment.overlays.append(track)
        self.task._merge_detections(self.segment, detections, 1)
        self.assertEqual(len(self.segment.overlays), 1)
        self.assertIsNone(track.end_time)
        self.assertEqual(track.source_mask_contours, contours)

        restored = OverlayBox.from_dict(asdict(track))
        next_frame = frame.copy()
        next_frame[27, 27] = 0
        next_detection = _boxes_from_ocr(
            next_frame, raw_result, [], 2, 20,
            existing_tracks=[restored], match_tolerance_pixels=10,
        )[0]
        next_mask = mask_from_saved_contours(
            (20, 20, 40, 30), 100, 100, next_detection.source_mask_contours,
        )
        self.assertEqual(next_detection.source_mask_contours, contours)
        self.assertTrue(np.all(next_mask[2:5, 2:5] == 255))
        self.assertEqual(next_mask[7, 7], 255)

    def test_new_text_replaces_old_track_at_first_unmatched_scan(self):
        self.task._merge_detections(
            self.segment, [detection("OLD TEXT")], 1
        )
        old_box = self.segment.overlays[0]

        self.task._merge_detections(
            self.segment, [detection("NEW TEXT")], 2
        )

        new_box = self.segment.overlays[1]
        self.assertEqual(old_box.end_time, 2)
        self.assertEqual(new_box.start_time, 2)
        self.assertNotIn(old_box, self.task._active_boxes(self.segment, 2))
        self.assertIn(new_box, self.task._active_boxes(self.segment, 2))

    def test_match_after_ended_track_starts_a_new_track(self):
        self.task._merge_detections(self.segment, [detection()], 1)
        box = self.segment.overlays[0]
        self.task._merge_detections(self.segment, [], 2)
        self.assertEqual(box.end_time, 2)
        self.task._merge_detections(self.segment, [detection("engine")], 3)
        self.assertEqual(len(self.segment.overlays), 2)
        self.assertEqual(self.segment.overlays[1].start_time, 3)

    def test_track_keeps_color_with_longest_sampled_duration(self):
        strongest = OverlayBox(
            0.1,
            0.1,
            0.2,
            0.1,
            source_text="ENGINE",
            text_color=(180, 180, 180),
            ocr_contrast=64.0,
        )
        longer_lived_color_samples = [
            OverlayBox(
                0.1,
                0.1,
                0.2,
                0.1,
                source_text="ENGINE",
                text_color=(10, 10, 10),
                ocr_contrast=18.0,
            )
            for _ in range(3)
        ]

        self.task._merge_detections(self.segment, [strongest], 1.0)
        for timestamp, sample in zip(
            (1.35, 1.70, 2.05),
            longer_lived_color_samples,
        ):
            self.task._merge_detections(
                self.segment,
                [sample],
                timestamp,
            )

        track = self.segment.overlays[0]
        self.assertEqual(track.text_color, (10, 10, 10))
        self.assertGreater(
            track.text_color_duration_votes["1,1,1"],
            track.text_color_duration_votes["22,22,22"],
        )
        restored = OverlayBox.from_dict(asdict(track))
        self.assertEqual(restored.text_color, (10, 10, 10))
        self.assertEqual(
            restored.text_color_duration_votes,
            track.text_color_duration_votes,
        )

        ass_text = build_removal_ass([self.segment], 640, 480)
        self.assertIn(r"\c&H000A0A0A", ass_text)

    def test_active_color_sampling_updates_boxes_without_running_ocr(self):
        self.task.frame_width = 100
        self.task.frame_height = 100
        track = OverlayBox(
            0.1,
            0.1,
            0.2,
            0.1,
            source_text="ENGINE",
            text_color=(180, 180, 180),
            start_time=0.0,
        )
        self.segment.overlays.append(track)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch(
            "manual_video_trans.ocr_removal.estimate_text_style",
            return_value=((10, 10, 10), 20),
        ) as estimate:
            self.task._sample_active_text_colors(
                self.segment,
                frame,
                0.35,
            )
            self.task._sample_active_text_colors(
                self.segment,
                frame,
                0.70,
            )

        self.assertEqual(estimate.call_count, 2)
        self.assertEqual(track.text_color, (10, 10, 10))

    def test_active_color_sampling_excludes_other_text_boxes(self):
        self.task.frame_width = 100
        self.task.frame_height = 100
        self.task.repair_expansion_pixels = 64
        target = OverlayBox(
            0.1,
            0.2,
            0.2,
            0.1,
            source_text="TARGET",
            start_time=0.0,
        )
        neighbor = OverlayBox(
            0.1,
            0.05,
            0.2,
            0.13,
            source_text="NEIGHBOR",
            start_time=0.0,
        )
        self.segment.overlays.extend((target, neighbor))
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch(
            "manual_video_trans.ocr_removal.estimate_text_style",
            return_value=((10, 10, 10), 20),
        ) as estimate:
            self.task._sample_active_text_colors(
                self.segment,
                frame,
                0.35,
            )

        self.assertEqual(estimate.call_count, 2)
        self.assertEqual(
            estimate.call_args_list[0].kwargs["exclude_rects"],
            ((10, 5, 30, 18),),
        )
        self.assertEqual(
            estimate.call_args_list[1].kwargs["exclude_rects"],
            ((10, 20, 30, 30),),
        )

    def test_case_whitespace_and_punctuation_variants_keep_one_track(self):
        self.task._merge_detections(
            self.segment,
            [detection("Electrical, Systems!")],
            1,
        )
        self.task._merge_detections(
            self.segment,
            [detection("ELECTRICAL SYSTEMS")],
            2,
        )

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertIsNone(self.segment.overlays[0].end_time)

    def test_one_character_ocr_variation_starts_a_new_track(self):
        first = OverlayBox(0.1, 0.2, 0.3, 0.1, source_text="HOWA")
        second = OverlayBox(0.1, 0.2, 0.3, 0.1, source_text="HOWAI")

        self.task._merge_detections(self.segment, [first], 1)
        self.task._merge_detections(self.segment, [second], 2)

        self.assertEqual(len(self.segment.overlays), 2)
        self.assertEqual(self.segment.overlays[0].end_time, 2)
        self.assertIsNone(self.segment.overlays[1].end_time)

    def test_similar_text_with_small_geometry_drift_starts_new_track(self):
        first = OverlayBox(
            0.0563,
            0.2819,
            0.3469,
            0.1042,
            source_text="HOWAN",
        )
        second = OverlayBox(
            0.0594,
            0.2694,
            0.3406,
            0.1153,
            source_text="HOW AL",
        )

        self.task._merge_detections(self.segment, [first], 1)
        self.task._merge_detections(self.segment, [second], 2)

        self.assertEqual(len(self.segment.overlays), 2)
        self.assertEqual(self.segment.overlays[0].end_time, 2)
        self.assertIsNone(self.segment.overlays[1].end_time)

    def test_same_text_on_separate_rows_is_not_a_duplicate(self):
        upper = OverlayBox(
            0.1,
            0.2,
            0.3,
            0.1,
            source_text="ENGINE",
            start_time=0,
        )
        lower = OverlayBox(
            0.1,
            0.31,
            0.3,
            0.1,
            source_text="ENGINE",
            start_time=0,
        )
        segment = TranslationSegment(
            start=0,
            end=20,
            overlays=[upper, lower],
        )

        active = self.task._active_boxes(segment, 1)

        self.assertEqual(active, [upper, lower])

    def test_same_text_with_tall_overlapping_box_keeps_one_track(self):
        compact = OverlayBox(
            0.1,
            0.3,
            0.55,
            0.1,
            source_text="CAR ENGINE",
        )
        tall = OverlayBox(
            0.1,
            0.248,
            0.55,
            0.157,
            source_text="CAR ENGINE",
        )

        self.task._merge_detections(self.segment, [compact], 1)
        self.task._merge_detections(self.segment, [tall], 2)

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertIsNone(self.segment.overlays[0].end_time)

    def test_active_boxes_hide_overlapping_ocr_duplicates(self):
        compact = OverlayBox(
            0.1,
            0.28,
            0.55,
            0.1,
            source_text="CAR ENGINE",
            start_time=0,
        )
        tall = OverlayBox(
            0.1,
            0.24,
            0.55,
            0.16,
            source_text="CAR ENGINE",
            start_time=0,
        )
        segment = TranslationSegment(
            start=0,
            end=20,
            overlays=[tall, compact],
        )

        active = self.task._active_boxes(segment, 1)

        self.assertEqual(active, [compact])

    def test_punctuation_and_whitespace_vote_without_splitting_track(self):
        for timestamp, text in enumerate(
            ["SUSPENSION SYSTEMS,", "SUSPENSIONSYSTEMS",
             "SUSPENSION SYSTEMS,", "SUSPENSIONSYSTEMS",
             "SUSPENSION SYSTEMS,"],
            1,
        ):
            self.task._merge_detections(self.segment, [detection(text)], timestamp)

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(self.segment.overlays[0].source_text, "SUSPENSION SYSTEMS,")

    def test_tied_votes_keep_current_result(self):
        for timestamp, text in enumerate(
            ["HELLO,", "HELLO", "HELLO", "HELLO,", "HELLO,"], 1,
        ):
            self.task._merge_detections(self.segment, [detection(text)], timestamp)
            expected = ["HELLO,", "HELLO,", "HELLO", "HELLO", "HELLO,"][timestamp - 1]
            self.assertEqual(self.segment.overlays[0].source_text, expected)

    def test_whitespace_and_punctuation_vote_independently(self):
        for timestamp, text in enumerate(
            ["A B", "A,B", "A B", "A,B", "A, B"], 1,
        ):
            self.task._merge_detections(self.segment, [detection(text)], timestamp)

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(self.segment.overlays[0].source_text, "A, B")

    def test_unicode_punctuation_matches_but_symbols_remain_significant(self):
        self.task._merge_detections(self.segment, [detection("中文，语言！")], 1)
        self.task._merge_detections(self.segment, [detection("中文语言")], 2)
        self.assertEqual(len(self.segment.overlays), 1)
        self.task._merge_detections(self.segment, [detection("中文+语言")], 3)
        self.assertEqual(len(self.segment.overlays), 2)

    def test_punctuation_alternatives_compete_with_absence(self):
        for timestamp, text in enumerate(
            ["HELLO,", "HELLO.", "HELLO", "HELLO.", "HELLO,"], 1,
        ):
            self.task._merge_detections(self.segment, [detection(text)], timestamp)

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(self.segment.overlays[0].source_text, "HELLO.")

    def test_multiple_punctuation_positions_are_voted_separately(self):
        for timestamp, text in enumerate(
            ["HI?!", "HI?", "HI?!"], 1,
        ):
            self.task._merge_detections(self.segment, [detection(text)], timestamp)

        self.assertEqual(self.segment.overlays[0].source_text, "HI?!")

    def test_punctuation_only_results_do_not_merge_unrelated_text(self):
        self.task._merge_detections(self.segment, [detection(".")], 1)
        self.task._merge_detections(self.segment, [detection("!")], 2)
        self.assertEqual(len(self.segment.overlays), 2)

    def test_first_miss_resets_votes_for_new_track(self):
        self.task._merge_detections(self.segment, [detection("HELLO,")], 1)
        first_id = self.segment.overlays[0].overlay_id
        self.task._merge_detections(self.segment, [], 2)
        self.task._merge_detections(self.segment, [], 3)
        self.assertNotIn(first_id, self.task._ocr_text_votes)
        self.task._merge_detections(self.segment, [detection("HELLO")], 4)
        self.assertEqual(self.segment.overlays[1].source_text, "HELLO")
        self.assertEqual(self.task._ocr_text_votes[self.segment.overlays[1].overlay_id]["total"], 1)

    def test_match_inside_tolerance_keeps_initial_geometry(self):
        self.task._merge_detections(self.segment, [detection()], 1)
        original = self.segment.overlays[0].source_rect
        shifted = OverlayBox(
            0.104,
            0.102,
            0.2,
            0.1,
            source_text="ENGINE",
        )

        self.task._merge_detections(self.segment, [shifted], 2)

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(self.segment.overlays[0].source_rect, original)
        self.assertIsNone(self.segment.overlays[0].end_time)

    def test_refined_detection_does_not_replace_track_geometry(self):
        original = OverlayBox(
            0.1,
            0.2,
            0.4,
            0.2,
            source_text="HOWA",
        )
        refined = OverlayBox(
            0.12,
            0.22,
            0.3,
            0.15,
            source_text="HOWA",
        )
        setattr(refined, "_ocr_bounds_refined", True)

        self.task._merge_detections(self.segment, [original], 1)
        self.task._merge_detections(self.segment, [refined], 2)

        track = self.segment.overlays[0]
        self.assertEqual(track.source_rect, original.source_rect)
        self.assertFalse(getattr(track, "_ocr_bounds_refined", False))

        raw_again = OverlayBox(
            0.1,
            0.2,
            0.4,
            0.2,
            source_text="HOWA",
        )
        self.task._merge_detections(self.segment, [raw_again], 3)

        self.assertEqual(track.source_rect, original.source_rect)

    def test_matching_checks_vertical_bounds_before_horizontal_bounds(self):
        self.task._merge_detections(self.segment, [detection()], 1)
        shifted = OverlayBox(
            0.11,
            0.111,
            0.2,
            0.1,
            source_text="ENGINE",
        )

        self.task._merge_detections(self.segment, [shifted], 2)

        self.assertEqual(len(self.segment.overlays), 2)

    def test_punctuation_votes_do_not_expand_the_fixed_track_mask(self):
        self.task._merge_detections(self.segment, [detection("ENGINE")], 1)
        track = self.segment.overlays[0]
        original_y = track.source_y
        original_height = track.source_height
        self.task._merge_detections(
            self.segment,
            [OverlayBox(0.1, 0.1, 0.215, 0.1, source_text="ENGINE,")],
            2,
        )
        self.assertEqual(track.source_text, "ENGINE")
        self.assertAlmostEqual(track.source_width, 0.2)

        self.task._merge_detections(
            self.segment,
            [OverlayBox(0.1, 0.1, 0.215, 0.1, source_text="ENGINE,")],
            3,
        )

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(track.source_text, "ENGINE,")
        self.assertEqual(track.source_x, 0.1)
        self.assertAlmostEqual(track.source_width, 0.2)
        self.assertEqual(track.source_y, original_y)
        self.assertEqual(track.source_height, original_height)

    def test_edge_punctuation_change_can_use_trimmed_core_box(self):
        self.task._merge_detections(
            self.segment,
            [OverlayBox(0.1, 0.1, 0.2, 0.1, source_text="ENGINE!")],
            1,
        )
        track = self.segment.overlays[0]
        self.task._merge_detections(
            self.segment,
            [OverlayBox(0.1, 0.1, 0.215, 0.1, source_text="ENGINE,")],
            2,
        )

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertAlmostEqual(track.source_width, 0.2)

    def test_punctuation_inside_expansion_tolerance_does_not_expand_track(self):
        self.task.repair_expansion_pixels = 2
        self.task._merge_detections(self.segment, [detection()], 1)
        track = self.segment.overlays[0]
        within_two_pixels = OverlayBox(
            0.1,
            0.1,
            0.201,
            0.1,
            source_text="ENGINE,",
        )

        self.task._merge_detections(
            self.segment, [within_two_pixels], 2
        )

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(track.source_width, 0.2)

    def test_separator_extension_up_to_one_character_width_keeps_fixed_mask(self):
        self.task.repair_expansion_pixels = 2
        self.task._merge_detections(self.segment, [detection()], 1)
        track = self.segment.overlays[0]
        one_character_extension = OverlayBox(
            0.1,
            0.1,
            0.23533333333333334,
            0.1,
            source_text="ENGINE,",
        )

        self.task._merge_detections(
            self.segment, [one_character_extension], 2
        )

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(track.source_width, detection().source_width)

    def test_separator_extension_over_one_character_width_starts_new_track(self):
        self.task.repair_expansion_pixels = 2
        self.task._merge_detections(self.segment, [detection()], 1)
        over_one_character = OverlayBox(
            0.1,
            0.1,
            0.236,
            0.1,
            source_text="ENGINE,",
        )

        self.task._merge_detections(
            self.segment, [over_one_character], 2
        )

        self.assertEqual(len(self.segment.overlays), 2)

    def test_separator_extension_still_requires_a_stable_horizontal_edge(self):
        self.task._merge_detections(self.segment, [detection("ENGINE")], 1)
        shifted = OverlayBox(
            0.125,
            0.1,
            0.215,
            0.1,
            source_text="ENGINE,",
        )

        self.task._merge_detections(self.segment, [shifted], 2)

        self.assertEqual(len(self.segment.overlays), 2)

    def test_shared_track_match_allows_only_explained_separator_extension(self):
        anchor = detection("ENGINE").source_rect

        matches, needs_trim = _track_rect_matches_detection(
            anchor,
            "ENGINE",
            OverlayBox(
                0.1,
                0.1,
                0.235,
                0.1,
                source_text="ENGINE,",
            ).source_rect,
            "ENGINE,",
            2,
            1000,
            1000,
        )
        self.assertTrue(matches)
        self.assertTrue(needs_trim)

        matches, needs_trim = _track_rect_matches_detection(
            anchor,
            "ENGINE",
            OverlayBox(
                0.1,
                0.1,
                0.235,
                0.1,
                source_text="ENGINE",
            ).source_rect,
            "ENGINE",
            2,
            1000,
            1000,
        )
        self.assertFalse(matches)
        self.assertFalse(needs_trim)

    def test_leading_punctuation_is_trimmed_for_match_and_kept_in_box(self):
        self.task._merge_detections(self.segment, [detection("ENGINE")], 1)
        leading_punctuation = OverlayBox(
            0.085,
            0.1,
            0.215,
            0.1,
            source_text=",ENGINE",
        )

        self.task._merge_detections(
            self.segment, [leading_punctuation], 2
        )

        self.assertEqual(len(self.segment.overlays), 1)
        track = self.segment.overlays[0]
        self.assertAlmostEqual(track.source_x, 0.1)
        self.assertAlmostEqual(track.source_width, 0.2)
        self.assertEqual(track.source_text, "ENGINE")
        self.task._merge_detections(
            self.segment,
            [leading_punctuation],
            3,
        )
        self.assertEqual(track.source_text, ",ENGINE")

    def test_unpunctuated_detection_matches_anchor_with_trailing_punctuation(self):
        self.task._merge_detections(
            self.segment,
            [OverlayBox(0.1, 0.1, 0.215, 0.1, source_text="ENGINE,")],
            1,
        )
        self.task._merge_detections(
            self.segment, [detection("ENGINE")], 2
        )

        self.assertEqual(len(self.segment.overlays), 1)

    def test_separator_extension_over_character_width_starts_new_track(self):
        self.task._merge_detections(self.segment, [detection("ENGINE")], 1)
        excessively_wide = OverlayBox(
            0.1,
            0.1,
            0.35,
            0.1,
            source_text="ENGINE,",
        )

        self.task._merge_detections(
            self.segment, [excessively_wide], 2
        )

        self.assertEqual(len(self.segment.overlays), 2)

    def test_longer_frame_without_separator_vote_does_not_resize_track(self):
        self.task._merge_detections(self.segment, [detection("ENGINE")], 1)
        track = self.segment.overlays[0]
        self.task._merge_detections(
            self.segment,
            [OverlayBox(0.1, 0.1, 0.208, 0.1, source_text="ENGINE")],
            2,
        )

        self.assertEqual(track.source_width, 0.2)

    def test_expanded_width_does_not_move_the_original_match_anchor(self):
        self.task._merge_detections(self.segment, [detection("ENGINE")], 1)
        self.task._merge_detections(
            self.segment,
            [OverlayBox(0.1, 0.1, 0.208, 0.1, source_text="ENGINE,")],
            2,
        )
        self.task._merge_detections(
            self.segment,
            [OverlayBox(0.1, 0.1, 0.208, 0.1, source_text="ENGINE,")],
            3,
        )
        outside_original_tolerance = OverlayBox(
            0.1,
            0.1,
            0.3111,
            0.1,
            source_text="ENGINE,",
        )

        self.task._merge_detections(
            self.segment, [outside_original_tolerance], 4
        )

        self.assertEqual(len(self.segment.overlays), 2)

    def test_match_on_full_pixel_boundary_keeps_initial_geometry(self):
        self.task._merge_detections(self.segment, [detection()], 1)
        original = self.segment.overlays[0].source_rect
        on_boundary = OverlayBox(
            0.09,
            0.09,
            0.22,
            0.12,
            source_text="ENGINE",
        )

        self.task._merge_detections(self.segment, [on_boundary], 2)

        self.assertEqual(len(self.segment.overlays), 1)
        self.assertEqual(self.segment.overlays[0].source_rect, original)

    def test_match_outside_tolerance_starts_a_new_track(self):
        self.task._merge_detections(self.segment, [detection()], 1)
        original = self.segment.overlays[0].source_rect
        shifted = OverlayBox(
            0.1101,
            0.1,
            0.2,
            0.1,
            source_text="ENGINE",
        )

        self.task._merge_detections(self.segment, [shifted], 2)

        self.assertEqual(len(self.segment.overlays), 2)
        self.assertEqual(self.segment.overlays[0].source_rect, original)
        self.assertEqual(self.segment.overlays[1].start_time, 2)
        self.assertEqual(
            self.segment.overlays[1].source_rect,
            shifted.source_rect,
        )

    def test_reappearance_after_first_miss_creates_new_track(self):
        self.task._merge_detections(self.segment, [detection()], 1)
        self.task._merge_detections(self.segment, [], 2)
        self.task._merge_detections(self.segment, [], 3)
        self.task._merge_detections(self.segment, [detection()], 4)
        self.assertEqual(len(self.segment.overlays), 2)
        self.assertEqual(self.segment.overlays[0].end_time, 2)
        self.assertEqual(self.segment.overlays[1].start_time, 4)

    def test_checkpoint_preserves_track_end_at_first_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                repair_expansion_pixels=10,
            )
            task._merge_detections(task.segments[0], [detection()], 1)
            task._merge_detections(task.segments[0], [], 2)
            task._save_checkpoint(3)
            resumed = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                repair_expansion_pixels=10,
            )
            resumed._load_checkpoint(None)
            resumed._merge_detections(resumed.segments[0], [], 3)
            self.assertEqual(resumed.segments[0].overlays[0].end_time, 2)

    def test_explicit_start_time_ignores_saved_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            checkpoint.write_text("{invalid", encoding="utf-8")
            segment = TranslationSegment(
                start=0,
                end=20,
                overlays=[detection()],
            )
            task = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                start_time=4.25,
            )

            task._load_checkpoint(None)

            self.assertEqual(task._resume_time, 4.25)
            self.assertEqual(task.segments[0].overlays, [])

    def test_interruption_checkpoint_does_not_skip_next_segment_start(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segments = [
                TranslationSegment(start=0, end=10),
                TranslationSegment(start=10, end=20),
            ]
            task = TextRemovalScanTask(
                str(video),
                segments,
                str(checkpoint),
            )
            with patch.object(
                task,
                "isInterruptionRequested",
                return_value=True,
            ):
                self.assertTrue(
                    task._stop_if_interrupted(
                        10.35,
                        10.0,
                        0.0,
                        -1e9,
                        None,
                    )
                )

            resumed = TextRemovalScanTask(
                str(video),
                segments,
                str(checkpoint),
            )
            resumed._load_checkpoint(None)
            next_segment_start = max(
                resumed.segments[1].start,
                resumed._resume_time,
            )
            self.assertEqual(resumed._resume_time, 10.0)
            self.assertEqual(next_segment_start, 10.0)

    def test_interrupted_scan_resumes_at_the_next_segment_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            frames = [
                np.zeros((24, 32, 3), dtype=np.uint8)
                for _ in range(11)
            ]

            class Capture:
                def __init__(self, _path):
                    self.frame_index = 0
                    self.last_read_index = 0

                def isOpened(self):
                    return True

                def get(self, prop):
                    if prop == cv2.CAP_PROP_FPS:
                        return 10.0
                    if prop == cv2.CAP_PROP_FRAME_COUNT:
                        return len(frames)
                    if prop == cv2.CAP_PROP_FRAME_WIDTH:
                        return 32
                    if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                        return 24
                    if prop == cv2.CAP_PROP_POS_FRAMES:
                        return self.frame_index
                    if prop == cv2.CAP_PROP_POS_MSEC:
                        return self.last_read_index * 100.0
                    return 0.0

                def set(self, prop, value):
                    if prop == cv2.CAP_PROP_POS_MSEC:
                        self.frame_index = round(value / 100.0)
                    elif prop == cv2.CAP_PROP_POS_FRAMES:
                        self.frame_index = int(value)
                    return True

                def read(self):
                    if self.frame_index >= len(frames):
                        return False, None
                    self.last_read_index = self.frame_index
                    self.frame_index += 1
                    return True, frames[self.last_read_index].copy()

                def release(self):
                    pass

            segments = [
                TranslationSegment(start=0.0, end=0.5),
                TranslationSegment(start=0.5, end=1.0),
            ]

            def make_task(
                path,
                task_segments=None,
                start_time=None,
                **task_options,
            ):
                return TextRemovalScanTask(
                    str(video),
                    segments if task_segments is None else task_segments,
                    str(path),
                    sample_interval=0.2,
                    ocr_fallback_interval=10.0,
                    repair_preview_enabled=False,
                    start_time=start_time,
                    **task_options,
                )

            def run_task(task, timestamps, interrupt_at=None):
                interruption = {"requested": False}

                def on_preview(
                    _original,
                    _detections,
                    _repaired,
                    timestamp,
                    _diagnostics,
                    _components,
                ):
                    timestamps.append(round(timestamp, 3))
                    if (
                        interrupt_at is not None
                        and timestamp >= interrupt_at
                    ):
                        interruption["requested"] = True

                task.preview_frame.connect(on_preview)
                with patch.object(
                    task,
                    "isInterruptionRequested",
                    side_effect=lambda: interruption["requested"],
                ):
                    task.run()

            def fake_boxes(*args, **kwargs):
                timestamp = kwargs.get(
                    "timestamp",
                    args[3] if len(args) > 3 else 0.0,
                )
                if round(timestamp, 3) in {0.0, 0.5}:
                    return [detection()]
                return []

            def track_signatures(task):
                return [
                    (
                        segment.start,
                        segment.end,
                        sorted(
                            (
                                box.source_text,
                                box.start_time,
                                box.end_time,
                                box.source_rect,
                            )
                            for box in segment.overlays
                        ),
                    )
                    for segment in task.segments
                ]

            uninterrupted_timestamps = []
            interrupted_timestamps = []
            resumed_timestamps = []
            mid_segment = [TranslationSegment(start=0.0, end=1.0)]
            mid_baseline_timestamps = []
            mid_interrupted_timestamps = []
            mid_resumed_timestamps = []
            requested_start_timestamps = []
            mid_checkpoint = Path(directory) / "mid-checkpoint.json"
            with (
                patch(
                    "manual_video_trans.ocr_removal.cv2.VideoCapture",
                    Capture,
                ),
                patch(
                    "manual_video_trans.ocr_removal._run_removal_ocr",
                    return_value=([], False),
                ),
                patch(
                    "manual_video_trans.ocr_removal._boxes_from_ocr",
                    side_effect=fake_boxes,
                ),
            ):
                baseline_task = make_task(
                    Path(directory) / "baseline.json"
                )
                run_task(
                    baseline_task,
                    uninterrupted_timestamps,
                )
                interrupted_task = make_task(checkpoint)
                run_task(
                    interrupted_task,
                    interrupted_timestamps,
                    interrupt_at=0.4,
                )
                saved = json.loads(
                    checkpoint.read_text(encoding="utf-8")
                )
                resumed_task = make_task(checkpoint)
                run_task(resumed_task, resumed_timestamps)
                mid_baseline_task = make_task(
                    Path(directory) / "mid-baseline.json",
                    mid_segment,
                )
                run_task(
                    mid_baseline_task,
                    mid_baseline_timestamps,
                )
                requested_start_task = make_task(
                    Path(directory) / "requested-start.json",
                    mid_segment,
                    start_time=0.6,
                )
                run_task(
                    requested_start_task,
                    requested_start_timestamps,
                )
                run_task(
                    make_task(mid_checkpoint, mid_segment),
                    mid_interrupted_timestamps,
                    interrupt_at=0.4,
                )
                mid_saved = json.loads(
                    mid_checkpoint.read_text(encoding="utf-8")
                )
                mid_resumed_task = make_task(
                    mid_checkpoint,
                    mid_segment,
                    ocr_foreground_difference=55.0,
                )
                run_task(
                    mid_resumed_task,
                    mid_resumed_timestamps,
                )

            self.assertEqual(saved["next_time"], 0.5)
            expected_second_segment = [
                timestamp
                for timestamp in uninterrupted_timestamps
                if timestamp >= 0.5
            ]
            self.assertEqual(
                resumed_timestamps,
                expected_second_segment,
            )
            self.assertEqual(
                interrupted_timestamps,
                [0.0, 0.2, 0.4],
            )
            self.assertEqual(
                requested_start_timestamps,
                [0.6, 0.8],
            )
            self.assertEqual(
                track_signatures(resumed_task),
                track_signatures(baseline_task),
            )
            self.assertAlmostEqual(mid_saved["next_time"], 0.6)
            self.assertEqual(mid_saved["last_ocr_time"], 0.0)
            self.assertEqual(mid_saved["last_ocr_frame"], 0)
            self.assertTrue(mid_resumed_task._checkpoint_parameters_changed)
            self.assertEqual(mid_resumed_task._resume_last_ocr_time, 0.0)
            self.assertEqual(mid_resumed_task._resume_last_ocr_frame, 0)
            self.assertEqual(
                mid_resumed_timestamps,
                [
                    timestamp
                    for timestamp in mid_baseline_timestamps
                    if timestamp >= 0.6
                ],
            )
            self.assertEqual(
                track_signatures(mid_resumed_task),
                track_signatures(mid_baseline_task),
            )

    def test_checkpoint_preserves_vote_counts_and_tie_behavior(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(str(video), [segment], str(checkpoint))
            task.frame_width = task.frame_height = 1000
            task._merge_detections(task.segments[0], [detection("HELLO,")], 1)
            task._merge_detections(task.segments[0], [detection("HELLO")], 2)
            task._save_checkpoint(3)

            resumed = TextRemovalScanTask(str(video), [segment], str(checkpoint))
            resumed.frame_width = resumed.frame_height = 1000
            resumed._load_checkpoint(None)
            self.assertEqual(resumed.segments[0].overlays[0].source_text, "HELLO,")
            resumed._merge_detections(resumed.segments[0], [detection("HELLO")], 3)
            self.assertEqual(resumed.segments[0].overlays[0].source_text, "HELLO")

    def test_checkpoint_preserves_original_anchor_after_width_expansion(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                repair_expansion_pixels=10,
            )
            task.frame_width = task.frame_height = 1000
            task._merge_detections(task.segments[0], [detection("ENGINE")], 1)
            task._merge_detections(
                task.segments[0],
                [OverlayBox(0.1, 0.1, 0.208, 0.1, source_text="ENGINE,")],
                2,
            )
            task._merge_detections(
                task.segments[0],
                [OverlayBox(0.1, 0.1, 0.208, 0.1, source_text="ENGINE,")],
                3,
            )
            task._save_checkpoint(4)

            resumed = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                repair_expansion_pixels=10,
            )
            resumed.frame_width = resumed.frame_height = 1000
            resumed._load_checkpoint(None)
            resumed._merge_detections(
                resumed.segments[0],
                [
                    OverlayBox(
                        0.1,
                        0.1,
                        0.3111,
                        0.1,
                        source_text="ENGINE,",
                    )
                ],
                4,
            )

            self.assertEqual(len(resumed.segments[0].overlays), 2)

    def test_legacy_checkpoint_without_votes_remains_resumable(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(str(video), [segment], str(checkpoint))
            task._merge_detections(task.segments[0], [detection("HELLO,")], 1)
            task._save_checkpoint(2)
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            saved.pop("ocr_text_votes")
            checkpoint.write_text(json.dumps(saved), encoding="utf-8")

            resumed = TextRemovalScanTask(str(video), [segment], str(checkpoint))
            resumed.frame_width = resumed.frame_height = 1000
            resumed._load_checkpoint(None)
            resumed._merge_detections(resumed.segments[0], [detection("HELLO")], 2)
            self.assertEqual(resumed._resume_time, 2)
            self.assertEqual(resumed.segments[0].overlays[0].source_text, "HELLO,")

    def test_checkpoint_resumes_with_changed_similarity_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(str(video), [segment], str(checkpoint))
            task._merge_detections(task.segments[0], [detection()], 1)
            task._save_checkpoint(3)

            changed_settings = ImageSimilaritySettings(
                color_delta_percent=5.0,
            )
            resumed = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                similarity_settings=changed_settings,
            )
            resumed._load_checkpoint(None)

            self.assertEqual(resumed._resume_time, 3)
            self.assertTrue(resumed._checkpoint_parameters_changed)
            self.assertEqual(len(resumed.segments[0].overlays), 1)
            self.assertEqual(resumed._ocr_text_votes, {})

    def test_checkpoint_resumes_with_changed_segment_processing_options(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            original_segment = TranslationSegment(start=0, end=20)
            original = TextRemovalScanTask(
                str(video),
                [original_segment],
                str(checkpoint),
            )
            original._merge_detections(
                original.segments[0],
                [detection()],
                1,
            )
            original._save_checkpoint(3)

            changed_segment = TranslationSegment(
                start=0,
                end=20,
                text_processing_mode="character",
            )
            resumed = TextRemovalScanTask(
                str(video),
                [changed_segment],
                str(checkpoint),
            )
            resumed._load_checkpoint(None)

            self.assertEqual(resumed._resume_time, 3)
            self.assertTrue(resumed._checkpoint_parameters_changed)
            self.assertEqual(
                resumed.segments[0].text_processing_mode,
                "character",
            )
            self.assertEqual(len(resumed.segments[0].overlays), 1)

    def test_incompatible_checkpoint_does_not_silently_restart_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            original = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
            )
            original._save_checkpoint(3.0, segment_start=0.0)
            video.write_text("replaced video", encoding="utf-8")

            resumed = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
            )
            failures = []
            resumed.failed.connect(failures.append)
            capture = Mock()
            capture.isOpened.return_value = True
            capture.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FPS: 10.0,
                cv2.CAP_PROP_FRAME_COUNT: 200,
                cv2.CAP_PROP_FRAME_WIDTH: 32,
                cv2.CAP_PROP_FRAME_HEIGHT: 24,
            }[prop]

            with patch(
                "manual_video_trans.ocr_removal.cv2.VideoCapture",
                return_value=capture,
            ):
                resumed.run()

            self.assertEqual(len(failures), 1)
            self.assertIn("视频文件已更换或修改", failures[0])
            self.assertIn("扫描未启动", failures[0])
            self.assertTrue(checkpoint.is_file())
            capture.read.assert_not_called()
            capture.set.assert_not_called()
            capture.release.assert_called_once()

    def test_checkpoint_resumes_with_changed_expansion(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                repair_expansion_pixels=10,
            )
            task._merge_detections(task.segments[0], [detection()], 1)
            task._save_checkpoint(3)

            resumed = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                repair_expansion_pixels=8,
            )
            resumed._load_checkpoint(None)

            self.assertEqual(resumed._resume_time, 3)
            self.assertTrue(resumed._checkpoint_parameters_changed)
            self.assertEqual(len(resumed.segments[0].overlays), 1)

    def test_checkpoint_resumes_with_changed_ocr_box_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                ocr_box_expansion_percent=10.0,
            )
            task._merge_detections(task.segments[0], [detection()], 1)
            task._save_checkpoint(3)

            resumed = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                ocr_box_expansion_percent=12.0,
            )
            resumed._load_checkpoint(None)

            self.assertEqual(resumed._resume_time, 3)
            self.assertTrue(resumed._checkpoint_parameters_changed)
            self.assertEqual(len(resumed.segments[0].overlays), 1)

    def test_checkpoint_resumes_with_changed_foreground_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                ocr_foreground_difference=42.0,
            )
            task._merge_detections(task.segments[0], [detection()], 1)
            task._save_checkpoint(3)

            resumed = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                ocr_foreground_difference=55.0,
            )
            resumed._load_checkpoint(None)

            self.assertEqual(resumed._resume_time, 3)
            self.assertTrue(resumed._checkpoint_parameters_changed)
            self.assertEqual(len(resumed.segments[0].overlays), 1)

    def test_checkpoint_resumes_with_changed_cluster_radius(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                ocr_foreground_cluster_radius=20.0,
            )
            task._merge_detections(task.segments[0], [detection()], 1)
            task._save_checkpoint(3)

            resumed = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                ocr_foreground_cluster_radius=30.0,
            )
            resumed._load_checkpoint(None)

            self.assertEqual(resumed._resume_time, 3)
            self.assertTrue(resumed._checkpoint_parameters_changed)
            self.assertEqual(len(resumed.segments[0].overlays), 1)

    def test_checkpoint_resumes_with_changed_mask_growth_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                ocr_mask_growth_adjacent_difference=80.0,
                ocr_mask_growth_text_difference=80.0,
            )
            task._merge_detections(task.segments[0], [detection()], 1)
            task._save_checkpoint(3)

            resumed = TextRemovalScanTask(
                str(video),
                [segment],
                str(checkpoint),
                ocr_mask_growth_adjacent_difference=60.0,
                ocr_mask_growth_text_difference=80.0,
            )
            resumed._load_checkpoint(None)

            self.assertEqual(resumed._resume_time, 3)
            self.assertTrue(resumed._checkpoint_parameters_changed)
            self.assertEqual(len(resumed.segments[0].overlays), 1)

    def test_old_checkpoint_does_not_restore_predicted_end_times(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video"
            video.touch()
            checkpoint = Path(directory) / "checkpoint.json"
            segment = TranslationSegment(start=0, end=20)
            task = TextRemovalScanTask(str(video), [segment], str(checkpoint))
            task._merge_detections(task.segments[0], [detection()], 1)
            task._save_checkpoint(3)
            old_checkpoint = json.loads(checkpoint.read_text(encoding="utf-8"))
            old_checkpoint.pop("tracking_version")
            checkpoint.write_text(json.dumps(old_checkpoint), encoding="utf-8")
            resumed = TextRemovalScanTask(str(video), [segment], str(checkpoint))
            resumed._load_checkpoint(None)
            self.assertEqual(resumed._resume_time, 0)
            self.assertEqual(resumed.segments[0].overlays, [])

    def test_segment_completion_closes_open_tracks(self):
        self.task._merge_detections(self.segment, [detection()], 1)
        self.task._finish_segment_tracks(self.segment, 20)
        box = self.segment.overlays[0]
        self.assertEqual(box.end_time, 20)


class ExportTimestampTests(unittest.TestCase):
    def test_export_uses_source_frame_timestamps(self):
        class Capture:
            def __init__(self, _path):
                self.index = -1

            def isOpened(self):
                return True

            def read(self):
                self.index += 1
                return True, np.zeros((2, 2, 3), dtype=np.uint8)

            def get(self, _key):
                return [28666.6667, 28733.3333][self.index]

            def release(self):
                pass

        class Process:
            def __init__(self, *_args, **_kwargs):
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO()

            def wait(self):
                return 0

        segment = TranslationSegment(
            start=28.7,
            end=29,
            overlays=[OverlayBox(0, 0, 1, 1, start_time=28.7, end_time=29)],
        )
        task = exporter.ExportTask("", "", "", 2, 2, 30, [segment])
        with (
            patch.object(exporter.cv2, "VideoCapture", Capture),
            patch.object(exporter.subprocess, "Popen", Process),
            patch.object(exporter, "repair_frame", side_effect=lambda frame, *_a, **_k: frame) as repair,
        ):
            code, _error = task._run_frame_pipeline([], [segment], {}, 15, 2, 2, 2)
        self.assertEqual(code, 0)
        self.assertEqual(repair.call_count, 1)


class RepairMaskTests(unittest.TestCase):
    def test_expansion_normalizes_to_integer_pixels(self):
        self.assertEqual(normalize_repair_expansion_pixels(1), 1)
        self.assertEqual(normalize_repair_expansion_pixels(1.6), 2)
        self.assertEqual(normalize_repair_expansion_pixels(1000), 64)
        self.assertEqual(DEFAULT_REPAIR_EXPANSION_PIXELS, 2)

    def test_repair_preview_obeys_enabled_state_and_video_interval(self):
        self.assertFalse(repair_preview_is_due(False, 2.0, None, 1.0))
        self.assertTrue(repair_preview_is_due(True, 2.0, None, 1.0))
        self.assertFalse(repair_preview_is_due(True, 2.9, 2.0, 1.0))
        self.assertTrue(repair_preview_is_due(True, 3.0, 2.0, 1.0))
        self.assertTrue(repair_preview_is_due(True, 2.1, 2.0, 0.0))
        self.assertTrue(
            repair_preview_is_due(True, 2.1, 2.0, 10.0, force=True)
        )
        self.assertFalse(
            repair_preview_is_due(False, 2.1, 2.0, 10.0, force=True)
        )
        self.assertEqual(normalize_repair_preview_interval_seconds(0), 0.0)
        self.assertEqual(
            normalize_repair_preview_interval_seconds(100),
            60.0,
        )
        self.assertEqual(DEFAULT_REPAIR_PREVIEW_INTERVAL_SECONDS, 1.0)

    def test_one_pixel_expansion_grows_each_edge_by_one_pixel(self):
        box = OverlayBox(x=0.2, y=0.2, width=0.5, height=0.2)

        rect = repair_region_rect(
            box,
            100,
            100,
            LOCAL_REPAIR,
            RECTANGLE_MASK,
            expansion_pixels=1,
        )

        self.assertEqual(rect, (19, 19, 71, 41))

    def test_expansion_adds_pixels_to_each_edge(self):
        box = OverlayBox(
            x=0.2,
            y=0.2,
            width=0.5,
            height=0.2,
        )

        rect = repair_region_rect(
            box,
            100,
            100,
            LOCAL_REPAIR,
            RECTANGLE_MASK,
            expansion_pixels=10,
        )

        self.assertEqual(rect, (10, 10, 80, 50))

    def test_expansion_is_clipped_at_frame_edges(self):
        box = OverlayBox(
            x=0,
            y=0,
            width=0.1,
            height=0.1,
        )

        rect = repair_region_rect(
            box,
            100,
            100,
            LOCAL_REPAIR,
            RECTANGLE_MASK,
            expansion_pixels=3,
        )

        self.assertEqual(rect, (0, 0, 13, 13))

    def test_local_repair_does_not_extend_to_matching_color_outside_box(self):
        frame = np.full((64, 64, 3), (0, 0, 180), dtype=np.uint8)
        frame[30, 8:56] = (255, 255, 255)
        box = OverlayBox(
            x=25 / 64,
            y=28 / 64,
            width=14 / 64,
            height=5 / 64,
            source_text="TEXT",
            text_color=(255, 255, 255),
        )

        repaired = repair_frame(
            frame,
            [box],
            LOCAL_REPAIR,
            mask_mode=RECTANGLE_MASK,
            expansion_pixels=0,
        )

        antialiased_repair_bounds = np.zeros(frame.shape[:2], dtype=bool)
        antialiased_repair_bounds[26:35, 23:41] = True
        np.testing.assert_array_equal(
            repaired[~antialiased_repair_bounds],
            frame[~antialiased_repair_bounds],
        )
        self.assertFalse(
            np.array_equal(repaired[30, 25:39], frame[30, 25:39])
        )
        self.assertTrue(np.any(repaired[30, 23:25] != frame[30, 23:25]))


if __name__ == "__main__":
    unittest.main()
