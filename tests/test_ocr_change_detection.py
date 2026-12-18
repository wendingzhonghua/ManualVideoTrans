import unittest

import cv2
import numpy as np

from manual_video_trans.image_similarity import ImageSimilaritySettings
from manual_video_trans.models import OverlayBox
from manual_video_trans.ocr_removal import _OCRFrameChangeGate


class OCRFrameChangeGateTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.zeros((100, 100, 3), dtype=np.uint8)
        self.reference_gray = cv2.cvtColor(
            self.reference,
            cv2.COLOR_BGR2GRAY,
        )
        self.gate = _OCRFrameChangeGate()
        first = self.gate.evaluate(
            self.reference,
            self.reference_gray,
            [],
        )
        self.assertTrue(first["triggered"])
        self.gate.mark_baseline(self.reference, self.reference_gray)

    def _evaluate(self, frame, recognized_boxes=None, exclusions=None):
        return self.gate.evaluate(
            frame,
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            recognized_boxes or [],
            exclusions or [],
        )

    def test_identical_frames_do_not_create_change_candidate(self):
        result = self._evaluate(self.reference.copy())

        self.assertFalse(result["triggered"])
        self.assertFalse(result["candidate"])
        self.assertEqual(result["changed_pixel_count"], 0)

    def test_single_sample_change_triggers_immediately(self):
        changed = self.reference.copy()
        changed[20:24, 30:34, 0] = 13

        result = self._evaluate(changed)

        self.assertTrue(result["triggered"])
        self.assertEqual(result["reason"], "pixel_change_threshold")
        self.assertEqual(len(result["changed_components"]), 1)
        self.assertEqual(
            result["changed_components"][0][1:],
            (16, 0.16, 13 / 255 * 100, 13 / 255 * 100, True),
        )

    def test_hiding_change_visuals_keeps_core_ocr_trigger(self):
        changed = self.reference.copy()
        changed[20:24, 30:34, 0] = 13

        result = self.gate.evaluate(
            changed,
            cv2.cvtColor(changed, cv2.COLOR_BGR2GRAY),
            [],
            include_display_components=False,
            include_key_differences=False,
        )

        self.assertTrue(result["triggered"])
        self.assertEqual(result["reason"], "pixel_change_threshold")
        self.assertEqual(result["changed_pixel_count"], 16)
        self.assertEqual(result["changed_components"], ())

    def test_hiding_key_blocks_keeps_change_contours_without_extrema(self):
        changed = self.reference.copy()
        changed[20:24, 30:34, 0] = 13

        result = self.gate.evaluate(
            changed,
            cv2.cvtColor(changed, cv2.COLOR_BGR2GRAY),
            [],
            include_display_components=True,
            include_key_differences=False,
        )

        self.assertTrue(result["triggered"])
        self.assertEqual(len(result["changed_components"]), 1)
        self.assertEqual(
            result["changed_components"][0][1:],
            (16, 0.16, 0.0, 0.0, False),
        )

    def test_trigger_shows_smallest_and_smallest_over_single_component_limit(self):
        changed = self.reference.copy()
        changed[10, 10:12, 0] = 13
        changed[20, 20:25, 0] = 13
        changed[30, 30:40, 0] = 13
        changed[40, 40:60, 0] = 13

        result = self._evaluate(changed)

        self.assertTrue(result["triggered"])
        self.assertEqual(result["reason"], "pixel_change_threshold")
        self.assertEqual(len(result["changed_components"]), 4)
        self.assertEqual(
            [
                component[1:]
                for component in sorted(
                    result["changed_components"],
                    key=lambda component: component[1],
                )
            ],
            [
                (2, 0.02, 13 / 255 * 100, 13 / 255 * 100, True),
                (5, 0.05, 13 / 255 * 100, 13 / 255 * 100, False),
                (10, 0.1, 13 / 255 * 100, 13 / 255 * 100, False),
                (20, 0.2, 13 / 255 * 100, 13 / 255 * 100, True),
            ],
        )

    def test_smallest_component_is_shown_when_no_component_exceeds_single_limit(self):
        self.gate = _OCRFrameChangeGate(
            ImageSimilaritySettings(
                max_single_component_percent=0.2,
                max_total_difference_percent=0.05,
            )
        )
        first = self.gate.evaluate(
            self.reference,
            self.reference_gray,
            [],
        )
        self.assertTrue(first["triggered"])
        self.gate.mark_baseline(self.reference, self.reference_gray)

        changed = self.reference.copy()
        changed[20:22, 30:35, 0] = 13
        result = self._evaluate(changed)

        self.assertTrue(result["triggered"])
        self.assertEqual(len(result["changed_components"]), 1)
        self.assertEqual(
            result["changed_components"][0][1:],
            (10, 0.1, 13 / 255 * 100, 13 / 255 * 100, True),
        )

    def test_transient_change_triggers_on_its_only_sample(self):
        changed = self.reference.copy()
        changed[20:24, 30:34, 0] = 13

        transient = self._evaluate(changed)
        self.assertTrue(transient["triggered"])

        unchanged = self._evaluate(self.reference.copy())
        self.assertFalse(unchanged["triggered"])
        self.assertFalse(unchanged["candidate"])

    def test_change_at_a_new_location_triggers_without_overlap_confirmation(self):
        first_location = self.reference.copy()
        first_location[20:24, 30:34, 0] = 13
        second_location = self.reference.copy()
        second_location[60:64, 70:74, 0] = 13

        first_result = self._evaluate(first_location)
        second_result = self._evaluate(second_location)

        self.assertTrue(first_result["triggered"])
        self.assertTrue(second_result["triggered"])

    def test_channel_threshold_and_global_ratio(self):
        above_threshold = self.reference.copy()
        above_threshold[:2, :5, 0] = 13
        result = self._evaluate(above_threshold)
        self.assertFalse(result["candidate"])
        self.assertEqual(result["changed_pixel_count"], 10)
        self.assertEqual(result["changed_pixel_ratio"], 0.001)

        self.gate.mark_baseline(self.reference, self.reference_gray)
        above_ratio = self.reference.copy()
        above_ratio[:1, :11, 0] = 13
        result = self._evaluate(above_ratio)
        self.assertTrue(result["candidate"])
        self.assertEqual(result["changed_pixel_count"], 11)
        self.assertEqual(result["changed_pixel_ratio"], 0.0011)

    def test_channel_change_below_twelve_does_not_count(self):
        changed = self.reference.copy()
        changed[20:24, 30:34, 0] = 11

        result = self._evaluate(changed)

        self.assertFalse(result["candidate"])
        self.assertEqual(result["changed_pixel_count"], 0)

    def test_channel_change_at_threshold_does_not_count(self):
        changed = self.reference.copy()
        changed[20:24, 30:34, 0] = 12

        result = self._evaluate(changed)

        self.assertFalse(result["candidate"])
        self.assertEqual(result["changed_pixel_count"], 0)

    def test_change_inside_recognized_box_is_excluded(self):
        changed = self.reference.copy()
        changed[20:24, 20:24, 0] = 12
        recognized_box = OverlayBox(
            x=0.2,
            y=0.2,
            width=0.04,
            height=0.04,
            source_text="TEXT",
        )

        result = self._evaluate(changed, [recognized_box])

        self.assertFalse(result["candidate"])
        self.assertEqual(result["changed_pixel_count"], 0)

    def test_ignored_region_is_excluded_from_pixel_change_comparison(self):
        ignored_region = {
            "x": 0.2,
            "y": 0.2,
            "width": 0.1,
            "height": 0.1,
        }
        changed = self.reference.copy()
        changed[20:30, 20:30, 0] = 13

        ignored_only = self._evaluate(
            changed,
            exclusions=[ignored_region],
        )
        self.assertFalse(ignored_only["candidate"])
        self.assertEqual(ignored_only["changed_pixel_count"], 0)

        changed[50:60, 50:62, 0] = 13
        mixed_changes = self._evaluate(
            changed,
            exclusions=[ignored_region],
        )
        self.assertTrue(mixed_changes["candidate"])
        self.assertEqual(mixed_changes["changed_pixel_count"], 120)
        self.assertEqual(len(mixed_changes["changed_components"]), 1)
        self.assertEqual(mixed_changes["changed_components"][0][1], 120)

    def test_ignored_region_does_not_trigger_recognized_box_contrast_check(self):
        changed = self.reference.copy()
        changed[20:30, 20:40] = 130
        recognized_box = OverlayBox(
            x=0.2,
            y=0.2,
            width=0.2,
            height=0.1,
            source_text="TEXT",
        )
        ignored_region = {
            "x": 0.2,
            "y": 0.2,
            "width": 0.2,
            "height": 0.1,
        }

        result = self._evaluate(
            changed,
            [recognized_box],
            [ignored_region],
        )

        self.assertFalse(result["candidate"])
        self.assertFalse(result["triggered"])
        self.assertEqual(result["changed_pixel_count"], 0)

    def test_recognized_box_contrast_increase_triggers_immediately(self):
        changed = self.reference.copy()
        changed[20:30, 20:40] = 130
        recognized_box = OverlayBox(
            x=0.2,
            y=0.2,
            width=0.2,
            height=0.1,
            source_text="TEXT",
        )

        candidate = self._evaluate(changed, [recognized_box])
        self.assertTrue(candidate["triggered"])
        self.assertEqual(
            candidate["reason"],
            "recognized_box_contrast_increase",
        )
        self.assertEqual(len(candidate["changed_components"]), 1)
        self.assertEqual(
            candidate["changed_components"][0][1:],
            (
                200,
                2.0,
                130 / 255 * 100,
                130 / 255 * 100,
                True,
            ),
        )


if __name__ == "__main__":
    unittest.main()
