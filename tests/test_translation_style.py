from unittest.mock import patch

import cv2
import numpy as np

from manual_video_trans.background_repair import estimate_text_style
from manual_video_trans.models import OverlayBox
from manual_video_trans.ocr_filters import (
    evaluate_ocr_quality,
    sample_ocr_background_pixels,
)


def test_translated_font_size_starts_at_detected_size():
    box = OverlayBox(x=0, y=0, width=1, height=1, font_size=22)

    assert box.translated_font_size == 22


def test_estimated_color_uses_high_contrast_glyph_cores():
    frame = np.full((60, 120, 3), 240, dtype=np.uint8)
    frame[27:34, 40:44] = (15, 15, 15)
    frame[25:27, 38:46] = (135, 135, 135)
    frame[34:36, 38:46] = (135, 135, 135)

    color, font_size = estimate_text_style(frame, 30, 20, 90, 40)

    assert max(color) <= 25
    assert font_size > 0


def test_text_color_background_sampling_skips_top_and_neighbor_text():
    frame = np.full((60, 100, 3), 20, dtype=np.uint8)
    frame[17:19, 20:80] = 255
    frame[20:40, 17:18] = 255
    rect = (20, 20, 80, 40)
    neighbor_rects = ((10, 20, 18, 40),)

    samples = sample_ocr_background_pixels(
        frame,
        rect,
        neighbor_rects=neighbor_rects,
        excluded_sides=("top",),
        min_samples=32,
    )

    assert len(samples) >= 32
    assert np.all(samples == 20)

    with patch(
        "manual_video_trans.background_repair.sample_ocr_background_pixels",
        wraps=sample_ocr_background_pixels,
    ) as sampler:
        estimate_text_style(
            frame,
            *rect,
            exclude_rects=neighbor_rects,
        )

    assert sampler.call_args.kwargs["neighbor_rects"] == neighbor_rects
    assert sampler.call_args.kwargs["excluded_sides"] == ("top",)


def test_text_color_estimation_ignores_overlapping_neighbor_glyphs():
    frame = np.full((60, 100, 3), 20, dtype=np.uint8)
    frame[24:36, 28:38] = (0, 0, 240)
    frame[22:38, 50:60] = (240, 240, 240)

    color, _font_size = estimate_text_style(
        frame,
        20,
        15,
        80,
        45,
        exclude_rects=((48, 18, 62, 42),),
    )

    assert color is not None
    assert color[0] >= 200
    assert color[1] <= 30
    assert color[2] <= 30


def test_white_text_estimation_ignores_saturated_scene_pixels():
    frame = np.full((120, 500, 3), (30, 30, 30), dtype=np.uint8)
    frame[20:110, 300:390] = (15, 25, 45)
    cv2.putText(
        frame,
        "HOW A",
        (20, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.5,
        (0, 0, 0),
        15,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "HOW A",
        (20, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.5,
        (255, 255, 255),
        7,
        cv2.LINE_AA,
    )

    color, _font_size = estimate_text_style(frame, 15, 25, 400, 105)

    assert min(color) >= 240


def test_saturated_glyph_color_is_still_estimated():
    frame = np.full((60, 180, 3), 120, dtype=np.uint8)
    cv2.putText(
        frame,
        "RED",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        7,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "RED",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 255),
        3,
        cv2.LINE_AA,
    )

    color, _font_size = estimate_text_style(frame, 15, 15, 160, 50)

    assert color[0] >= 240
    assert color[1] <= 20
    assert color[2] <= 20


def test_hollow_dark_text_on_split_background_uses_stroke_color():
    height, width = 100, 240
    y, x = np.indices((height, width))
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[x < 65 + y * 0.65] = (255, 255, 255)
    cv2.putText(
        frame,
        "GRAFFS",
        (25, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )

    x0, y0, x1, y1 = 20, 20, 220, 80
    text_color, _font_size = estimate_text_style(
        frame,
        x0,
        y0,
        x1,
        y1,
    )
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    quality = evaluate_ocr_quality(
        gray,
        (
            x0 / width,
            y0 / height,
            (x1 - x0) / width,
            (y1 - y0) / height,
        ),
        0.95,
        42.0,
        50.0,
        8,
        text_color=text_color,
        color_image_bgr=frame,
    )

    assert max(text_color) <= 80
    assert quality["contrast"] < 60


def test_translucent_outline_on_variable_background_avoids_extreme_score():
    height, width = 100, 260
    y, x = np.indices((height, width))
    gradient = np.clip(20 + 1.2 * x + 0.35 * y, 0, 255).astype(np.uint8)
    frame = np.repeat(gradient[:, :, np.newaxis], 3, axis=2)
    frame[:, 120:] = (220, 220, 220)
    frame[:, 120:180] = np.clip(
        150 + 60 * np.sin(y[:, 120:180] / 8),
        0,
        255,
    ).astype(np.uint8)[:, :, np.newaxis]

    text_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.putText(
        text_mask,
        "GRAFFS",
        (8, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        255,
        2,
        cv2.LINE_AA,
    )
    alpha = (text_mask.astype(np.float32) / 255.0 * 0.65)[:, :, np.newaxis]
    frame = np.clip(
        frame.astype(np.float32) * (1.0 - alpha) + 35.0 * alpha,
        0,
        255,
    ).astype(np.uint8)

    x0, y0, x1, y1 = 4, 25, 255, 80
    text_color, _font_size = estimate_text_style(
        frame,
        x0,
        y0,
        x1,
        y1,
    )
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    quality = evaluate_ocr_quality(
        gray,
        (
            x0 / width,
            y0 / height,
            (x1 - x0) / width,
            (y1 - y0) / height,
        ),
        0.95,
        42.0,
        50.0,
        8,
        text_color=text_color,
        color_image_bgr=frame,
    )

    assert quality["contrast"] < 42
