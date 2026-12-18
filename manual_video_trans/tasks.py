from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .background_repair import (
    estimate_text_style,
    find_neighbor_references,
)
from .models import OverlayBox
from .ocr_filters import (
    DEFAULT_OCR_MIN_CONFIDENCE_PERCENT,
    DEFAULT_OCR_MIN_CONTRAST,
    DEFAULT_OCR_MIN_TEXT_HEIGHT_PX,
    evaluate_ocr_quality,
    ocr_candidate_pixel_rectangles,
    normalize_ocr_excluded_strings,
    normalize_ocr_min_confidence_percent,
    normalize_ocr_min_contrast,
    normalize_ocr_min_text_height_px,
)
from .storage import LocalStore
from .translation import test_translation_connection, translate_text_batch


_OCR_ENGINES: dict[tuple[bool, str], object] = {}
_OCR_ENGINE_LOCK = Lock()
_OCR_INFERENCE_LOCK = Lock()
_DIRECTML_PROVIDER_AVAILABLE: bool | None = None
_DIRECTML_PROVIDER_LOCK = Lock()
_DIRECTML_FAILED_MODEL_PATHS: set[str] = set()


def directml_provider_available() -> bool:
    global _DIRECTML_PROVIDER_AVAILABLE
    if _DIRECTML_PROVIDER_AVAILABLE is not None:
        return _DIRECTML_PROVIDER_AVAILABLE

    with _DIRECTML_PROVIDER_LOCK:
        if _DIRECTML_PROVIDER_AVAILABLE is None:
            try:
                import onnxruntime

                _DIRECTML_PROVIDER_AVAILABLE = (
                    "DmlExecutionProvider"
                    in onnxruntime.get_available_providers()
                )
            except Exception:
                _DIRECTML_PROVIDER_AVAILABLE = False
    return _DIRECTML_PROVIDER_AVAILABLE


class NeighborReferenceTask(QThread):
    references_ready = Signal(object)

    def __init__(self, requests: list[tuple], parent=None) -> None:
        super().__init__(parent)
        self.requests = requests
        self.request_keys = [
            (request[0], request[1])
            for request in requests
        ]

    def run(self) -> None:
        references = {}
        for (
            key,
            phase,
            video_path,
            segment,
            box,
            width,
            height,
            duration,
            mask_mode,
            expansion_pixels,
            before_candidate_count,
            after_candidate_count,
        ) in self.requests:
            if self.isInterruptionRequested():
                break
            try:
                references[(key, phase)] = find_neighbor_references(
                    video_path,
                    segment,
                    box,
                    width,
                    height,
                    duration,
                    initialize_ocr=True,
                    mask_mode=mask_mode,
                    expansion_pixels=expansion_pixels,
                    include_before=phase == "before",
                    include_after=phase == "after",
                    before_candidate_count=before_candidate_count,
                    after_candidate_count=after_candidate_count,
                )
            except Exception:
                references[(key, phase)] = []
        self.references_ready.emit(references)


def _get_ocr_engine(
    hardware_acceleration: bool,
    recognition_model_path: str = "",
) -> tuple[object, bool]:
    model_path = (
        str(Path(recognition_model_path).expanduser().resolve())
        if recognition_model_path
        else ""
    )
    directml_available = (
        hardware_acceleration and directml_provider_available()
    )
    with _OCR_ENGINE_LOCK:
        use_directml = (
            directml_available
            and model_path not in _DIRECTML_FAILED_MODEL_PATHS
        )
        engine_key = (use_directml, model_path)
        engine = _OCR_ENGINES.get(engine_key)
        if engine is not None:
            return engine, use_directml

        from rapidocr_onnxruntime import RapidOCR

        options = (
            {
                "det_use_dml": True,
                "cls_use_dml": True,
                "rec_use_dml": True,
            }
            if use_directml
            else {}
        )
        if model_path:
            options["rec_model_path"] = model_path
        try:
            engine = RapidOCR(**options)
            _OCR_ENGINES[engine_key] = engine
            return engine, use_directml
        except Exception:
            if not use_directml:
                raise
            _DIRECTML_FAILED_MODEL_PATHS.add(model_path)
            cpu_key = (False, model_path)
            engine = _OCR_ENGINES.get(cpu_key)
            if engine is None:
                engine = RapidOCR(
                    **({"rec_model_path": model_path} if model_path else {})
                )
                _OCR_ENGINES[cpu_key] = engine
            return engine, False


def _run_ocr(
    image_bgr: np.ndarray,
    hardware_acceleration: bool,
    recognition_model_path: str = "",
    *,
    use_det: bool | None = None,
    use_cls: bool | None = None,
    return_word_box: bool = False,
) -> tuple[object, bool]:
    engine, using_directml = _get_ocr_engine(
        hardware_acceleration,
        recognition_model_path,
    )

    try:
        ocr_options = {}
        if use_det is not None:
            ocr_options["use_det"] = use_det
        if use_cls is not None:
            ocr_options["use_cls"] = use_cls
        if return_word_box:
            ocr_options["return_word_box"] = True
        with _OCR_INFERENCE_LOCK:
            return engine(image_bgr, **ocr_options), using_directml
    except Exception:
        if not using_directml:
            raise
        with _OCR_ENGINE_LOCK:
            model_path = (
                str(Path(recognition_model_path).expanduser().resolve())
                if recognition_model_path
                else ""
            )
            _DIRECTML_FAILED_MODEL_PATHS.add(model_path)
            _OCR_ENGINES.pop((True, model_path), None)
        cpu_engine, _ = _get_ocr_engine(False, recognition_model_path)
        with _OCR_INFERENCE_LOCK:
            return cpu_engine(image_bgr, **ocr_options), False


def _low_contrast_ocr_image(
    image_bgr: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    pixels = gray if valid_mask is None else gray[valid_mask]
    if not pixels.size or float(pixels.std()) <= 0.8:
        return None
    contrast = float(np.percentile(pixels, 95) - np.percentile(pixels, 5))
    if min(gray.shape[:2]) >= 48 and contrast >= 48.0:
        return None
    if valid_mask is None:
        equalized = cv2.equalizeHist(gray)
    else:
        histogram = np.bincount(pixels, minlength=256)
        cumulative = histogram.cumsum()
        first = cumulative[np.flatnonzero(histogram)[0]]
        scale = 255.0 / (pixels.size - first)
        lookup = np.clip(np.rint((cumulative - first) * scale), 0, 255).astype(np.uint8)
        equalized = lookup[gray]
        equalized[~valid_mask] = 0
    return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)


def _qimage_to_bgr(image: QImage) -> np.ndarray:
    rgb = image.convertToFormat(QImage.Format.Format_RGB888)
    height, width = rgb.height(), rgb.width()
    stride = rgb.bytesPerLine()
    buffer = np.frombuffer(rgb.constBits(), dtype=np.uint8, count=height * stride)
    rows = buffer.reshape((height, stride))
    pixels = rows[:, : width * 3].reshape((height, width, 3))
    return pixels[:, :, ::-1].copy()


def _dominant_corner_color(image: QImage, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int]:
    patch_w = max(1, min(5, (x1 - x0) // 10))
    patch_h = max(1, min(5, (y1 - y0) // 10))
    colors: list[tuple[int, int, int]] = []
    for x, y in ((x0, y0), (x1 - 1, y0), (x0, y1 - 1), (x1 - 1, y1 - 1)):
        patch = [
            image.pixelColor(px, py)
            for py in range(max(0, y), min(image.height(), y + patch_h))
            for px in range(max(0, x), min(image.width(), x + patch_w))
        ]
        if patch:
            patch.sort(key=lambda c: c.red() + c.green() + c.blue())
            color = patch[len(patch) // 2]
            colors.append((color.red(), color.green(), color.blue()))
    if not colors:
        return (0, 0, 0)

    groups: list[list[tuple[int, int, int]]] = []
    for color in colors:
        group = next(
            (
                item
                for item in groups
                if sum(abs(a - b) for a, b in zip(color, item[0])) <= 60
            ),
            None,
        )
        if group is None:
            groups.append([color])
        else:
            group.append(color)
    dominant = max(groups, key=len)
    return tuple(round(sum(color[i] for color in dominant) / len(dominant)) for i in range(3))


def _is_excluded(rect: tuple[float, float, float, float], exclusions: list[dict]) -> bool:
    x, y, width, height = rect
    center_x, center_y = x + width / 2, y + height / 2
    for item in exclusions:
        ex, ey = item["x"], item["y"]
        ew, eh = item["width"], item["height"]
        overlap_width = max(0.0, min(x + width, ex + ew) - max(x, ex))
        overlap_height = max(0.0, min(y + height, ey + eh) - max(y, ey))
        overlap_ratio = overlap_width * overlap_height / max(width * height, 1e-9)
        center_inside = ex <= center_x <= ex + ew and ey <= center_y <= ey + eh
        if center_inside or overlap_ratio >= 0.15:
            return True
    return False


class OCRTranslateTask(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    progress = Signal(str)
    progress_detail = Signal(int, str)

    def __init__(
        self,
        frame: QImage,
        exclusions: list[dict],
        provider: str,
        credentials: dict[str, str],
        parent=None,
        baidu_interval: float = 1.05,
        hardware_acceleration: bool = False,
        recognition_model_path: str = "",
        min_ocr_contrast: float = DEFAULT_OCR_MIN_CONTRAST,
        min_ocr_confidence_percent: float = (
            DEFAULT_OCR_MIN_CONFIDENCE_PERCENT
        ),
        min_ocr_text_height_px: int = DEFAULT_OCR_MIN_TEXT_HEIGHT_PX,
        exclude_arabic_digits: bool = True,
        exclude_single_character: bool = True,
        excluded_strings: list[str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.frame = frame.copy()
        self.exclusions = list(exclusions)
        self.provider = provider
        self.credentials = credentials.copy()
        self.baidu_interval = max(1.0, float(baidu_interval))
        self.hardware_acceleration = hardware_acceleration
        self.recognition_model_path = recognition_model_path
        self.min_ocr_contrast = normalize_ocr_min_contrast(
            min_ocr_contrast
        )
        self.min_ocr_confidence_percent = (
            normalize_ocr_min_confidence_percent(
                min_ocr_confidence_percent
            )
        )
        self.min_ocr_text_height_px = normalize_ocr_min_text_height_px(
            min_ocr_text_height_px
        )
        self.exclude_arabic_digits = bool(exclude_arabic_digits)
        self.exclude_single_character = bool(exclude_single_character)
        self.excluded_strings = set(
            normalize_ocr_excluded_strings(excluded_strings)
        )

    def _report_rate_limit_wait(
        self,
        remaining: float,
        percent: int,
    ) -> None:
        message = (
            f"百度翻译请求间隔等待中，约 {remaining:.1f} 秒"
        )
        self.progress.emit(message)
        self.progress_detail.emit(percent, message)

    def run(self) -> None:
        try:
            self.progress.emit("正在识别画面中的英文…")
            self.progress_detail.emit(0, "正在识别画面中的英文…")
            image_bgr = _qimage_to_bgr(self.frame)
            if self.hardware_acceleration:
                self.progress.emit("正在准备 OCR 运行后端…")
            (raw_result, _), using_directml = _run_ocr(
                image_bgr,
                self.hardware_acceleration,
                self.recognition_model_path,
            )
            detections = []
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            candidate_pixel_rects = ocr_candidate_pixel_rectangles(
                raw_result,
                self.frame.width(),
                self.frame.height(),
            )
            if raw_result:
                for item in raw_result:
                    if not isinstance(item, (list, tuple)) or len(item) < 3:
                        continue
                    polygon, source = item[0], str(item[1]).strip()
                    if not source or not any(char.isalnum() for char in source):
                        continue
                    if (
                        (self.exclude_arabic_digits and source.isdigit())
                        or (
                            self.exclude_single_character
                            and len(source) == 1
                        )
                        or source in self.excluded_strings
                    ):
                        continue
                    try:
                        confidence = float(item[2])
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(confidence):
                        continue
                    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
                    x0 = max(0, min(self.frame.width() - 1, int(points[:, 0].min())))
                    y0 = max(0, min(self.frame.height() - 1, int(points[:, 1].min())))
                    x1 = max(x0 + 1, min(self.frame.width(), int(points[:, 0].max())))
                    y1 = max(y0 + 1, min(self.frame.height(), int(points[:, 1].max())))
                    rect = (
                        x0 / self.frame.width(),
                        y0 / self.frame.height(),
                        (x1 - x0) / self.frame.width(),
                        (y1 - y0) / self.frame.height(),
                    )
                    if _is_excluded(rect, self.exclusions):
                        continue
                    pixel_rect = (x0, y0, x1, y1)
                    neighbor_rects = tuple(
                        candidate_rect
                        for candidate_rect in candidate_pixel_rects
                        if candidate_rect != pixel_rect
                    )
                    text_color, font_size = estimate_text_style(
                        image_bgr,
                        x0,
                        y0,
                        x1,
                        y1,
                        exclude_rects=neighbor_rects,
                    )
                    quality = evaluate_ocr_quality(
                        gray,
                        rect,
                        confidence,
                        self.min_ocr_contrast,
                        self.min_ocr_confidence_percent,
                        self.min_ocr_text_height_px,
                        text_color=text_color,
                        color_image_bgr=image_bgr,
                        neighbor_rects=neighbor_rects,
                    )
                    if quality["thresholds_passed"]:
                        detections.append(
                            (
                                source,
                                rect,
                                x0,
                                y0,
                                x1,
                                y1,
                                quality,
                                text_color,
                                font_size,
                            )
                        )

            if not detections:
                self.progress_detail.emit(100, "识别完成，没有待翻译文字。")
                self.succeeded.emit([])
                return

            self.progress_detail.emit(
                10,
                f"识别到 {len(detections)} 条文字，正在准备批量翻译…",
            )
            store = LocalStore()
            if self.provider == "manual":
                translations = [""] * len(detections)
                for index in range(1, len(detections) + 1):
                    percent = 10 + round(
                        (index - 1) / len(detections) * 60
                    )
                    self.progress_detail.emit(
                        percent,
                        f"正在准备手动录入第 {index}/{len(detections)} 条…",
                    )
            else:
                current_percent = [10]

                def report_batch_progress(done: int, total: int, message: str) -> None:
                    current_percent[0] = 10 + round(
                        done / max(1, total) * 90
                    )
                    self.progress.emit(message)
                    self.progress_detail.emit(current_percent[0], message)

                translations = translate_text_batch(
                    [item[0] for item in detections],
                    self.provider,
                    self.credentials,
                    store,
                    baidu_interval=self.baidu_interval,
                    on_progress=report_batch_progress,
                    on_rate_limit_wait=lambda remaining: self._report_rate_limit_wait(
                        remaining,
                        current_percent[0],
                    ),
                )

            overlays = []
            for detection, translated in zip(detections, translations):
                (
                    source,
                    rect,
                    x0,
                    y0,
                    x1,
                    y1,
                    quality,
                    text_color,
                    font_size,
                ) = detection
                overlays.append(
                    OverlayBox(
                        x=rect[0],
                        y=rect[1],
                        width=rect[2],
                        height=rect[3],
                        source_text=source,
                        translated_text=translated,
                        fill=_dominant_corner_color(self.frame, x0, y0, x1, y1),
                        font_size=font_size,
                        text_color=text_color,
                        ocr_contrast=quality["contrast"],
                        ocr_confidence_percent=quality[
                            "confidence_percent"
                        ],
                        ocr_text_height_px=quality["text_height_px"],
                        ocr_contrast_passed=quality[
                            "contrast_passed"
                        ],
                        ocr_confidence_passed=quality[
                            "confidence_passed"
                        ],
                        ocr_height_passed=quality["height_passed"],
                    )
                )
            if self.provider == "manual":
                self.progress_detail.emit(
                    70,
                    f"识别完成，共 {len(overlays)} 条，等待手动录入译文。",
                )
            else:
                self.progress_detail.emit(100, "识别与批量翻译完成。")
            self.succeeded.emit(overlays)
        except Exception as exc:
            self.failed.emit(str(exc))


class ConnectionTestTask(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        provider: str,
        credentials: dict[str, str],
        parent=None,
        baidu_interval: float = 1.05,
    ) -> None:
        super().__init__(parent)
        self.provider = provider
        self.credentials = credentials.copy()
        self.baidu_interval = max(1.0, float(baidu_interval))

    def run(self) -> None:
        try:
            result = test_translation_connection(
                self.provider,
                self.credentials,
                self.baidu_interval,
            )
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))
