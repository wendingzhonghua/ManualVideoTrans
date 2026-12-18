import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .background_repair import (
    DEFAULT_AFTER_REFERENCE_CANDIDATES,
    DEFAULT_BEFORE_REFERENCE_CANDIDATES,
    DEFAULT_REPAIR_EXPANSION_PIXELS,
    RECTANGLE_MASK,
    SCENE_FRAME_REPAIR,
    LOCAL_REPAIR,
    estimate_text_style,
    normalize_repair_expansion_pixels,
    normalize_reference_candidate_count,
    repair_frame,
)
from .image_similarity import ImageSimilaritySettings
from .models import OverlayBox
from .ocr_labels import (
    deduplicate_ocr_labels,
    format_ocr_metrics,
    paint_ocr_label,
    resolve_ocr_label_placements,
)


def _single_line_text(text: str) -> str:
    return " ".join(text.split())

class VideoCanvas(QWidget):
    box_created = Signal(str, object, object)
    exclusions_changed = Signal(object)
    overlay_activated = Signal(object)
    overlay_move_started = Signal(object)
    overlay_move_finished = Signal(object, object)
    repair_status = Signal(str)

    def __init__(self, interactive: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 180)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self.setMouseTracking(True)
        self.image = QImage()
        self.interactive = interactive
        self.mode = "mouse"
        self.exclusions: list[dict] = []
        self.overlays: list[OverlayBox] = []
        self.ocr_labels: list[OverlayBox] = []
        self._overlay_signature = ()
        self._ocr_label_signature = ()
        self._repair_signature = ()
        self.font_family = "Microsoft YaHei UI"
        self.repair_mode = LOCAL_REPAIR
        self.removal_mask_mode = RECTANGLE_MASK
        self.repair_expansion_pixels = DEFAULT_REPAIR_EXPANSION_PIXELS
        self.before_candidate_count = DEFAULT_BEFORE_REFERENCE_CANDIDATES
        self.after_candidate_count = DEFAULT_AFTER_REFERENCE_CANDIDATES
        self.image_similarity_settings = ImageSimilaritySettings()
        self.video_path = ""
        self.overlay_repair_options: dict[str, tuple[str, str]] = {}
        self.repair_references = {}
        self._last_repair_status: dict[str, str] = {}
        self._processed_key = None
        self._processed_image = QImage()
        self._frame_bgr = None
        self.drag_start: QPointF | None = None
        self.drag_end: QPointF | None = None
        self._pressed_overlay: OverlayBox | None = None
        self._overlay_press_position: QPointF | None = None
        self._overlay_original_position: tuple[float, float] | None = None
        self._overlay_dragging = False
        self.setStyleSheet("background: #39424e;")

    def set_frame(self, image: QImage) -> None:
        if image.isNull():
            return
        self.image = image.copy()
        self._frame_bgr = None
        self._processed_key = None
        self.update()

    def clear_frame(self) -> None:
        self.image = QImage()
        self._frame_bgr = None
        self._processed_image = QImage()
        self._processed_key = None
        self.drag_start = None
        self.drag_end = None
        self._pressed_overlay = None
        self._overlay_press_position = None
        self._overlay_original_position = None
        self._overlay_dragging = False
        self.update()

    def set_video_path(self, path: str) -> None:
        if path == self.video_path:
            return
        self.video_path = path
        self._processed_key = None
        self.update()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.drag_start = None
        self.drag_end = None
        self._pressed_overlay = None
        self._overlay_press_position = None
        self._overlay_original_position = None
        self._overlay_dragging = False
        self.setCursor(
            Qt.CursorShape.ArrowCursor
            if mode == "mouse"
            else Qt.CursorShape.CrossCursor
        )

    def set_overlays(self, overlays: list[OverlayBox]) -> None:
        signature = tuple(
            (
                box.overlay_id,
                box.x,
                box.y,
                box.width,
                box.height,
                box.translated_text,
                box.font_size,
                box.font_family,
                box.text_color,
                box.source_rect,
                box.source_fill_color,
                box.repair_mode,
                box.removal_mask_mode,
                box.text_processing_mode,
            )
            for box in overlays
        )
        if signature == self._overlay_signature:
            return
        repair_signature = tuple(
            (
                box.overlay_id,
                box.source_rect,
                box.source_fill_color,
                box.repair_mode,
                box.removal_mask_mode,
                box.text_processing_mode,
            )
            for box in overlays
        )
        repair_changed = repair_signature != self._repair_signature
        self.overlays = overlays
        self._overlay_signature = signature
        self._repair_signature = repair_signature
        if repair_changed:
            self._processed_key = None
        self.update()

    def set_ocr_labels(self, boxes: list[OverlayBox]) -> None:
        signature = tuple(
            (
                box.overlay_id,
                box.source_rect,
                box.source_text,
                box.ocr_contrast,
                box.ocr_confidence_percent,
                box.ocr_text_height_px,
                box.ocr_heartbeat,
                box.ocr_contrast_passed,
                box.ocr_confidence_passed,
                box.ocr_height_passed,
            )
            for box in boxes
        )
        if signature == self._ocr_label_signature:
            return
        self.ocr_labels = list(boxes)
        self._ocr_label_signature = signature
        self.update()

    def set_repair_mode(self, mode: str) -> None:
        if mode == self.repair_mode:
            return
        self.repair_mode = mode
        self._processed_key = None
        self.update()

    def set_removal_mask_mode(self, mode: str) -> None:
        if mode == self.removal_mask_mode:
            return
        self.removal_mask_mode = mode
        self._processed_key = None
        self.update()

    def set_repair_expansion_pixels(self, expansion_pixels: int) -> None:
        expansion_pixels = normalize_repair_expansion_pixels(
            expansion_pixels
        )
        if expansion_pixels == self.repair_expansion_pixels:
            return
        self.repair_expansion_pixels = expansion_pixels
        self._processed_key = None
        self.update()

    def set_reference_candidate_counts(
        self,
        before_candidate_count: int,
        after_candidate_count: int,
    ) -> None:
        before_candidate_count = normalize_reference_candidate_count(
            before_candidate_count,
            DEFAULT_BEFORE_REFERENCE_CANDIDATES,
        )
        after_candidate_count = normalize_reference_candidate_count(
            after_candidate_count,
            DEFAULT_AFTER_REFERENCE_CANDIDATES,
        )
        if (
            before_candidate_count == self.before_candidate_count
            and after_candidate_count == self.after_candidate_count
        ):
            return
        self.before_candidate_count = before_candidate_count
        self.after_candidate_count = after_candidate_count
        self._processed_key = None
        self.update()

    def set_image_similarity_settings(
        self,
        settings: ImageSimilaritySettings,
    ) -> None:
        if settings == self.image_similarity_settings:
            return
        self.image_similarity_settings = settings
        self._processed_key = None
        self.update()

    def set_overlay_repair_options(
        self,
        options: dict[str, tuple[str, str]],
    ) -> None:
        if options == self.overlay_repair_options:
            return
        self.overlay_repair_options = dict(options)
        self._processed_key = None
        self.update()

    def set_repair_references(self, references: dict) -> None:
        if references.keys() == self.repair_references.keys() and all(
            references[key] is self.repair_references[key]
            for key in references
        ):
            return
        self.repair_references = references
        self._processed_key = None
        self.update()

    def set_font_family(self, family: str) -> None:
        self.font_family = family or "Microsoft YaHei UI"
        self.update()

    def set_exclusions(self, exclusions: list[dict]) -> None:
        self.exclusions = list(exclusions)
        self.update()

    def _image_as_bgr(self) -> np.ndarray:
        if self._frame_bgr is None:
            rgb = self.image.convertToFormat(QImage.Format.Format_RGB888)
            height, width = rgb.height(), rgb.width()
            stride = rgb.bytesPerLine()
            data = np.frombuffer(
                rgb.constBits(),
                dtype=np.uint8,
                count=height * stride,
            ).reshape((height, stride))
            self._frame_bgr = data[:, :width * 3].reshape(
                (height, width, 3)
            )[:, :, ::-1].copy()
        return self._frame_bgr

    def _display_image(self) -> QImage:
        if not self.overlays:
            return self.image
        key = (
            self.image.cacheKey(),
            self.repair_mode,
            self.removal_mask_mode,
            self.repair_expansion_pixels,
            self.before_candidate_count,
            self.after_candidate_count,
            self.image_similarity_settings,
            tuple(
                (
                    box.overlay_id,
                    self.overlay_repair_options.get(
                        box.overlay_id,
                        (self.repair_mode, self.removal_mask_mode),
                    ),
                )
                for box in self.overlays
            ),
            tuple(
                (
                    box.overlay_id,
                    box.source_rect,
                )
                for box in self.overlays
            ),
            tuple(
                (overlay_id, len(items))
                for overlay_id, items in self.repair_references.items()
            ),
        )
        if key == self._processed_key:
            return self._processed_image

        def report_repair_status(box: OverlayBox, message: str) -> None:
            if self._last_repair_status.get(box.overlay_id) == message:
                return
            self._last_repair_status[box.overlay_id] = message
            source_text = " ".join(box.source_text.split())[:32]
            self.repair_status.emit(
                f"当前预览：“{source_text}”{message}"
            )

        repaired = None
        repair_groups: list[tuple[tuple[str, str], list[OverlayBox]]] = []
        for box in self.overlays:
            options = self.overlay_repair_options.get(
                box.overlay_id,
                (self.repair_mode, self.removal_mask_mode),
            )
            if repair_groups and repair_groups[-1][0] == options:
                repair_groups[-1][1].append(box)
            else:
                repair_groups.append((options, [box]))
        for (repair_mode, mask_mode), boxes in repair_groups:
            if repaired is None:
                repaired = self._image_as_bgr().copy()
            repaired = repair_frame(
                repaired,
                boxes,
                repair_mode,
                self.repair_references,
                mask_mode,
                self.repair_expansion_pixels,
                context_overlays=self.overlays,
                similarity_settings=self.image_similarity_settings,
                status_callback=report_repair_status,
            )
        if repaired is None:
            self._processed_image = self.image
            self._processed_key = key
            return self.image
        rgb = cv2.cvtColor(repaired, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        self._processed_image = QImage(
            rgb.data,
            width,
            height,
            width * 3,
            QImage.Format.Format_RGB888,
        ).copy()
        self._processed_key = key
        return self._processed_image

    def content_rect(self) -> QRectF:
        if self.image.isNull():
            return QRectF()
        scale = min(
            self.width() / self.image.width(),
            self.height() / self.image.height(),
        )
        width = self.image.width() * scale
        height = self.image.height() * scale
        return QRectF(
            (self.width() - width) / 2,
            (self.height() - height) / 2,
            width,
            height,
        )

    def _normalized_point(self, point: QPointF) -> QPointF:
        content = self.content_rect()
        if content.isEmpty():
            return QPointF()
        return QPointF(
            min(1.0, max(0.0, (point.x() - content.x()) / content.width())),
            min(1.0, max(0.0, (point.y() - content.y()) / content.height())),
        )

    def _selection_rect(self) -> QRectF:
        if self.drag_start is None or self.drag_end is None:
            return QRectF()
        return QRectF(self.drag_start, self.drag_end).normalized().intersected(
            self.content_rect()
        )

    def _overlay_at(self, point: QPointF) -> OverlayBox | None:
        if not self.content_rect().contains(point):
            return None
        normalized = self._normalized_point(point)
        for overlay in reversed(self.overlays):
            rect = QRectF(overlay.x, overlay.y, overlay.width, overlay.height)
            if rect.contains(normalized):
                return overlay
        return None

    def _sample_background(self, rect: QRectF) -> tuple[int, int, int]:
        if self.image.isNull() or rect.isEmpty():
            return (0, 0, 0)
        x0 = round(rect.left() * self.image.width())
        x1 = round(rect.right() * self.image.width())
        y0 = round(rect.top() * self.image.height())
        y1 = round(rect.bottom() * self.image.height())
        patch_x = max(1, min(5, (x1 - x0) // 10))
        patch_y = max(1, min(5, (y1 - y0) // 10))
        samples: list[tuple[int, int, int]] = []
        for x, y in ((x0, y0), (x1 - 1, y0), (x0, y1 - 1), (x1 - 1, y1 - 1)):
            colors = []
            for py in range(max(0, y), min(self.image.height(), y + patch_y)):
                for px in range(max(0, x), min(self.image.width(), x + patch_x)):
                    color = self.image.pixelColor(px, py)
                    colors.append((color.red(), color.green(), color.blue()))
            if colors:
                colors.sort()
                samples.append(colors[len(colors) // 2])
        if not samples:
            return (0, 0, 0)

        groups: list[list[tuple[int, int, int]]] = []
        for color in samples:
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
        return tuple(round(sum(c[i] for c in dominant) / len(dominant)) for i in range(3))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#39424e"))
        if self.image.isNull():
            painter.setPen(QColor("#738094"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "打开视频后在此显示画面",
            )
            return

        content = self.content_rect()
        painter.drawImage(content, self._display_image())
        painter.save()
        painter.translate(content.x(), content.y())
        painter.scale(
            content.width() / self.image.width(),
            content.height() / self.image.height(),
        )
        painter.setBackgroundMode(Qt.BGMode.TransparentMode)
        ocr_labels = []

        for exclusion in self.exclusions:
            rect = QRectF(
                exclusion["x"] * self.image.width(),
                exclusion["y"] * self.image.height(),
                exclusion["width"] * self.image.width(),
                exclusion["height"] * self.image.height(),
            )
            painter.fillRect(rect, QColor(225, 75, 82, 85))
            painter.setPen(QPen(QColor("#f07a80"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(rect)

        for box in self.ocr_labels:
            if (
                box.ocr_contrast is None
                or box.ocr_confidence_percent is None
                or box.ocr_text_height_px is None
            ):
                continue
            source_x, source_y, source_width, source_height = box.source_rect
            rect = QRectF(
                source_x * self.image.width(),
                source_y * self.image.height(),
                source_width * self.image.width(),
                source_height * self.image.height(),
            )
            painter.setPen(QPen(QColor("#f4b85a"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            label_rect = QRectF(
                content.left() + source_x * content.width(),
                content.top() + source_y * content.height(),
                source_width * content.width(),
                source_height * content.height(),
            )
            ocr_labels.append(
                (
                    label_rect,
                    box.source_text,
                    format_ocr_metrics(
                        box.ocr_contrast,
                        box.ocr_confidence_percent,
                        box.ocr_text_height_px,
                        bool(box.ocr_contrast_passed),
                        bool(box.ocr_confidence_passed),
                        bool(box.ocr_height_passed),
                        box.ocr_heartbeat,
                    ),
                )
            )

        for overlay in self.overlays:
            rect = QRectF(
                overlay.x * self.image.width(),
                overlay.y * self.image.height(),
                overlay.width * self.image.width(),
                overlay.height * self.image.height(),
            )
            outline = (
                QColor("#fbbf24")
                if overlay is self._pressed_overlay and self._overlay_dragging
                else QColor("#93c5fd")
            )
            painter.setPen(QPen(outline, 2))
            painter.drawRect(rect)
            text_color = overlay.text_color
            if text_color is None:
                source_x, source_y, source_width, source_height = (
                    overlay.source_rect
                )
                text_color, _ = estimate_text_style(
                    self._image_as_bgr(),
                    round(source_x * self.image.width()),
                    round(source_y * self.image.height()),
                    round((source_x + source_width) * self.image.width()),
                    round((source_y + source_height) * self.image.height()),
                )
            painter.setPen(QColor(*text_color))
            family = overlay.font_family or self.font_family
            pad_x = min(4.0, max(0.0, (rect.width() - 1) / 2))
            text_rect = rect.adjusted(pad_x, 0, -pad_x, 0)
            text = _single_line_text(overlay.translated_text)
            if text:
                font = QFont(family)
                font.setPixelSize(overlay.translated_font_size)
                path = QPainterPath()
                path.addText(QPointF(0, 0), font, text)
                bounds = path.boundingRect()
                path.translate(
                    text_rect.center().x() - bounds.center().x(),
                    text_rect.center().y() - bounds.center().y(),
                )
                painter.fillPath(path, QColor(*text_color))

        painter.restore()
        if self.drag_start is not None and self.drag_end is not None:
            selected = self._selection_rect()
            painter.setPen(QPen(QColor("#60a5fa"), 2, Qt.PenStyle.DashLine))
            painter.fillRect(selected, QColor(96, 165, 250, 30))
            painter.drawRect(selected)
        ocr_labels = deduplicate_ocr_labels(ocr_labels)
        placements = resolve_ocr_label_placements(
            content,
            [rect for rect, _source_text, _values in ocr_labels],
        )
        for (rect, source_text, values), placement in zip(
            ocr_labels,
            placements,
        ):
            paint_ocr_label(
                painter,
                content,
                rect,
                source_text,
                values,
                placement,
            )

    def mousePressEvent(self, event) -> None:
        if not self.interactive or event.button() != Qt.MouseButton.LeftButton:
            return
        if self.mode == "mouse":
            overlay = self._overlay_at(event.position())
            if overlay is not None:
                self._pressed_overlay = overlay
                self._overlay_press_position = event.position()
                self._overlay_original_position = (overlay.x, overlay.y)
                self._overlay_dragging = False
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            return
        if self.content_rect().contains(event.position()):
            self.drag_start = event.position()
            self.drag_end = event.position()
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if (
            self._pressed_overlay is not None
            and self._overlay_press_position is not None
            and self._overlay_original_position is not None
        ):
            delta = event.position() - self._overlay_press_position
            if not self._overlay_dragging and abs(delta.x()) + abs(delta.y()) >= 4:
                self._overlay_dragging = True
                self.overlay_move_started.emit(self._pressed_overlay)
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            if self._overlay_dragging:
                content = self.content_rect()
                if not content.isEmpty():
                    overlay = self._pressed_overlay
                    start_x, start_y = self._overlay_original_position
                    overlay.x = min(
                        max(0.0, start_x + delta.x() / content.width()),
                        max(0.0, 1.0 - overlay.width),
                    )
                    overlay.y = min(
                        max(0.0, start_y + delta.y() / content.height()),
                        max(0.0, 1.0 - overlay.height),
                    )
                    self.update()
            return
        if self.drag_start is not None:
            self.drag_end = event.position()
            self.update()
        elif self.mode == "mouse":
            self.setCursor(
                Qt.CursorShape.OpenHandCursor
                if self._overlay_at(event.position()) is not None
                else Qt.CursorShape.ArrowCursor
            )

    def mouseReleaseEvent(self, event) -> None:
        if not self.interactive or event.button() != Qt.MouseButton.LeftButton:
            return
        if self.mode == "mouse" and self._pressed_overlay is not None:
            overlay = self._pressed_overlay
            original_position = self._overlay_original_position
            if self._overlay_dragging and original_position is not None:
                self.overlay_move_finished.emit(overlay, original_position)
            elif not self._overlay_dragging:
                self.overlay_activated.emit(overlay)
            self._pressed_overlay = None
            self._overlay_press_position = None
            self._overlay_original_position = None
            self._overlay_dragging = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
            return
        if self.drag_start is None:
            return
        selected = self._selection_rect()
        mode = self.mode
        self.drag_start = None
        self.drag_end = None
        self.update()
        if selected.width() < 5 or selected.height() < 5:
            return

        top_left = self._normalized_point(selected.topLeft())
        bottom_right = self._normalized_point(selected.bottomRight())
        rect = (
            top_left.x(),
            top_left.y(),
            bottom_right.x() - top_left.x(),
            bottom_right.y() - top_left.y(),
        )
        if mode == "clear_region":
            target = QRectF(*rect)
            remaining: list[dict] = []
            for item in self.exclusions:
                if item.get("overlay_id"):
                    remaining.append(item)
                    continue
                original = QRectF(
                    item["x"], item["y"], item["width"], item["height"]
                )
                overlap = original.intersected(target)
                if overlap.isEmpty():
                    remaining.append(item)
                    continue

                pieces = (
                    QRectF(original.left(), original.top(), original.width(), overlap.top() - original.top()),
                    QRectF(original.left(), overlap.bottom(), original.width(), original.bottom() - overlap.bottom()),
                    QRectF(original.left(), overlap.top(), overlap.left() - original.left(), overlap.height()),
                    QRectF(overlap.right(), overlap.top(), original.right() - overlap.right(), overlap.height()),
                )
                for piece in pieces:
                    if piece.width() > 0 and piece.height() > 0:
                        remaining.append(
                            {
                                "x": piece.x(),
                                "y": piece.y(),
                                "width": piece.width(),
                                "height": piece.height(),
                            }
                        )
            self.exclusions = remaining
            self.exclusions_changed.emit(self.exclusions)
        elif mode == "exclude":
            self.exclusions.append(
                {
                    "x": rect[0],
                    "y": rect[1],
                    "width": rect[2],
                    "height": rect[3],
                }
            )
            self.exclusions_changed.emit(self.exclusions)
        elif mode == "manual":
            fill = self._sample_background(
                QRectF(rect[0], rect[1], rect[2], rect[3])
            )
            self.box_created.emit(mode, rect, fill)
