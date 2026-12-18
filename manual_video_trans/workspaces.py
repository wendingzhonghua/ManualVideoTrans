from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QColorDialog,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .background_repair import (
    CHARACTER_MODE,
    GLYPH_MASK,
    LOCAL_REPAIR,
    MASK_ANTIALIAS_RADIUS,
    RECTANGLE_MASK,
    SCENE_FRAME_REPAIR,
    TEXTBOX_FILL,
    WORD_BLOCK_MODE,
    infer_text_processing_mode,
    mask_from_saved_contours,
    normalize_repair_algorithm,
    resolve_repair_options,
    _outward_antialias_mask,
)
from .models import OverlayBox, TranslationSegment
from .manual_repair import build_manual_repair_overlay
from .ocr_labels import (
    deduplicate_ocr_labels,
    format_ocr_metrics,
    paint_ocr_label,
    resolve_ocr_label_placements,
)
from .ocr_removal import (
    DEFAULT_REPAIR_PREVIEW_ENABLED,
    DEFAULT_REPAIR_PREVIEW_INTERVAL_SECONDS,
    _rects_are_duplicate_detections,
    _same_ocr_track_text,
    _bgr_to_qimage,
    normalize_repair_preview_enabled,
    normalize_repair_preview_interval_seconds,
)
from .subtitle import (
    MAX_GLOBAL_BOLD_STROKE_PX,
    SubtitleCue,
    SubtitleDocument,
    SubtitlePreviewCanvas,
    load_subtitle_preview_fonts,
    normalize_global_bold_stroke_px,
    subtitle_font_display_spec,
    _ass_time_to_seconds,
    _seconds_to_ass_time,
)
from .timeline import TimelineWidget


# 三页底部操作区统一高度，保证时间轴落在同一水平线上
BOTTOM_BAR_HEIGHT = 96
TEXT_MASK_OUTLINE_COLOR = "#00e5ff"
COLOR_DIFFERENCE_OUTLINE_COLOR = "#ffff00"


def _diagnostic_matches_visible_detection(
    diagnostic: dict,
    detections: list[OverlayBox] | tuple[OverlayBox, ...],
    frame_width: int,
    frame_height: int,
) -> bool:
    pixel_rect = diagnostic.get("pixel_rect")
    text = str(diagnostic.get("text", ""))
    if (
        not isinstance(pixel_rect, (list, tuple))
        or len(pixel_rect) != 4
        or not text
        or frame_width <= 0
        or frame_height <= 0
    ):
        return False

    x0, y0, x1, y1 = (float(value) for value in pixel_rect)
    candidate_rect = (
        x0 / frame_width,
        y0 / frame_height,
        (x1 - x0) / frame_width,
        (y1 - y0) / frame_height,
    )
    return any(
        not box.manual_overlay
        and box.source_text
        and _same_ocr_track_text(box.source_text, text)
        and _rects_are_duplicate_detections(
            (box.x, box.y, box.width, box.height),
            candidate_rect,
        )
        for box in detections
    )


def _preferred_verified_font(
    font_names: list[str],
    preferred_font: str,
    current_font: str,
) -> str:
    if preferred_font in font_names:
        return preferred_font
    if current_font in font_names:
        return current_font
    return font_names[0] if font_names else ""


def _sync_new_document_pixel_reference(
    document: SubtitleDocument,
    ass_path: str,
    frame_width: int,
    frame_height: int,
) -> None:
    if ass_path:
        return
    document.play_res_x = max(1, frame_width)
    document.play_res_y = max(1, frame_height)


class VideoPanel(QWidget):
    """圆角视频面板：标题栏 + 内容区，高度由外层双栏行按 16:9 给定。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(300, 169)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )


# 面板内边距与标题栏高度，需与 _video_panel 的 layout 设置保持一致
_PANEL_MARGIN_LR = 13
_PANEL_MARGIN_TOP = 12
_PANEL_MARGIN_BOTTOM = 13
_PANEL_SPACING = 8
_PANEL_HEADER_H = 18


class DualPanelRow(QWidget):
    """左右两个面板：标题栏 + 16:9 画布，手动按宽度算高度、顶部对齐。"""

    close_requested = Signal()

    def __init__(self, left: QWidget, right: QWidget, parent=None) -> None:
        super().__init__(parent)
        self._left = left
        self._right = right
        self._spacing = 10
        left.setParent(self)
        right.setParent(self)
        # 垂直方向固定高度，不被布局拉满，避免面板下方留白。
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.close_video_button = QPushButton("×", self)
        self.close_video_button.setObjectName("closeCurrentVideoButton")
        self.close_video_button.setAccessibleName("关闭当前视频")
        self.close_video_button.setToolTip("关闭当前视频，不会删除源文件")
        self.close_video_button.setFixedSize(30, 30)
        self.close_video_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_video_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.close_video_button.setStyleSheet(
            """
            QPushButton#closeCurrentVideoButton {
                color: #f2f5f8;
                background: #25313d;
                border: 1px solid #718092;
                border-radius: 15px;
                padding: 0;
                font-size: 20px;
                font-weight: 600;
            }
            QPushButton#closeCurrentVideoButton:hover {
                background: #b83b4b;
                border-color: #ef8792;
            }
            QPushButton#closeCurrentVideoButton:disabled {
                color: #75808d;
                background: #1d2630;
                border-color: #45515f;
            }
            """
        )
        self.close_video_button.clicked.connect(self.close_requested.emit)
        self.close_video_button.setEnabled(False)

    def _panel_w(self, width: int) -> int:
        return round((max(1, width) - self._spacing) / 2)

    def _panel_h(self, width: int) -> int:
        canvas_w = self._panel_w(width) - 2 * _PANEL_MARGIN_LR
        canvas_h = round(canvas_w * 9 / 16)
        return (
            _PANEL_MARGIN_TOP
            + _PANEL_HEADER_H
            + _PANEL_SPACING
            + canvas_h
            + _PANEL_MARGIN_BOTTOM
        )

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._panel_h(width)

    def sizeHint(self) -> QSize:
        return QSize(self.width(), self._panel_h(self.width()))

    def minimumSizeHint(self) -> QSize:
        return QSize(300, self._panel_h(300))

    def resizeEvent(self, event) -> None:
        width = max(1, self.width())
        gap = self._spacing
        panel_w = self._panel_w(width)
        panel_h = self._panel_h(width)
        self._left.setGeometry(0, 0, panel_w, panel_h)
        self._right.setGeometry(panel_w + gap, 0, panel_w, panel_h)
        if self.height() != panel_h:
            self.setFixedHeight(panel_h)
        canvas_top = _PANEL_MARGIN_TOP + _PANEL_HEADER_H + _PANEL_SPACING
        canvas_height = (
            panel_h
            - _PANEL_MARGIN_TOP
            - _PANEL_HEADER_H
            - _PANEL_SPACING
            - _PANEL_MARGIN_BOTTOM
        )
        button = self.close_video_button
        button.move(
            panel_w + gap // 2 - button.width() // 2,
            canvas_top + canvas_height // 2 - button.height() // 2,
        )
        button.raise_()
        super().resizeEvent(event)


def _dual_panel_row(left: QWidget, right: QWidget) -> DualPanelRow:
    return DualPanelRow(left, right)


def _video_panel(
    title: str,
    hint: str,
    content: QWidget,
    header_controls: QWidget | None = None,
) -> QWidget:
    """与手动翻译页一致的圆角视频面板：标题栏 + 内容区。"""
    panel = VideoPanel()
    panel.setProperty("styleRole", "videoPanel")
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(13, 12, 13, 13)
    layout.setSpacing(8)
    header = QHBoxLayout()
    header.setSpacing(9)
    title_label = QLabel(title)
    title_label.setProperty("styleRole", "panelTitle")
    header.addWidget(title_label)
    if header_controls is None:
        hint_label = QLabel(hint)
        hint_label.setProperty("styleRole", "hint")
        header.addWidget(hint_label)
        header.addStretch(1)
    else:
        header.addStretch(1)
        header.addWidget(header_controls)
    layout.addLayout(header)
    layout.addWidget(content, 1)
    return panel


def _build_playback_row() -> tuple[QHBoxLayout, dict[str, QWidget]]:
    """三页共用的播放条：时间轴标题、播放、速度、时间、缩放、滑块。"""
    row = QHBoxLayout()
    row.setSpacing(8)
    title = QLabel("时间轴")
    title.setToolTip("拖动定位 · Ctrl+滚轮缩放 · 普通滚轮横向平移 · 中键拖动")
    title.setProperty("styleRole", "sectionTitle")
    title.setFixedWidth(48)
    play = QPushButton("▶ 播放")
    play.setFixedWidth(84)
    speed = QComboBox()
    for text in ("0.5×", "0.75×", "1×", "1.25×", "1.5×", "2×"):
        speed.addItem(text)
    speed.setCurrentIndex(2)
    speed.setFixedWidth(80)
    speed.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
    speed.view().setMinimumWidth(110)
    time_label = QLabel("00:00 / 00:00")
    time_label.setFixedWidth(116)
    zoom_label = QLabel("缩放")
    zoom_slider = QSlider(Qt.Orientation.Horizontal)
    zoom_slider.setFixedWidth(170)
    zoom_slider.setRange(1, 40)
    zoom_slider.setValue(1)
    for widget in (play, speed, time_label, zoom_label, zoom_slider):
        widget.setFixedHeight(32)
    row.addWidget(title)
    row.addWidget(play)
    row.addWidget(speed)
    row.addWidget(time_label)
    row.addWidget(zoom_label)
    row.addWidget(zoom_slider)
    row.addStretch(1)
    return row, {
        "play": play,
        "speed": speed,
        "time": time_label,
        "zoom_label": zoom_label,
        "zoom_slider": zoom_slider,
    }


class HomePage(QWidget):
    workspace_requested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.addStretch(1)
        title = QLabel("选择工作模式")
        title.setObjectName("workspaceTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle = QLabel("选择一个功能开始处理视频和字幕")
        subtitle.setObjectName("workspaceSubtitle")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(title)
        root.addWidget(subtitle)

        cards = QHBoxLayout()
        cards.setSpacing(22)
        for mode, name, detail in (
            ("manual", "手动翻译", "识别字幕并翻译覆盖原文"),
            ("removal", "文本识别去除", "识别硬字幕、修复背景并导出原文"),
            ("merge", "字幕视频合并", "编辑 ASS 字幕并导出新视频"),
        ):
            button = QPushButton(f"+\n{name}\n\n{detail}")
            button.setObjectName("workspaceCard")
            button.setMinimumSize(280, 230)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(
                lambda _checked=False, current=mode: self.workspace_requested.emit(
                    current
                )
            )
            cards.addWidget(button, 1)
        root.addLayout(cards)
        root.addStretch(1)


class DetectionCanvas(QWidget):
    region_added = Signal(object)
    overlay_activated = Signal(object)
    overlay_selected = Signal(object)
    exclusions_selected = Signal(object)

    def __init__(self, interactive: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(300, 169)
        self.setMouseTracking(True)
        self.frame = QImage()
        self.detections: list[OverlayBox] = []
        self.selected_overlay_id = ""
        self.ocr_diagnostics: list[dict] = []
        self.trigger_components: list[
            tuple[
                tuple[tuple[float, float], ...],
                int,
                float,
                float,
                float,
                bool,
            ]
        ] = []
        self.show_recognition_results = True
        self.show_text_mask = False
        self.show_image_changes = True
        self.show_key_differences = True
        self.show_ocr_labels = True
        self.show_exclusions = True
        self.final_ocr_boxes_only = False
        self.exclusions: list[dict] = []
        self.selected_exclusion_ids: set[str] = set()
        self.exclusion_selection_enabled = False
        self.single_click_select_overlays = False
        self.interactive = interactive
        self.selecting_region = False
        self._drag_start: QPointF | None = None
        self._drag_end: QPointF | None = None
        self._selection_candidate = False
        self._pressed_overlay: OverlayBox | None = None

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return round(width * 9 / 16)

    def set_frame(self, image: QImage) -> None:
        self.frame = image.copy()
        self.ocr_diagnostics = []
        self.trigger_components = []
        self.update()

    def clear_frame(self) -> None:
        self.frame = QImage()
        self.detections = []
        self.ocr_diagnostics = []
        self.trigger_components = []
        self.exclusions = []
        self.selecting_region = False
        self._drag_start = None
        self._drag_end = None
        self.update()

    def set_detections(self, boxes: list[OverlayBox]) -> None:
        self.detections = list(boxes)
        self.update()

    def set_selected_overlay_id(self, overlay_id: str) -> None:
        if overlay_id == self.selected_overlay_id:
            return
        self.selected_overlay_id = overlay_id
        self.update()

    def set_ocr_diagnostics(self, diagnostics: list[dict] | None) -> None:
        self.ocr_diagnostics = [
            dict(item) for item in (diagnostics or [])
        ]
        self.update()

    def set_trigger_components(self, components) -> None:
        normalized = []
        for component in components or []:
            if not isinstance(component, (list, tuple)) or len(component) != 6:
                continue
            (
                contour,
                area_pixels,
                area_percent,
                min_pixel_difference,
                max_pixel_difference,
                show_area_label,
            ) = component
            if (
                not isinstance(contour, (list, tuple))
                or not contour
                or not all(
                    isinstance(point, (list, tuple)) and len(point) == 2
                    for point in contour
                )
            ):
                continue
            normalized.append(
                (
                    tuple(
                        (float(point[0]), float(point[1]))
                        for point in contour
                    ),
                    int(area_pixels),
                    float(area_percent),
                    float(min_pixel_difference),
                    float(max_pixel_difference),
                    bool(show_area_label),
                )
            )
        self.trigger_components = normalized
        self.update()

    def set_overlay_visibility(
        self,
        *,
        recognition_results: bool | None = None,
        text_mask: bool | None = None,
        image_changes: bool | None = None,
        key_differences: bool | None = None,
    ) -> None:
        if recognition_results is not None:
            self.show_recognition_results = bool(recognition_results)
        if text_mask is not None:
            self.show_text_mask = bool(text_mask)
        if image_changes is not None:
            self.show_image_changes = bool(image_changes)
        if key_differences is not None:
            self.show_key_differences = bool(key_differences)
        self.update()

    def set_exclusions(self, items: list[dict]) -> None:
        self.exclusions = deepcopy(items)
        self.update()

    def _overlay_at(self, point: QPointF) -> OverlayBox | None:
        target = self._content_rect()
        if target.isEmpty() or not target.contains(point):
            return None
        x = (point.x() - target.left()) / target.width()
        y = (point.y() - target.top()) / target.height()
        for box in reversed(self.detections):
            if (
                box.x <= x <= box.x + box.width
                and box.y <= y <= box.y + box.height
            ):
                return box
        return None

    def _content_rect(self) -> QRectF:
        if self.frame.isNull():
            return QRectF()
        scale = min(
            self.width() / self.frame.width(),
            self.height() / self.frame.height(),
        )
        width = self.frame.width() * scale
        height = self.frame.height() * scale
        return QRectF(
            (self.width() - width) / 2,
            (self.height() - height) / 2,
            width,
            height,
        )

    @staticmethod
    def _paint_ocr_label(
        painter: QPainter,
        target: QRectF,
        rect: QRectF,
        source_text: str,
        values: tuple[tuple[str, bool], ...] = (),
        placement: str = "auto",
        source_color: tuple[int, int, int] | None = None,
    ) -> None:
        paint_ocr_label(
            painter,
            target,
            rect,
            source_text,
            values,
            placement,
            source_color,
        )

    @staticmethod
    def _paint_text_mask(
        painter: QPainter,
        target: QRectF,
        pixel_rect: tuple[float, float, float, float],
        contours: list[dict] | None,
        text_color: tuple[int, int, int] | list[int] | None,
        frame_width: int,
        frame_height: int,
        *,
        solid_fallback: bool = False,
    ) -> None:
        if (
            not isinstance(text_color, (list, tuple))
            or len(text_color) < 3
            or len(pixel_rect) != 4
            or frame_width <= 0
            or frame_height <= 0
        ):
            return
        try:
            x0 = max(0, int(np.floor(float(pixel_rect[0]))))
            y0 = max(0, int(np.floor(float(pixel_rect[1]))))
            x1 = min(frame_width, int(np.ceil(float(pixel_rect[2]))))
            y1 = min(frame_height, int(np.ceil(float(pixel_rect[3]))))
        except (TypeError, ValueError, OverflowError):
            return
        padding = MASK_ANTIALIAS_RADIUS
        mask_rect = (
            max(0, x0 - padding),
            max(0, y0 - padding),
            min(frame_width, x1 + padding),
            min(frame_height, y1 + padding),
        )
        mx0, my0, mx1, my1 = mask_rect
        if mx0 >= mx1 or my0 >= my1:
            return

        core = mask_from_saved_contours(
            mask_rect,
            frame_width,
            frame_height,
            contours,
        )
        if not np.any(core) and solid_fallback:
            core[
                y0 - my0:y1 - my0,
                x0 - mx0:x1 - mx0,
            ] = 255
        if not np.any(core):
            return

        alpha = _outward_antialias_mask(core, MASK_ANTIALIAS_RADIUS)
        rgba = np.empty((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
        rgba[:, :, 0] = max(0, min(255, int(text_color[0])))
        rgba[:, :, 1] = max(0, min(255, int(text_color[1])))
        rgba[:, :, 2] = max(0, min(255, int(text_color[2])))
        rgba[:, :, 3] = alpha
        image = QImage(
            rgba.data,
            rgba.shape[1],
            rgba.shape[0],
            rgba.strides[0],
            QImage.Format.Format_RGBA8888,
        ).copy()
        destination = QRectF(
            target.left() + mx0 / frame_width * target.width(),
            target.top() + my0 / frame_height * target.height(),
            (mx1 - mx0) / frame_width * target.width(),
            (my1 - my0) / frame_height * target.height(),
        )
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(destination, image)
        outline_contours, _hierarchy = cv2.findContours(
            core.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(
            QPen(QColor(TEXT_MASK_OUTLINE_COLOR), 1.5)
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for contour in outline_contours:
            points = QPolygonF(
                [
                    QPointF(
                        target.left()
                        + (mx0 + float(point[0][0]))
                        / frame_width
                        * target.width(),
                        target.top()
                        + (my0 + float(point[0][1]))
                        / frame_height
                        * target.height(),
                    )
                    for point in contour
                ]
            )
            if len(points) == 1:
                painter.drawPoint(points[0])
            elif len(points) > 1:
                painter.drawPolygon(points)
        painter.restore()

    @staticmethod
    def _paint_difference_threshold_contours(
        painter: QPainter,
        target: QRectF,
        contours: list[dict] | None,
    ) -> None:
        if not contours:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(
            QPen(QColor(COLOR_DIFFERENCE_OUTLINE_COLOR), 1.25)
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for contour in contours:
            if not isinstance(contour, dict):
                continue
            raw_points = contour.get("points")
            if not isinstance(raw_points, (list, tuple)):
                continue
            points = []
            for point in raw_points:
                if not isinstance(point, (list, tuple)) or len(point) < 2:
                    continue
                try:
                    x, y = float(point[0]), float(point[1])
                except (TypeError, ValueError, OverflowError):
                    continue
                points.append(
                    QPointF(
                        target.left() + x * target.width(),
                        target.top() + y * target.height(),
                    )
                )
            polygon = QPolygonF(points)
            if len(polygon) == 1:
                painter.drawPoint(polygon[0])
            elif len(polygon) == 2:
                painter.drawLine(polygon[0], polygon[1])
            elif len(polygon) > 2:
                painter.drawPolygon(polygon)
        painter.restore()

    @staticmethod
    def _ocr_diagnostic_outline_color(diagnostic: dict) -> QColor:
        contrast_passed = bool(diagnostic.get("contrast_passed", False))
        confidence_passed = bool(
            diagnostic.get("confidence_passed", False)
        )
        height_passed = bool(diagnostic.get("height_passed", False))
        overall_passed = bool(
            diagnostic.get(
                "thresholds_passed",
                contrast_passed and confidence_passed and height_passed,
            )
        )
        return QColor("#4ade80" if overall_passed else "#ff6b72")

    @staticmethod
    def _ocr_diagnostic_background_color(
        diagnostic: dict,
    ) -> QColor | None:
        background = diagnostic.get("background_color")
        if not isinstance(background, (list, tuple)) or len(background) < 3:
            return None
        try:
            channels = [
                max(0, min(255, int(channel)))
                for channel in background[:3]
            ]
        except (TypeError, ValueError, OverflowError):
            return None
        return QColor(*channels)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#39424e"))
        if self.frame.isNull():
            painter.setPen(QColor("#8794a7"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "导入视频后显示预览",
            )
            return
        target = self._content_rect()
        painter.drawImage(target, self.frame)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.show_text_mask:
            for diagnostic in self.ocr_diagnostics:
                self._paint_difference_threshold_contours(
                    painter,
                    target,
                    diagnostic.get("color_difference_contours"),
                )
            mask_diagnostics = [
                item
                for item in self.ocr_diagnostics
                if int(item.get("mask_pixel_count", 0)) > 0
            ]
            if mask_diagnostics:
                for diagnostic in mask_diagnostics:
                    pixel_rect = diagnostic.get("pixel_rect")
                    if not isinstance(pixel_rect, (list, tuple)) or len(pixel_rect) != 4:
                        continue
                    self._paint_text_mask(
                        painter,
                        target,
                        tuple(float(value) for value in pixel_rect),
                        diagnostic.get("mask_contours"),
                        diagnostic.get("text_color"),
                        self.frame.width(),
                        self.frame.height(),
                        solid_fallback=True,
                    )
            elif not self.ocr_diagnostics:
                for box in self.detections:
                    self._paint_text_mask(
                        painter,
                        target,
                        (
                            box.x * self.frame.width(),
                            box.y * self.frame.height(),
                            (box.x + box.width) * self.frame.width(),
                            (box.y + box.height) * self.frame.height(),
                        ),
                        box.source_mask_contours,
                        box.text_color,
                        self.frame.width(),
                        self.frame.height(),
                        solid_fallback=True,
                    )
        diagnostics = (
            self.ocr_diagnostics if self.show_recognition_results else ()
        )
        if self.final_ocr_boxes_only:
            diagnostics = [
                item
                for item in diagnostics
                if isinstance(item.get("pixel_rect"), (list, tuple))
                and len(item["pixel_rect"]) == 4
                and all(
                    key in item
                    for key in (
                        "contrast",
                        "confidence_percent",
                        "text_height_px",
                    )
                )
            ]
        has_final_diagnostic_boxes = (
            self.final_ocr_boxes_only and bool(diagnostics)
        )
        has_current_ocr_geometry = not self.final_ocr_boxes_only and any(
            isinstance(item.get("expanded_pixel_rect"), (list, tuple))
            and len(item["expanded_pixel_rect"]) == 4
            and isinstance(item.get("pixel_rect"), (list, tuple))
            and len(item["pixel_rect"]) == 4
            and all(
                key in item
                for key in ("contrast", "confidence_percent", "text_height_px")
            )
            for item in diagnostics
        )
        ocr_labels = []
        painted_detections = []
        detections = [
            box
            for box in self.detections
            if box.manual_overlay
        ]
        if self.show_recognition_results and not has_final_diagnostic_boxes:
            detections.extend(
                box
                for box in self.detections
                if not box.manual_overlay
            )
        for box in detections:
            if not box.manual_overlay and has_current_ocr_geometry:
                continue
            painted_detections.append(box)
            rect = QRectF(
                target.left() + box.x * target.width(),
                target.top() + box.y * target.height(),
                box.width * target.width(),
                box.height * target.height(),
            )
            if box.manual_overlay:
                box_color = (
                    QColor("#4ade80")
                    if box.overlay_id == self.selected_overlay_id
                    else QColor("#93c5fd")
                )
            else:
                box_color = (
                    QColor(*box.source_fill_color)
                    if self.final_ocr_boxes_only
                    else QColor("#f4b85a")
                )
            painter.setPen(QPen(box_color, 3 if box.overlay_id == self.selected_overlay_id else 2))
            if box.manual_overlay and box.overlay_id == self.selected_overlay_id:
                painter.fillRect(rect, QColor(74, 222, 128, 35))
            painter.drawRect(rect)
            values = ()
            if (
                box.ocr_contrast is not None
                and box.ocr_confidence_percent is not None
                and box.ocr_text_height_px is not None
            ):
                values = format_ocr_metrics(
                    box.ocr_contrast,
                    box.ocr_confidence_percent,
                    box.ocr_text_height_px,
                    bool(box.ocr_contrast_passed),
                    bool(box.ocr_confidence_passed),
                    bool(box.ocr_height_passed),
                    box.ocr_heartbeat,
                )
            if self.show_ocr_labels and (box.source_text or values):
                ocr_labels.append(
                    (rect, box.source_text, values, box.text_color)
                )
        for diagnostic in diagnostics:
            pixel_rect = diagnostic.get("pixel_rect")
            expanded_pixel_rect = diagnostic.get("expanded_pixel_rect")
            has_expanded_geometry = (
                isinstance(expanded_pixel_rect, (list, tuple))
                and len(expanded_pixel_rect) == 4
            )
            if self.final_ocr_boxes_only:
                x0, y0, x1, y1 = (
                    float(value) for value in pixel_rect
                )
                rect = QRectF(
                    target.left() + x0 / self.frame.width() * target.width(),
                    target.top() + y0 / self.frame.height() * target.height(),
                    (x1 - x0) / self.frame.width() * target.width(),
                    (y1 - y0) / self.frame.height() * target.height(),
                )
                outline_color = self._ocr_diagnostic_background_color(
                    diagnostic
                )
                painter.setPen(
                    QPen(
                        outline_color
                        or self._ocr_diagnostic_outline_color(diagnostic),
                        2,
                    )
                )
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(rect)
                continue
            if (
                not isinstance(pixel_rect, (list, tuple))
                or len(pixel_rect) != 4
                or "contrast" not in diagnostic
                or "confidence_percent" not in diagnostic
                or "text_height_px" not in diagnostic
                or (
                    not has_expanded_geometry
                    and diagnostic.get("accepted", False)
                    and not has_current_ocr_geometry
                )
            ):
                continue
            if has_expanded_geometry:
                ex0, ey0, ex1, ey1 = (
                    float(value) for value in expanded_pixel_rect
                )
                expanded_rect = QRectF(
                    target.left()
                    + ex0 / self.frame.width() * target.width(),
                    target.top()
                    + ey0 / self.frame.height() * target.height(),
                    (ex1 - ex0) / self.frame.width() * target.width(),
                    (ey1 - ey0) / self.frame.height() * target.height(),
                )
                painter.setPen(QPen(QColor("#f4b85a"), 2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(expanded_rect)
            elif _diagnostic_matches_visible_detection(
                diagnostic,
                painted_detections,
                self.frame.width(),
                self.frame.height(),
            ):
                continue
            x0, y0, x1, y1 = (float(value) for value in pixel_rect)
            rect = QRectF(
                target.left() + x0 / self.frame.width() * target.width(),
                target.top() + y0 / self.frame.height() * target.height(),
                (x1 - x0) / self.frame.width() * target.width(),
                (y1 - y0) / self.frame.height() * target.height(),
            )
            painter.setPen(
                QPen(self._ocr_diagnostic_outline_color(diagnostic), 2)
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            contrast_passed = bool(
                diagnostic.get("contrast_passed", False)
            )
            confidence_passed = bool(
                diagnostic.get("confidence_passed", False)
            )
            height_passed = bool(
                diagnostic.get("height_passed", False)
            )
            ocr_labels.append(
                (
                    rect,
                    str(diagnostic.get("text", "")),
                    format_ocr_metrics(
                        (
                            None
                            if not diagnostic.get("mask_available", True)
                            or diagnostic.get("mask_too_short", False)
                            or diagnostic.get("contrast") is None
                            else float(diagnostic["contrast"])
                        ),
                        float(diagnostic["confidence_percent"]),
                        float(diagnostic["text_height_px"]),
                        contrast_passed,
                        confidence_passed,
                        height_passed,
                        int(diagnostic.get("track_heartbeat", 1)),
                    ),
                    diagnostic.get("text_color"),
                )
            )
        ocr_labels = deduplicate_ocr_labels(ocr_labels)
        placements = resolve_ocr_label_placements(
            target,
            [label[0] for label in ocr_labels],
        )
        for label, placement in zip(ocr_labels, placements):
            rect, source_text, values = label[:3]
            source_color = label[3] if len(label) > 3 else None
            self._paint_ocr_label(
                painter,
                target,
                rect,
                source_text,
                values,
                placement,
                source_color,
            )
        for item in (
            self.exclusions if self.show_exclusions else ()
        ):
            rect = QRectF(
                target.left() + item["x"] * target.width(),
                target.top() + item["y"] * target.height(),
                item["width"] * target.width(),
                item["height"] * target.height(),
            )
            exclusion_id = str(item.get("exclusion_id", ""))
            selected = exclusion_id in self.selected_exclusion_ids
            painter.setPen(
                QPen(
                    QColor("#4ade80" if selected else "#e26d7a"),
                    3 if selected else 2,
                    Qt.PenStyle.SolidLine
                    if selected
                    else Qt.PenStyle.DashLine,
                )
            )
            if selected:
                painter.fillRect(rect, QColor(74, 222, 128, 48))
            painter.drawRect(rect)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for (
            contour,
            area_pixels,
            area_percent,
            min_pixel_difference_percent,
            max_pixel_difference_percent,
            show_area_label,
        ) in self.trigger_components:
            points = QPolygonF(
                [
                    QPointF(
                        target.left() + x * target.width(),
                        target.top() + y * target.height(),
                    )
                    for x, y in contour
                ]
            )
            show_key_difference = (
                self.show_key_differences and show_area_label
            )
            if self.show_image_changes or show_key_difference:
                painter.setPen(QPen(QColor("#ff3030"), 1.25))
                if len(points) == 1:
                    painter.drawPoint(points[0])
                elif len(points) == 2:
                    painter.drawLine(points[0], points[1])
                else:
                    painter.drawPolygon(points)
            if (
                not points
                or not show_key_difference
            ):
                continue

            label = (
                f"{area_pixels}px {area_percent:.4f}% "
                f"min差{min_pixel_difference_percent:.2f}% "
                f"max差{max_pixel_difference_percent:.2f}%"
            )
            label_font = QFont(painter.font())
            label_font.setPointSizeF(7)
            painter.setFont(label_font)
            metrics = painter.fontMetrics()
            label_width = metrics.horizontalAdvance(label) + 6
            label_height = metrics.height() + 2
            anchor = min(points, key=lambda point: (point.y(), point.x()))
            label_x = min(
                max(anchor.x(), target.left()),
                target.right() - label_width,
            )
            label_y = anchor.y() - label_height - 2
            if label_y < target.top():
                label_y = anchor.y() + 2
            label_rect = QRectF(
                label_x,
                label_y,
                label_width,
                label_height,
            )
            painter.setPen(QColor("#ff4d4d"))
            painter.drawText(
                label_rect.adjusted(3, 0, -3, 0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
        if self._drag_start is not None and self._drag_end is not None:
            painter.setPen(QPen(QColor("#45c9b6"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(QRectF(self._drag_start, self._drag_end).normalized())

    def mousePressEvent(self, event) -> None:
        if (
            self.interactive
            and self.selecting_region
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self._drag_start = event.position()
            self._drag_end = event.position()
            self.update()
        elif (
            self.interactive
            and not self.selecting_region
            and event.button() == Qt.MouseButton.LeftButton
        ):
            box = self._overlay_at(event.position())
            if box is not None and box.manual_overlay:
                if self.single_click_select_overlays:
                    self._pressed_overlay = box
                    self.overlay_selected.emit(box)
                    self.update()
                else:
                    self.overlay_activated.emit(box)
            elif self.exclusion_selection_enabled:
                self._selection_candidate = True
                self._drag_start = event.position()
                self._drag_end = event.position()
                self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is not None:
            self._drag_end = event.position()
            self.update()
        elif self.interactive and not self.selecting_region:
            box = self._overlay_at(event.position())
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if box is not None and box.manual_overlay
                else Qt.CursorShape.ArrowCursor
            )

    def mouseReleaseEvent(self, event) -> None:
        if self._pressed_overlay is not None:
            self._pressed_overlay = None
            return
        if self._drag_start is None or self.frame.isNull():
            return
        self._drag_end = event.position()
        content = self._content_rect()
        rect = QRectF(self._drag_start, self._drag_end).normalized().intersected(
            content
        )
        if self._selection_candidate:
            self._selection_candidate = False
            normalized = QRectF(
                (rect.left() - content.left()) / content.width(),
                (rect.top() - content.top()) / content.height(),
                rect.width() / content.width(),
                rect.height() / content.height(),
            )
            selected = {
                str(item["exclusion_id"])
                for item in self.exclusions
                if item.get("exclusion_id")
                and not item.get("overlay_id")
                and normalized.intersects(
                    QRectF(
                        float(item["x"]),
                        float(item["y"]),
                        float(item["width"]),
                        float(item["height"]),
                    )
                )
            }
            if rect.width() <= 3 and rect.height() <= 3:
                selected = {
                    str(item["exclusion_id"])
                    for item in self.exclusions
                    if item.get("exclusion_id")
                    and not item.get("overlay_id")
                    and QRectF(
                        float(item["x"]),
                        float(item["y"]),
                        float(item["width"]),
                        float(item["height"]),
                    ).contains(
                        (rect.center().x() - content.left()) / content.width(),
                        (rect.center().y() - content.top()) / content.height(),
                    )
                }
            self.selected_exclusion_ids = selected
            self.exclusions_selected.emit(tuple(sorted(selected)))
            self._drag_start = None
            self._drag_end = None
            self.update()
            return
        if rect.width() > 2 and rect.height() > 2:
            self.region_added.emit(
                {
                    "x": (rect.left() - content.left()) / content.width(),
                    "y": (rect.top() - content.top()) / content.height(),
                    "width": rect.width() / content.width(),
                    "height": rect.height() / content.height(),
                }
            )
        self._drag_start = None
        self._drag_end = None
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        if (
            not self.interactive
            or not self.single_click_select_overlays
            or event.button() != Qt.MouseButton.LeftButton
        ):
            return
        box = self._overlay_at(event.position())
        if box is not None and box.manual_overlay:
            self.overlay_activated.emit(box)


class _RemovalSpaceShortcutFilter(QObject):
    _SPACE_PRESERVING_WIDGETS = (
        "QAbstractSpinBox",
        "QComboBox",
        "QLineEdit",
        "QPlainTextEdit",
        "QTextEdit",
    )

    def __init__(self, page: QWidget) -> None:
        super().__init__(page)
        self._page = page

    def eventFilter(self, watched, event) -> bool:
        if (
            event.type() != QEvent.Type.KeyPress
            or event.key() != Qt.Key.Key_Space
            or event.modifiers() != Qt.KeyboardModifier.NoModifier
            or event.isAutoRepeat()
            or not self._page.isVisible()
            or not isinstance(watched, QWidget)
            or (
                watched is not self._page
                and not self._page.isAncestorOf(watched)
            )
        ):
            return False

        focus_widget = QApplication.focusWidget()
        if focus_widget is not None and any(
            focus_widget.inherits(class_name)
            for class_name in self._SPACE_PRESERVING_WIDGETS
        ):
            return False

        button = self._page.interrupt_resume_button
        if not button.isEnabled():
            return False
        button.click()
        return True


class TextRemovalPage(QWidget):
    video_requested = Signal()
    batch_queue_requested = Signal()
    seek_requested = Signal(float)
    play_requested = Signal()
    preview_options_changed = Signal(bool, bool, float)
    scan_display_options_changed = Signal(bool, bool, bool)
    process_requested = Signal(object, bool, float)
    processing_options_changed = Signal(str, str)
    interrupt_resume_requested = Signal()
    cancel_requested = Signal()
    export_requested = Signal(object)
    mode_changed = Signal(str)
    status_changed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.video_path = ""
        self.duration = 0.0
        self._pending_timeline_seek: float | None = None
        self.segments: list[TranslationSegment] = []
        self._active_segment_index = -1
        self._canvas_mode = "mouse"
        self._theme_color: QColor | None = None
        self._default_processing_mode = WORD_BLOCK_MODE
        self._default_repair_mode = LOCAL_REPAIR
        self._selected_exclusion_ids: set[str] = set()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 2, 0, 2)
        root.setSpacing(4)
        self.open_video_button = QPushButton("批量导入")
        self.open_video_button.setToolTip(
            "可一次选择多个视频；导入后点击处理，将逐个识别并自动导出。"
        )
        self.open_video_button.clicked.connect(self.video_requested.emit)
        self.batch_queue_button = QPushButton("查看队列 (0)")
        self.batch_queue_button.setObjectName("removalBatchQueueButton")
        self.batch_queue_button.clicked.connect(
            self.batch_queue_requested.emit
        )
        self.add_segment_button = QPushButton("添加分段")
        self.add_segment_button.clicked.connect(self._add_segment)
        self.delete_segment_button = QPushButton("删除分段")
        self.delete_segment_button.clicked.connect(self._prompt_delete_segment)
        self.processing_label = QLabel("文字处理方式")
        self.mask_combo = QComboBox()
        self.mask_combo.addItem("按字块填充", WORD_BLOCK_MODE)
        self.mask_combo.addItem("按字符填充", CHARACTER_MODE)
        self.fill_label = QLabel("填充颜色推算")
        self.fill_combo = QComboBox()
        self.fill_combo.addItem("仅单帧邻近修复", LOCAL_REPAIR)
        self.fill_combo.addItem("优先前后干净帧", SCENE_FRAME_REPAIR)
        self.fill_combo.addItem("纯色填充", TEXTBOX_FILL)
        self.ignore_button = QPushButton("忽略区域选择")
        self.clear_one_button = QPushButton("清除忽略选择")
        self.clear_all_button = QPushButton("清除全部忽略")
        self.mouse_mode_button = QPushButton("鼠标")
        for button, action_id in (
            (self.ignore_button, "exclude_region"),
            (self.clear_one_button, "clear_region"),
            (self.clear_all_button, "clear_all"),
            (self.mouse_mode_button, "mouse_mode"),
        ):
            button.setProperty("actionId", action_id)
        self.clear_all_button.setProperty("role", "danger")
        self.process_button = QPushButton("开始处理")
        self.start_from_beginning_checkbox = QCheckBox("从头开始处理")
        self.start_from_beginning_checkbox.setObjectName(
            "removalStartFromBeginning"
        )
        self.start_from_beginning_checkbox.setToolTip(
            "勾选后从视频开头扫描；未勾选时从时间轴当前播放头位置扫描。"
        )
        self.cancel_button = QPushButton("彻底取消")
        self.interrupt_resume_button = QPushButton("中断")
        self.process_button.setFixedWidth(164)
        self.interrupt_resume_button.setFixedWidth(112)
        self.batch_queue_button.setFixedWidth(136)
        self.interrupt_resume_button.setToolTip(
            "中断或继续处理；也可按空格键"
        )
        self.process_button.setProperty("role", "primary")
        self.cancel_button.setProperty("role", "danger")
        self.export_button = QPushButton("导出去字视频 + 原文 ASS")

        self.source_canvas = DetectionCanvas(interactive=True)
        self.source_canvas.exclusion_selection_enabled = True
        self.result_canvas = DetectionCanvas()
        self.result_canvas.show_ocr_labels = False
        self.result_canvas.show_exclusions = False
        self.result_canvas.final_ocr_boxes_only = True
        self.result_canvas.set_overlay_visibility(
            recognition_results=False,
            image_changes=False,
            key_differences=False,
        )
        self.repair_preview_checkbox = QCheckBox("修复预览")
        self.repair_preview_checkbox.setObjectName("repairPreviewToggle")
        self.repair_preview_checkbox.setToolTip(
            "按视频时间间隔计算并显示右侧修复结果；间隔设为 0 时每个扫描帧都预览；关闭可跳过修复预览运算。"
        )
        self.repair_preview_checkbox.setChecked(
            DEFAULT_REPAIR_PREVIEW_ENABLED
        )
        self.repair_preview_checkbox.setFixedHeight(_PANEL_HEADER_H)
        self.repair_preview_checkbox.setStyleSheet(
            """
            QCheckBox {
                color: #e7edf5;
                background: transparent;
                spacing: 3px;
                font-size: 11px;
            }
            QCheckBox::indicator {
                width: 12px;
                height: 12px;
                border: 1px solid #ffffff;
                border-radius: 3px;
                background: #171e29;
            }
            QCheckBox::indicator:checked {
                border-color: #6bd4c4;
                background: #238f83;
            }
            """
        )
        self.repair_preview_interval_label = QLabel("预览间隔")
        self.repair_preview_interval_label.setProperty("styleRole", "hint")
        self.repair_preview_interval = QDoubleSpinBox()
        self.repair_preview_interval.setObjectName("repairPreviewInterval")
        self.repair_preview_interval.setRange(0.0, 60.0)
        self.repair_preview_interval.setDecimals(1)
        self.repair_preview_interval.setSingleStep(0.5)
        self.repair_preview_interval.setSuffix(" 秒")
        self.repair_preview_interval.setFixedHeight(_PANEL_HEADER_H)
        self.repair_preview_interval.setFixedWidth(108)
        self.repair_preview_interval.setStyleSheet(
            """
            QDoubleSpinBox {
                color: #ffffff;
                background: #000000;
                border: 1px solid #ffffff;
                border-radius: 3px;
                padding: 0 4px;
            }
            QDoubleSpinBox::up-button,
            QDoubleSpinBox::down-button {
                background: #000000;
                border: none;
                width: 12px;
            }
            QDoubleSpinBox::up-arrow,
            QDoubleSpinBox::down-arrow {
                width: 0;
                height: 0;
            }
            QDoubleSpinBox::up-arrow {
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-bottom: 5px solid #ffffff;
            }
            QDoubleSpinBox::down-arrow {
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 5px solid #ffffff;
            }
            """
        )
        self.repair_preview_interval.setValue(
            DEFAULT_REPAIR_PREVIEW_INTERVAL_SECONDS
        )
        repair_preview_controls = QWidget()
        repair_preview_layout = QHBoxLayout(repair_preview_controls)
        repair_preview_layout.setContentsMargins(0, 0, 0, 0)
        repair_preview_layout.setSpacing(6)
        self.recognition_results_checkbox = QCheckBox("识别结果")
        self.text_mask_checkbox = QCheckBox("文字 mask")
        self.image_changes_checkbox = QCheckBox("图像变化")
        self.key_difference_blocks_checkbox = QCheckBox("关键差异块")
        for checkbox, object_name, tooltip in (
            (
                self.recognition_results_checkbox,
                "recognitionResultsToggle",
                "关闭后仍执行 OCR 和轨迹更新，只隐藏识别框与候选质量诊断显示。",
            ),
            (
                self.text_mask_checkbox,
                "textMaskToggle",
                "叠加 OCR 识别出的文字色差 mask；有轮廓时按轮廓显示，"
                "只有像素区域没有轮廓时显示实心区域。",
            ),
            (
                self.image_changes_checkbox,
                "imageChangesToggle",
                "关闭后跳过变化区域轮廓和显示数据生成；帧差判断仍用于触发 OCR。",
            ),
            (
                self.key_difference_blocks_checkbox,
                "keyDifferenceBlocksToggle",
                "关闭后跳过关键差异块筛选和像素极值统计；帧差判断仍正常运行。",
            ),
        ):
            checkbox.setObjectName(object_name)
            checkbox.setToolTip(tooltip)
            checkbox.setChecked(True)
            checkbox.setFixedHeight(_PANEL_HEADER_H)
            checkbox.setStyleSheet(
                """
                QCheckBox {
                    color: #e7edf5;
                    background: transparent;
                    spacing: 3px;
                    font-size: 11px;
                }
                QCheckBox::indicator {
                    width: 12px;
                    height: 12px;
                    border: 1px solid #ffffff;
                    border-radius: 3px;
                    background: #171e29;
                }
                QCheckBox::indicator:checked {
                    border-color: #6bd4c4;
                    background: #238f83;
                }
                """
            )
        self.text_mask_checkbox.setChecked(False)
        repair_preview_layout.addWidget(self.text_mask_checkbox)
        repair_preview_layout.addWidget(self.repair_preview_checkbox)
        repair_preview_layout.addWidget(self.repair_preview_interval_label)
        repair_preview_layout.addWidget(self.repair_preview_interval)
        overlay_controls = QWidget()
        overlay_controls_layout = QHBoxLayout(overlay_controls)
        overlay_controls_layout.setContentsMargins(0, 0, 0, 0)
        overlay_controls_layout.setSpacing(6)
        for checkbox in (
            self.recognition_results_checkbox,
            self.image_changes_checkbox,
            self.key_difference_blocks_checkbox,
        ):
            overlay_controls_layout.addWidget(checkbox)
        self.recognition_results_checkbox.toggled.connect(
            lambda visible: self._set_recognition_results_visibility(
                recognition_results=visible
            )
        )
        self.text_mask_checkbox.toggled.connect(
            lambda visible: self.result_canvas.set_overlay_visibility(
                recognition_results=visible,
                text_mask=visible,
            )
        )
        self.image_changes_checkbox.toggled.connect(
            lambda visible: self.source_canvas.set_overlay_visibility(
                image_changes=visible
            )
        )
        self.key_difference_blocks_checkbox.toggled.connect(
            lambda visible: self.source_canvas.set_overlay_visibility(
                key_differences=visible
            )
        )
        for checkbox in (
            self.recognition_results_checkbox,
            self.image_changes_checkbox,
            self.key_difference_blocks_checkbox,
        ):
            checkbox.toggled.connect(
                self._emit_scan_display_options
            )
        self.video_row = _dual_panel_row(
            _video_panel(
                "文字识别结果",
                "矩形框标记字幕位置",
                self.source_canvas,
                header_controls=overlay_controls,
            ),
            _video_panel(
                "去字预览",
                "遮罩与背景修复效果",
                self.result_canvas,
                header_controls=repair_preview_controls,
            ),
        )
        root.addWidget(self.video_row, 0)

        self.timeline = TimelineWidget()
        playback_layout, playback = _build_playback_row()
        self.play_button = playback["play"]
        self.play_button.clicked.connect(self.play_requested.emit)
        self.speed_combo = playback["speed"]
        self.time_label = playback["time"]
        self.zoom_label = playback["zoom_label"]
        self.zoom_slider = playback["zoom_slider"]
        self.timeline.seek_requested.connect(self._remember_timeline_seek)
        self.timeline.seek_finished.connect(self._remember_timeline_seek)
        self.zoom_slider.valueChanged.connect(self.timeline.set_zoom)
        self.timeline.zoom_changed.connect(self._sync_zoom_slider)
        self.timeline.time_ranges_selected.connect(
            self._time_ranges_selected
        )
        self.timeline.time_range_changed.connect(
            self._time_range_changed
        )
        self.source_canvas.exclusions_selected.connect(
            self._canvas_exclusions_selected
        )
        root.addLayout(playback_layout)
        root.addWidget(self.timeline)

        option_row = QHBoxLayout()
        option_row.setSpacing(7)
        option_row.addWidget(self.processing_label)
        option_row.addWidget(self.mask_combo)
        option_row.addWidget(self.fill_label)
        option_row.addWidget(self.fill_combo)
        option_row.addWidget(self.ignore_button)
        option_row.addWidget(self.clear_one_button)
        option_row.addWidget(self.clear_all_button)
        option_row.addWidget(self.mouse_mode_button)
        option_row.addStretch(1)

        action_row = QHBoxLayout()
        for widget in (
            self.add_segment_button,
            self.delete_segment_button,
            self.process_button,
            self.start_from_beginning_checkbox,
            self.cancel_button,
            self.interrupt_resume_button,
            self.export_button,
            self.open_video_button,
            self.batch_queue_button,
        ):
            action_row.addWidget(widget)
        action_row.addStretch(1)

        bottom = QWidget()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 9, 0, 0)
        bottom_layout.setSpacing(6)
        bottom_layout.addLayout(option_row)
        bottom_layout.addLayout(action_row)
        bottom.setFixedHeight(BOTTOM_BAR_HEIGHT + 9)
        root.addWidget(bottom)
        root.addStretch(1)
        self.mask_combo.currentIndexChanged.connect(self._save_selected_options)
        self.mask_combo.currentIndexChanged.connect(
            self._sync_fill_algorithm_visibility
        )
        self.fill_combo.currentIndexChanged.connect(self._save_selected_options)
        self._sync_fill_algorithm_visibility()
        self.ignore_button.clicked.connect(
            lambda: self._set_canvas_mode("exclude")
        )
        self.clear_one_button.clicked.connect(
            lambda: self._set_canvas_mode("clear_region")
        )
        self.clear_all_button.clicked.connect(self._clear_all_exclusions)
        self.mouse_mode_button.clicked.connect(
            lambda: self._set_canvas_mode("mouse")
        )
        self.repair_preview_checkbox.toggled.connect(
            self._preview_controls_changed
        )
        self.text_mask_checkbox.toggled.connect(
            self._preview_controls_changed
        )
        self.repair_preview_interval.valueChanged.connect(
            self._preview_controls_changed
        )
        self.process_button.clicked.connect(self._request_process)
        self.interrupt_resume_button.clicked.connect(
            self.interrupt_resume_requested.emit
        )
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        self.export_button.clicked.connect(self.export_requested.emit)
        self.source_canvas.region_added.connect(self._handle_canvas_selection)
        self.source_canvas.overlay_activated.connect(
            self._confirm_remove_manual_overlay
        )
        self._processing = False
        self._resumable = False
        self._supports_interrupt = True
        self._cancel_pending = False
        self._interrupt_pending = False
        self._batch_queue_paths: list[str] = []
        self._batch_active = False
        self._batch_paused = False
        self._batch_completed_count = 0
        self._batch_total_count = 0
        self.set_processing(False)
        app = QApplication.instance()
        if app is not None:
            self._space_shortcut_filter = _RemovalSpaceShortcutFilter(self)
            app.installEventFilter(self._space_shortcut_filter)

    def set_batch_queue(
        self,
        paths: list[str],
        *,
        active: bool = False,
        paused: bool = False,
        completed_count: int = 0,
        total_count: int = 0,
    ) -> None:
        self._batch_queue_paths = list(paths)
        self._batch_active = active
        self._batch_paused = paused
        self._batch_completed_count = completed_count
        self._batch_total_count = total_count
        self.batch_queue_button.setText(
            f"查看队列 ({len(self._batch_queue_paths)})"
        )
        self.batch_queue_button.setVisible(
            len(self._batch_queue_paths) > 1
        )
        self.batch_queue_button.setEnabled(
            len(self._batch_queue_paths) > 1
        )
        self.batch_queue_button.setToolTip(
            "\n".join(self._batch_queue_paths)
            if self._batch_queue_paths
            else "批量导入的视频会显示在这里。"
        )
        self._update_processing_controls()

    def set_preview_options(
        self,
        repair_enabled: bool,
        mask_enabled: bool,
        interval_seconds: float,
    ) -> None:
        repair_enabled = normalize_repair_preview_enabled(repair_enabled)
        mask_enabled = normalize_repair_preview_enabled(mask_enabled)
        self.repair_preview_checkbox.blockSignals(True)
        self.text_mask_checkbox.blockSignals(True)
        self.repair_preview_interval.blockSignals(True)
        self.repair_preview_checkbox.setChecked(repair_enabled)
        self.text_mask_checkbox.setChecked(mask_enabled)
        self.repair_preview_interval.setValue(
            normalize_repair_preview_interval_seconds(interval_seconds)
        )
        self.repair_preview_interval.blockSignals(False)
        self.text_mask_checkbox.blockSignals(False)
        self.repair_preview_checkbox.blockSignals(False)
        self.result_canvas.set_overlay_visibility(
            recognition_results=mask_enabled,
            text_mask=mask_enabled,
        )
        if not repair_enabled and not mask_enabled:
            self.result_canvas.set_frame(QImage())

    def set_scan_display_options(
        self,
        recognition_enabled: bool,
        image_changes_enabled: bool,
        key_difference_blocks_enabled: bool,
    ) -> None:
        checkboxes = (
            self.recognition_results_checkbox,
            self.image_changes_checkbox,
            self.key_difference_blocks_checkbox,
        )
        for checkbox in checkboxes:
            checkbox.blockSignals(True)
        self.recognition_results_checkbox.setChecked(recognition_enabled)
        self.image_changes_checkbox.setChecked(image_changes_enabled)
        self.key_difference_blocks_checkbox.setChecked(
            key_difference_blocks_enabled
        )
        for checkbox in checkboxes:
            checkbox.blockSignals(False)
        self.source_canvas.set_overlay_visibility(
            recognition_results=recognition_enabled,
            image_changes=image_changes_enabled,
            key_differences=key_difference_blocks_enabled,
        )
    def _set_recognition_results_visibility(
        self,
        *,
        recognition_results: bool,
    ) -> None:
        self.source_canvas.set_overlay_visibility(
            recognition_results=recognition_results,
        )

    def scan_display_options(self) -> tuple[bool, bool, bool]:
        return (
            self.recognition_results_checkbox.isChecked(),
            self.image_changes_checkbox.isChecked(),
            self.key_difference_blocks_checkbox.isChecked(),
        )

    def _emit_scan_display_options(self, *_args) -> None:
        self.scan_display_options_changed.emit(
            *self.scan_display_options()
        )

    def preview_options(self) -> tuple[bool, bool, float]:
        return (
            self.repair_preview_checkbox.isChecked(),
            self.text_mask_checkbox.isChecked(),
            self.repair_preview_interval.value(),
        )

    def _preview_controls_changed(self, *_args) -> None:
        repair_enabled, mask_enabled, interval_seconds = (
            self.preview_options()
        )
        if not repair_enabled:
            if mask_enabled and not self.source_canvas.frame.isNull():
                self.result_canvas.set_frame(self.source_canvas.frame)
                self.result_canvas.set_detections(
                    self.source_canvas.detections
                )
                self.result_canvas.set_ocr_diagnostics(
                    self.source_canvas.ocr_diagnostics
                )
            else:
                self.result_canvas.set_frame(QImage())
        self.preview_options_changed.emit(
            repair_enabled,
            mask_enabled,
            interval_seconds,
        )

    def set_theme_color(self, color: QColor) -> None:
        """设置内容区主题底色，由页面自绘，保证能真正显示出来。"""
        self._theme_color = QColor(color) if color is not None else None
        self.update()

    def paintEvent(self, event) -> None:
        if self._theme_color is not None and self._theme_color.isValid():
            painter = QPainter(self)
            painter.fillRect(self.rect(), self._theme_color)
            painter.end()
        else:
            super().paintEvent(event)

    def set_video(self, path: str, duration: float) -> None:
        self._set_processing_options(
            self._default_processing_mode,
            self._default_repair_mode,
        )
        self._pending_timeline_seek = None
        self.video_path = path
        self.duration = max(0.0, duration)
        self._set_canvas_mode("mouse")
        self.timeline.set_video_path(path)
        blank = QImage()
        self.source_canvas.set_frame(blank)
        self.result_canvas.set_frame(blank)
        self.segments = [
            TranslationSegment(
                start=0.0,
                end=self.duration or None,
                repair_mode=str(self.fill_combo.currentData()),
                removal_mask_mode=(
                    GLYPH_MASK
                    if self.mask_combo.currentData() == CHARACTER_MODE
                    else RECTANGLE_MASK
                ),
                text_processing_mode=str(self.mask_combo.currentData()),
            )
        ]
        self._selected_exclusion_ids.clear()
        self.timeline.set_state(self.duration, 0.0, self.segments)
        self._refresh_segments()
        self._show_status(
            "视频已载入，可添加分段并设置每段去字方式。"
            if path
            else "当前视频已关闭。"
        )
        self.export_button.setEnabled(False)
        self._update_processing_controls()

    def set_default_processing_options(
        self,
        processing_mode: str,
        repair_mode: str,
    ) -> None:
        self._default_processing_mode = infer_text_processing_mode(
            processing_mode,
            repair_mode,
        )
        self._default_repair_mode = normalize_repair_algorithm(
            repair_mode,
            LOCAL_REPAIR,
        )
        if not self.video_path:
            self._set_processing_options(
                self._default_processing_mode,
                self._default_repair_mode,
            )

    def _set_processing_options(
        self,
        processing_mode: str,
        repair_mode: str,
    ) -> None:
        self.mask_combo.blockSignals(True)
        self.fill_combo.blockSignals(True)
        self.mask_combo.setCurrentIndex(
            max(0, self.mask_combo.findData(processing_mode))
        )
        self.fill_combo.setCurrentIndex(
            max(0, self.fill_combo.findData(repair_mode))
        )
        self.fill_combo.blockSignals(False)
        self.mask_combo.blockSignals(False)
        self._sync_fill_algorithm_visibility()

    def set_duration(self, duration: float) -> None:
        self.duration = max(0.0, duration)
        self.timeline.set_state(
            self.duration,
            self.timeline.position,
            self.segments,
        )
        self._refresh_exclusion_timeline()

    def set_position(self, position: float) -> None:
        position = min(self.duration, max(0.0, position))
        pending_seek = self._pending_timeline_seek
        if pending_seek is not None:
            if abs(position - pending_seek) <= 0.25:
                self._pending_timeline_seek = None
            else:
                position = pending_seek
        self.time_label.setText(
            f"{self._format_time(position)} / {self._format_time(self.duration)}"
        )
        if self.timeline.isEnabled():
            self.timeline.set_state(self.duration, position, self.segments)
        self._sync_segment_for_position(position)
        self._sync_visible_exclusions(position)

    def _remember_timeline_seek(self, position: float) -> None:
        self._pending_timeline_seek = min(
            self.duration,
            max(0.0, float(position)),
        )
        self.seek_requested.emit(self._pending_timeline_seek)

    def set_playing(self, playing: bool) -> None:
        self.play_button.setText("⏸ 暂停" if playing else "▶ 播放")

    def set_frame(self, image: QImage, position: float) -> None:
        self.source_canvas.set_frame(image)
        self._sync_segment_for_position(position)
        self._sync_visible_exclusions(position)
        self._refresh_exclusion_timeline()
        if not self.timeline.isEnabled():
            return
        self.source_canvas.set_detections(
            self._active_manual_overlays(
                self._selected_segment(),
                position,
            )
        )
        self.result_canvas.set_frame(image)
        self.result_canvas.set_detections([])
        self.time_label.setText(
            f"{self._format_time(position)} / {self._format_time(self.duration)}"
        )
        self.timeline.set_state(self.duration, position, self.segments)

    def _sync_zoom_slider(self, value: int) -> None:
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(value)
        self.zoom_slider.blockSignals(False)

    @staticmethod
    def _format_time(seconds: float) -> str:
        total = max(0, int(seconds))
        return f"{total // 60:02}:{total % 60:02}"

    def _refresh_segments(self) -> None:
        self._active_segment_index = -1
        self._sync_segment_for_position(self.timeline.position)

    def _selected_segment(self) -> TranslationSegment | None:
        index = self._active_segment_index
        return self.segments[index] if 0 <= index < len(self.segments) else None

    def _segment_index_at(self, timestamp: float) -> int:
        if not self.segments:
            return -1
        timestamp = min(self.duration, max(0.0, timestamp))
        for index, segment in enumerate(self.segments):
            end = self.duration if segment.end is None else segment.end
            if segment.start <= timestamp < end:
                return index
            if index == len(self.segments) - 1 and timestamp == end:
                return index
        return -1

    def _sync_segment_for_position(self, timestamp: float) -> None:
        index = self._segment_index_at(timestamp)
        if index < 0 or index == self._active_segment_index:
            return
        self._active_segment_index = index
        self._load_segment_options(index, timestamp)
        self._refresh_exclusion_timeline()

    def _ensure_exclusion_ids(
        self,
        segment: TranslationSegment | None,
    ) -> None:
        if segment is None:
            return
        for item in segment.exclusions:
            if not item.get("overlay_id"):
                item.setdefault("exclusion_id", uuid4().hex)

    def _refresh_exclusion_timeline(self) -> None:
        segment = self._selected_segment()
        if segment is None:
            self.timeline.set_time_ranges([], ())
            return
        self._ensure_exclusion_ids(segment)
        ranges = []
        for item in segment.exclusions:
            if item.get("overlay_id"):
                continue
            start = item.get("start_time")
            end = item.get("end_time")
            ranges.append(
                {
                    "id": str(item["exclusion_id"]),
                    "start": (
                        segment.start if start is None else float(start)
                    ),
                    "end": (
                        self.duration if end is None else float(end)
                    ),
                }
            )
        available = {item["id"] for item in ranges}
        self._selected_exclusion_ids.intersection_update(available)
        self.source_canvas.selected_exclusion_ids = set(
            self._selected_exclusion_ids
        )
        self.timeline.set_time_ranges(
            ranges,
            self._selected_exclusion_ids,
        )
        self.source_canvas.update()

    def _sync_visible_exclusions(self, timestamp: float) -> None:
        segment = self._selected_segment()
        if segment is None:
            self.source_canvas.set_exclusions([])
            self.result_canvas.set_exclusions([])
            return
        self._ensure_exclusion_ids(segment)
        visible = [
            item
            for item in segment.exclusions
            if (
                item.get("start_time") is not None
                and item.get("end_time") is not None
                and float(item["start_time"]) == float(item["end_time"])
            )
            or (
                (
                    item.get("start_time") is None
                    or float(item["start_time"]) <= timestamp
                )
                and (
                    item.get("end_time") is None
                    or timestamp < float(item["end_time"])
                )
            )
        ]
        self.source_canvas.set_exclusions(visible)
        self.result_canvas.set_exclusions(visible)

    def _time_ranges_selected(self, identifiers) -> None:
        self._selected_exclusion_ids = set(identifiers)
        self.source_canvas.selected_exclusion_ids = set(
            self._selected_exclusion_ids
        )
        self.source_canvas.update()
        self._refresh_exclusion_timeline()

    def _canvas_exclusions_selected(self, identifiers) -> None:
        self._time_ranges_selected(identifiers)

    def _time_range_changed(
        self,
        identifiers,
        start: float,
        end: float,
    ) -> None:
        segment = self._selected_segment()
        if segment is None:
            return
        start = min(self.duration, max(segment.start, start))
        segment_end = self.duration if segment.end is None else segment.end
        end = min(segment_end, max(start, end))
        selected = set(identifiers)
        for item in segment.exclusions:
            if (
                not item.get("overlay_id")
                and item.get("exclusion_id") in selected
            ):
                item["start_time"] = start
                item["end_time"] = end
        self._selected_exclusion_ids = selected
        self._refresh_exclusion_timeline()
        self._sync_visible_exclusions(self.timeline.position)
        self._show_status(
            f"已将 {len(selected)} 个忽略区域的生效时间调整为 "
            f"{start:.2f}s - {end:.2f}s。"
        )

    def _load_segment_options(
        self,
        index: int,
        timestamp: float | None = None,
    ) -> None:
        if not 0 <= index < len(self.segments):
            return
        segment = self.segments[index]
        processing_mode = infer_text_processing_mode(
            segment.text_processing_mode,
            segment.repair_mode,
            segment.removal_mask_mode,
        )
        algorithm = normalize_repair_algorithm(
            segment.repair_mode,
            LOCAL_REPAIR,
        )
        self.mask_combo.blockSignals(True)
        self.fill_combo.blockSignals(True)
        self.mask_combo.setCurrentIndex(
            max(0, self.mask_combo.findData(processing_mode))
        )
        self.fill_combo.setCurrentIndex(
            max(0, self.fill_combo.findData(algorithm))
        )
        self.mask_combo.blockSignals(False)
        self.fill_combo.blockSignals(False)
        self._sync_fill_algorithm_visibility()
        self._ensure_exclusion_ids(segment)
        self._sync_visible_exclusions(
            self.timeline.position if timestamp is None else timestamp
        )
        self.source_canvas.set_detections(
            self._active_manual_overlays(
                segment,
                self.timeline.position if timestamp is None else timestamp,
            )
        )

    def _save_selected_options(self, _index: int = -1) -> None:
        processing_mode = str(self.mask_combo.currentData())
        algorithm = normalize_repair_algorithm(
            str(self.fill_combo.currentData()),
            LOCAL_REPAIR,
        )
        self._default_processing_mode = processing_mode
        self._default_repair_mode = algorithm
        self.processing_options_changed.emit(processing_mode, algorithm)
        segment = self._selected_segment()
        if segment is None:
            return
        _, mask_mode = resolve_repair_options(
            processing_mode,
            algorithm,
            segment.removal_mask_mode,
            LOCAL_REPAIR,
        )
        segment.text_processing_mode = processing_mode
        segment.removal_mask_mode = mask_mode
        segment.repair_mode = algorithm

    def _sync_fill_algorithm_visibility(self, _index: int = -1) -> None:
        self.fill_label.setVisible(True)
        self.fill_combo.setVisible(True)

    def _add_segment(self) -> None:
        if not self.video_path:
            return
        current_time = min(self.duration, self.timeline.position)
        self._sync_segment_for_position(current_time)
        previous = self._selected_segment()
        if previous is None:
            return
        previous_end = (
            self.duration if previous.end is None else previous.end
        )
        if not previous.start < current_time < previous_end:
            self._show_status(
                "请将时间标尺停在当前分段内部，再添加分段。"
            )
            return
        previous_index = self._active_segment_index
        new_segment = deepcopy(previous)
        new_segment.start = current_time
        new_segment.end = previous_end
        overlay_id_map = {}
        for box in new_segment.overlays:
            previous_id = box.overlay_id
            box.overlay_id = uuid4().hex
            overlay_id_map[previous_id] = box.overlay_id
        for exclusion in new_segment.exclusions:
            overlay_id = exclusion.get("overlay_id")
            if overlay_id in overlay_id_map:
                exclusion["overlay_id"] = overlay_id_map[overlay_id]
        self._clip_segment_exclusions(
            previous.exclusions,
            previous.start,
            current_time,
        )
        self._clip_segment_exclusions(
            new_segment.exclusions,
            current_time,
            previous_end,
        )
        self._clip_segment_overlays(previous, previous.start, current_time)
        self._clip_segment_overlays(new_segment, current_time, previous_end)
        previous.end = current_time
        self.segments.insert(previous_index + 1, new_segment)
        self._refresh_segments()
        self.timeline.set_state(self.duration, current_time, self.segments)
        self._sync_segment_for_position(current_time)
        self._update_processing_controls()
        self._show_status(
            f"已在 {self._format_time(current_time)} 处分段。"
        )

    @staticmethod
    def _clip_segment_overlays(
        segment: TranslationSegment,
        start: float,
        end: float,
    ) -> None:
        clipped: list[OverlayBox] = []
        for box in segment.overlays:
            box_start = (
                start
                if box.start_time is None
                else max(start, box.start_time)
            )
            box_end = (
                end if box.end_time is None else min(end, box.end_time)
            )
            if box_start >= box_end:
                continue
            box.start_time = box_start
            box.end_time = box_end
            clipped.append(box)
        segment.overlays = clipped

    @staticmethod
    def _clip_segment_exclusions(
        exclusions: list[dict],
        start: float,
        end: float,
    ) -> None:
        for item in exclusions:
            if item.get("start_time") is not None:
                item["start_time"] = max(start, float(item["start_time"]))
            if item.get("end_time") is not None:
                item["end_time"] = min(end, float(item["end_time"]))

    def _prompt_delete_segment(self) -> None:
        self._sync_segment_for_position(self.timeline.position)
        index = self._active_segment_index
        if len(self.segments) <= 1 or index < 0:
            self._show_status("至少保留一个分段。")
            return

        dialog = QMessageBox(self)
        dialog.setWindowTitle("删除分段")
        dialog.setText("删除当前分段后，选择将相邻分段合并到哪一侧：")
        dialog.setStandardButtons(QMessageBox.StandardButton.NoButton)
        previous_button = None
        next_button = None
        if index > 0:
            previous_button = dialog.addButton(
                "合并到前一段",
                QMessageBox.ButtonRole.AcceptRole,
            )
        if index + 1 < len(self.segments):
            next_button = dialog.addButton(
                "合并到后一段",
                QMessageBox.ButtonRole.AcceptRole,
            )
        cancel_button = dialog.addButton(
            "取消",
            QMessageBox.ButtonRole.RejectRole,
        )
        dialog.setDefaultButton(cancel_button)
        dialog.exec()
        clicked = dialog.clickedButton()
        if clicked is previous_button:
            self._merge_segment(index, "previous")
        elif clicked is next_button:
            self._merge_segment(index, "next")

    def _merge_segment(self, index: int, direction: str) -> bool:
        if not 0 <= index < len(self.segments) or len(self.segments) <= 1:
            return False
        removed = self.segments[index]
        if direction == "previous" and index > 0:
            target = self.segments[index - 1]
            target.end = removed.end
        elif direction == "next" and index + 1 < len(self.segments):
            target = self.segments[index + 1]
            target.start = removed.start
        else:
            return False

        target.overlays.extend(deepcopy(removed.overlays))
        self.segments.pop(index)
        playhead = self.timeline.position
        self._refresh_segments()
        self.timeline.set_state(self.duration, playhead, self.segments)
        self._sync_segment_for_position(playhead)
        self._update_processing_controls()
        self._show_status(
            "已删除分段，并合并到"
            + ("前一段。" if direction == "previous" else "后一段。")
        )
        return True

    def _show_status(self, message: str) -> None:
        self.status_changed.emit(message)

    def _active_manual_overlays(
        self,
        segment: TranslationSegment | None,
        timestamp: float,
    ) -> list[OverlayBox]:
        if segment is None:
            return []
        return [
            box
            for box in segment.overlays
            if box.manual_overlay
            and (box.start_time is None or box.start_time <= timestamp)
            and (box.end_time is None or timestamp < box.end_time)
        ]

    def _set_canvas_mode(self, mode: str) -> None:
        if mode != "mouse" and self.source_canvas.frame.isNull():
            self._show_status("请先导入视频，再选择画面区域。")
            return
        self._canvas_mode = mode
        selecting = mode in {"manual", "exclude", "clear_region"}
        self.source_canvas.selecting_region = selecting
        self.source_canvas.exclusion_selection_enabled = mode == "mouse"
        self.source_canvas.setCursor(
            Qt.CursorShape.CrossCursor
            if selecting
            else Qt.CursorShape.ArrowCursor
        )
        self.mode_changed.emit(mode)
        if mode == "mouse":
            self._show_status(
                "鼠标模式：点击手动覆盖框可删除。"
            )
        elif mode == "manual":
            self._show_status("在左侧画面拖出需要手动覆盖的文字区域。")
        elif mode == "exclude":
            self._show_status(
                "在左侧画面拖出忽略区域；新区域可在时间轴上设定生效范围。"
            )
        elif mode == "clear_region":
            self._show_status("在左侧画面拖过需要清除的忽略区域。")

    def _handle_canvas_selection(self, region: dict) -> None:
        segment = self._selected_segment()
        if segment is None:
            return

        if self._canvas_mode == "manual":
            box = OverlayBox(
                x=region["x"],
                y=region["y"],
                width=region["width"],
                height=region["height"],
                source_text="",
                fill=self._sample_region_color(region),
                manual_overlay=True,
                start_time=segment.start,
                end_time=segment.end,
                repair_mode=str(self.fill_combo.currentData()),
                removal_mask_mode=(
                    GLYPH_MASK
                    if self.mask_combo.currentData() == CHARACTER_MODE
                    else RECTANGLE_MASK
                ),
                text_processing_mode=str(self.mask_combo.currentData()),
            )
            segment.overlays.append(box)
            segment.exclusions.append({**region, "overlay_id": box.overlay_id})
            self.source_canvas.set_detections(
                self._active_manual_overlays(
                    segment,
                    self.timeline.position,
                )
            )
            self._show_status("已添加手动覆盖区域，将应用于当前分段。")
        elif self._canvas_mode == "exclude":
            self._ensure_exclusion_ids(segment)
            timestamp = min(
                self.duration,
                max(segment.start, self.timeline.position),
            )
            segment.exclusions.append(
                {
                    **region,
                    "exclusion_id": uuid4().hex,
                    "start_time": timestamp,
                    "end_time": timestamp,
                }
            )
            self._refresh_exclusion_timeline()
            self._show_status("已添加忽略区域。")
        elif self._canvas_mode == "clear_region":
            segment.exclusions = self._subtract_exclusion_region(
                segment.exclusions,
                region,
            )
            self._show_status("已清除选中范围内的忽略区域。")

        self._sync_visible_exclusions(self.timeline.position)
        if self._canvas_mode == "manual":
            self._set_canvas_mode("mouse")
            self._show_status("已添加手动覆盖区域，将应用于当前分段。")

    @staticmethod
    def _subtract_exclusion_region(
        exclusions: list[dict],
        region: dict,
    ) -> list[dict]:
        target = QRectF(
            region["x"],
            region["y"],
            region["width"],
            region["height"],
        )
        remaining: list[dict] = []
        for item in exclusions:
            if item.get("overlay_id"):
                remaining.append(item)
                continue
            original = QRectF(
                item["x"],
                item["y"],
                item["width"],
                item["height"],
            )
            overlap = original.intersected(target)
            if overlap.isEmpty():
                remaining.append(item)
                continue
            pieces = (
                QRectF(
                    original.left(),
                    original.top(),
                    original.width(),
                    overlap.top() - original.top(),
                ),
                QRectF(
                    original.left(),
                    overlap.bottom(),
                    original.width(),
                    original.bottom() - overlap.bottom(),
                ),
                QRectF(
                    original.left(),
                    overlap.top(),
                    overlap.left() - original.left(),
                    overlap.height(),
                ),
                QRectF(
                    overlap.right(),
                    overlap.top(),
                    original.right() - overlap.right(),
                    overlap.height(),
                ),
            )
            remaining.extend(
                {
                    **{
                        key: value
                        for key, value in item.items()
                        if key not in {
                            "x",
                            "y",
                            "width",
                            "height",
                            "exclusion_id",
                        }
                    },
                    "x": piece.x(),
                    "y": piece.y(),
                    "width": piece.width(),
                    "height": piece.height(),
                    "exclusion_id": uuid4().hex,
                }
                for piece in pieces
                if piece.width() > 0 and piece.height() > 0
            )
        return remaining

    def _sample_region_color(self, region: dict) -> tuple[int, int, int]:
        frame = self.source_canvas.frame
        if frame.isNull():
            return (0, 0, 0)
        x0 = max(
            0,
            min(frame.width() - 1, round(region["x"] * frame.width())),
        )
        y0 = max(
            0,
            min(frame.height() - 1, round(region["y"] * frame.height())),
        )
        x1 = max(
            x0,
            min(
                frame.width() - 1,
                round((region["x"] + region["width"]) * frame.width()) - 1,
            ),
        )
        y1 = max(
            y0,
            min(
                frame.height() - 1,
                round((region["y"] + region["height"]) * frame.height()) - 1,
            ),
        )
        samples = [
            frame.pixelColor(x, y)
            for x, y in (
                (x0, y0),
                (x1, y0),
                (x0, y1),
                (x1, y1),
            )
        ]
        return tuple(
            sorted(color.getRgb()[channel] for color in samples)[2]
            for channel in range(3)
        )

    def _clear_all_exclusions(self) -> None:
        segment = self._selected_segment()
        if segment:
            segment.exclusions = [
                item
                for item in segment.exclusions
                if item.get("overlay_id")
            ]
            self._selected_exclusion_ids.clear()
            self._refresh_exclusion_timeline()
            self._sync_visible_exclusions(self.timeline.position)
            self._show_status("已清除全部手动忽略区域。")

    def _confirm_remove_manual_overlay(self, box: OverlayBox) -> None:
        segment = self._selected_segment()
        if segment is None or not any(
            item.overlay_id == box.overlay_id and item.manual_overlay
            for item in segment.overlays
        ):
            return
        answer = QMessageBox.question(
            self,
            "删除手动覆盖",
            "确定删除这个手动覆盖区域吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        segment.overlays = [
            item
            for item in segment.overlays
            if item.overlay_id != box.overlay_id
        ]
        segment.exclusions = [
            item
            for item in segment.exclusions
            if item.get("overlay_id") != box.overlay_id
        ]
        self.source_canvas.set_detections(
            self._active_manual_overlays(
                segment,
                self.timeline.position,
            )
        )
        self._sync_visible_exclusions(self.timeline.position)
        self._show_status("已删除手动覆盖区域。")

    def _request_process(self) -> None:
        if self.video_path:
            self.process_requested.emit(
                deepcopy(self.segments),
                self.start_from_beginning_checkbox.isChecked(),
                self.timeline.position,
            )

    def set_preview_result(
        self,
        original: QImage,
        detections: list[OverlayBox],
        repaired: QImage | None,
        timestamp: float,
        ocr_diagnostics: list[dict] | None = None,
        trigger_components=(),
    ) -> None:
        self.source_canvas.set_frame(original)
        self._sync_segment_for_position(timestamp)
        self.source_canvas.set_detections(detections)
        self.source_canvas.set_ocr_diagnostics(ocr_diagnostics)
        self.source_canvas.set_trigger_components(trigger_components)
        if repaired is not None and any(self.preview_options()[:2]):
            self.result_canvas.set_frame(repaired)
            self.result_canvas.set_detections(detections)
            self.result_canvas.set_ocr_diagnostics(ocr_diagnostics)
        self.timeline.set_state(self.duration, timestamp, self.segments)

    def set_processing(
        self,
        running: bool,
        *,
        resumable: bool = False,
        supports_interrupt: bool = True,
    ) -> None:
        self._processing = running
        self._resumable = not running and resumable
        self._supports_interrupt = supports_interrupt
        self._cancel_pending = False
        self._interrupt_pending = False
        self._update_processing_controls()

    def set_cancel_pending(self, pending: bool) -> None:
        self._cancel_pending = pending
        self._update_processing_controls()

    def set_interrupt_pending(self, pending: bool) -> None:
        self._interrupt_pending = pending
        self._update_processing_controls()

    def _update_processing_controls(self) -> None:
        running = self._processing or self._batch_active
        self.timeline.setEnabled(not running)
        self.source_canvas.setEnabled(not running)
        for widget in (
            self.open_video_button,
            self.add_segment_button,
            self.delete_segment_button,
            self.mask_combo,
            self.fill_combo,
            self.ignore_button,
            self.clear_one_button,
            self.clear_all_button,
            self.mouse_mode_button,
        ):
            widget.setEnabled(not running)
        self.open_video_button.setEnabled(not running and not self._batch_active)
        self.add_segment_button.setEnabled(
            not running and bool(self.video_path)
        )
        self.delete_segment_button.setEnabled(
            not running and bool(self.video_path) and len(self.segments) > 1
        )
        idle = not running
        if self._batch_active:
            current = min(
                self._batch_completed_count + 1,
                max(1, self._batch_total_count),
            )
            self.process_button.setText(
                f"批量处理中 {current}/{self._batch_total_count}"
            )
        elif len(self._batch_queue_paths) > 1:
            self.process_button.setText(
                f"处理队列 ({len(self._batch_queue_paths)})"
            )
        else:
            self.process_button.setText("开始处理")
        self.process_button.setEnabled(
            idle
            and not self._resumable
            and bool(self.video_path)
            and not self._batch_active
            and not self._batch_paused
        )
        self.interrupt_resume_button.setText(
            "中断"
            if running
            else "继续处理"
            if self._resumable
            else "中断 / 继续"
        )
        self.interrupt_resume_button.setEnabled(
            not self._cancel_pending
            and not self._interrupt_pending
            and (
                (running and self._supports_interrupt)
                or (idle and self._resumable)
            )
        )
        self.cancel_button.setEnabled(
            not self._cancel_pending
            and (running or self._resumable or self._batch_active)
        )
        if not running:
            self.export_button.setEnabled(
                any(segment.overlays for segment in self.segments)
                and not self._batch_queue_paths
            )
        else:
            self.export_button.setEnabled(False)

    def set_scan_result(self, segments: list[TranslationSegment]) -> None:
        self.segments = segments
        self._refresh_segments()
        self.timeline.set_state(
            self.duration,
            self.timeline.position,
            self.segments,
        )
        count = sum(len(segment.overlays) for segment in self.segments)
        self._show_status(f"识别完成，共整理出 {count} 个文字轨迹。")
        self._update_processing_controls()

    def set_scan_preview(
        self,
        original: QImage,
        detections: list[OverlayBox],
        repaired: QImage | None,
        timestamp: float,
        ocr_diagnostics: list[dict] | None = None,
        trigger_components=(),
    ) -> None:
        self.set_preview_result(
            original,
            detections,
            repaired,
            timestamp,
            ocr_diagnostics,
            trigger_components,
        )

    def export_segments(self) -> list[TranslationSegment]:
        return deepcopy(self.segments)


class SubtitleMergePage(QWidget):
    video_requested = Signal()
    ass_requested = Signal()
    video_imported = Signal(str)
    global_font_changed = Signal(str)
    global_bold_stroke_changed = Signal(float)
    source_audio_mute_changed = Signal(bool)
    seek_requested = Signal(float)
    play_requested = Signal()
    export_requested = Signal(object, str)
    dirty_changed = Signal(bool)
    history_changed = Signal()

    def __init__(
        self,
        parent=None,
        *,
        global_font: str = "",
        global_bold_stroke_px: float = 0.0,
    ) -> None:
        super().__init__(parent)
        self.video_path = ""
        self.ass_path = ""
        self.audio_path = ""
        self.mute_source_audio = False
        self.duration = 0.0
        self.document = SubtitleDocument()
        if global_font:
            self.document.font_name = global_font
        self.document.bold_stroke_px = normalize_global_bold_stroke_px(
            global_bold_stroke_px
        )
        self._global_bold_stroke_preference = (
            self.document.bold_stroke_px
        )
        self._history: list[SubtitleDocument] = []
        self._future: list[SubtitleDocument] = []
        self._theme_color: QColor | None = None
        self._last_state = deepcopy(self.document)
        self._drag_snapshot: SubtitleDocument | None = None
        self._dirty = False
        self._font_filter_ready = False
        self._position = 0.0
        self._selected_manual_overlay_id = ""
        self._selected_manual_overlay_ids: set[str] = set()
        self._manual_repair_signature: tuple = ()
        self.manual_repair_overlays: list[OverlayBox] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 2, 0, 2)
        root.setSpacing(4)
        self.open_video_button = QPushButton("导入视频")
        self.undo_button = QPushButton("撤销")
        self.redo_button = QPushButton("恢复")
        self.undo_button.clicked.connect(self.undo)
        self.redo_button.clicked.connect(self.redo)
        self.open_video_button.clicked.connect(self.video_requested.emit)
        self.manual_overlay_button = QPushButton("手动覆盖")
        self.manual_overlay_button.setCheckable(True)
        self.manual_overlay_button.setToolTip(
            "在左侧原视频拖出字幕区域，再填写内容和起止时间"
        )
        self.manual_overlay_button.toggled.connect(
            self._manual_cue_mode_changed
        )
        self.mute_source_audio_checkbox = QCheckBox("关闭视频原声")
        self.mute_source_audio_checkbox.setObjectName(
            "mergeMuteOriginalAudio"
        )
        self.mute_source_audio_checkbox.setStyleSheet(
            """
            QCheckBox#mergeMuteOriginalAudio {
                color: #ffffff; background: transparent;
            }
            QCheckBox#mergeMuteOriginalAudio::indicator {
                width: 14px; height: 14px;
                border: 1px solid #ffffff; border-radius: 3px;
                background: transparent;
            }
            QCheckBox#mergeMuteOriginalAudio::indicator:checked {
                background: #ffffff; border-color: #ffffff;
            }
            """
        )
        self.mute_source_audio_checkbox.setToolTip(
            "导出时关闭视频自带音轨；已导入音频仍会保留"
        )
        self.mute_source_audio_checkbox.toggled.connect(
            self._source_audio_mute_changed
        )

        self.source_canvas = DetectionCanvas(interactive=True)
        self.source_canvas.single_click_select_overlays = True
        self.canvas = SubtitlePreviewCanvas()
        self.video_row = _dual_panel_row(
            _video_panel("原视频", "原始画面", self.source_canvas),
            _video_panel(
                "字幕预览",
                "点击选择 · 双击编辑 · 拖动移动 · Delete 或右键",
                self.canvas,
            ),
        )
        root.addWidget(self.video_row, 0)

        style = QHBoxLayout()
        self.global_font = QComboBox()
        self.global_font.setMinimumWidth(180)
        self.global_font.setEnabled(False)
        self.global_bold_stroke = QDoubleSpinBox()
        self.global_bold_stroke.setObjectName("mergeGlobalBoldStroke")
        self.global_bold_stroke.setRange(
            0.0,
            MAX_GLOBAL_BOLD_STROKE_PX,
        )
        self.global_bold_stroke.setDecimals(2)
        self.global_bold_stroke.setSingleStep(1.0)
        self.global_bold_stroke.setSuffix(" px")
        self.global_bold_stroke.setFixedWidth(102)
        self.global_bold_stroke.setFixedHeight(30)
        self.global_bold_stroke.setFrame(True)
        self.global_bold_stroke.setButtonSymbols(
            QDoubleSpinBox.ButtonSymbols.UpDownArrows
        )
        self.global_bold_stroke.setEnabled(False)
        bold_palette = self.global_bold_stroke.palette()
        bold_palette.setColor(
            QPalette.ColorRole.Base,
            QColor("#171e29"),
        )
        bold_palette.setColor(
            QPalette.ColorRole.Text,
            QColor("#ffffff"),
        )
        bold_palette.setColor(
            QPalette.ColorRole.Button,
            QColor("#202936"),
        )
        bold_palette.setColor(
            QPalette.ColorRole.ButtonText,
            QColor("#ffffff"),
        )
        bold_palette.setColor(
            QPalette.ColorRole.Window,
            QColor("#171e29"),
        )
        bold_palette.setColor(
            QPalette.ColorRole.WindowText,
            QColor("#ffffff"),
        )
        self.global_bold_stroke.setPalette(bold_palette)
        self.global_bold_stroke.lineEdit().setStyleSheet(
            """
            QLineEdit {
                color: #ffffff; background: transparent;
                border: none; padding: 0 2px;
                selection-background-color: #238f83;
            }
            """
        )
        self.global_bold_stroke.setToolTip(
            "设置字幕额外加粗量；右侧内置箭头每次调整 1 px，也可输入小数"
        )
        self.global_bold_stroke_control = self.global_bold_stroke
        self.global_bold_stroke.setValue(
            self.document.bold_stroke_px
        )
        self.global_bold_stroke.valueChanged.connect(
            self._global_bold_stroke_changed
        )
        self.smaller_font_button = QPushButton("A-")
        self.larger_font_button = QPushButton("A+")
        self.smaller_font_button.setToolTip("所有字幕字号缩小 1 像素")
        self.larger_font_button.setToolTip("所有字幕字号放大 1 像素")
        self.smaller_font_button.clicked.connect(
            lambda: self._adjust_global_size(-1)
        )
        self.larger_font_button.clicked.connect(
            lambda: self._adjust_global_size(1)
        )
        self.global_color_button = QPushButton("全局文字颜色")
        self.global_color_button.setStyleSheet(
            f"color: {self.document.color};"
        )
        self.global_color_button.clicked.connect(self._choose_global_color)
        self.global_font.currentTextChanged.connect(self._global_style_changed)
        self.export_button = QPushButton("导出合成视频")
        self.export_button.clicked.connect(self._request_export)
        style.addWidget(QLabel("全局字体"))
        style.addWidget(self.global_font)
        style.addWidget(QLabel("全局加粗"))
        style.addWidget(self.global_bold_stroke_control)
        style.addWidget(self.smaller_font_button)
        style.addWidget(self.larger_font_button)
        style.addWidget(self.global_color_button)
        style.addStretch(1)
        style.addWidget(self.export_button)

        self.timeline = TimelineWidget()
        playback_layout, playback = _build_playback_row()
        self.play_button = playback["play"]
        self.play_button.clicked.connect(self.play_requested.emit)
        self.speed_combo = playback["speed"]
        self.time_label = playback["time"]
        self.zoom_label = playback["zoom_label"]
        self.zoom_slider = playback["zoom_slider"]
        self.timeline.seek_requested.connect(self.seek_requested.emit)
        self.timeline.seek_finished.connect(self.seek_requested.emit)
        self.timeline.time_ranges_selected.connect(
            self._manual_time_ranges_selected
        )
        self.timeline.time_range_changed.connect(
            self._manual_time_range_changed
        )
        self.zoom_slider.valueChanged.connect(self.timeline.set_zoom)
        self.timeline.zoom_changed.connect(self._sync_zoom_slider)
        root.addLayout(playback_layout)
        root.addWidget(self.timeline)

        toolbar = QHBoxLayout()
        self.audio_status_label = QLabel()
        self.audio_status_label.setStyleSheet("color: #8794a7;")
        self.audio_status_label.hide()
        for widget in (
            self.open_video_button,
            self.manual_overlay_button,
            self.mute_source_audio_checkbox,
            self.undo_button,
            self.redo_button,
        ):
            toolbar.addWidget(widget)
        toolbar.addWidget(self.audio_status_label)
        toolbar.addStretch(1)

        bottom = QWidget()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(6)
        bottom_layout.addLayout(toolbar)
        bottom_layout.addLayout(style)
        bottom.setFixedHeight(BOTTOM_BAR_HEIGHT)
        root.addWidget(bottom)
        root.addStretch(1)

        self.canvas.cue_double_clicked.connect(self._edit_cue)
        self.canvas.cue_selected.connect(self._manual_cue_selected)
        self.canvas.delete_requested.connect(self.delete_selected)
        self.source_canvas.overlay_selected.connect(
            self._manual_overlay_selected
        )
        self.source_canvas.overlay_activated.connect(
            self._manual_overlay_activated
        )
        self.source_canvas.region_added.connect(
            self._manual_cue_region_selected
        )
        self.canvas.cue_move_started.connect(self._begin_drag)
        self.canvas.cue_moved.connect(self._cue_moved)
        self.canvas.cue_move_finished.connect(self._finish_drag)
        self.dirty_changed.emit(False)

    def set_theme_color(self, color: QColor) -> None:
        """设置内容区主题底色，由页面自绘，保证能真正显示出来。"""
        self._theme_color = QColor(color) if color is not None else None
        self.update()

    def paintEvent(self, event) -> None:
        if self._theme_color is not None and self._theme_color.isValid():
            painter = QPainter(self)
            painter.fillRect(self.rect(), self._theme_color)
            painter.end()
        else:
            super().paintEvent(event)

    def set_video(
        self,
        path: str,
        duration: float,
        *,
        notify: bool = True,
    ) -> None:
        self.video_path = path
        self.duration = duration
        self._position = 0.0
        self._selected_manual_overlay_id = ""
        self._selected_manual_overlay_ids.clear()
        self._manual_repair_signature = ()
        self.manual_repair_overlays = []
        self.manual_overlay_button.setChecked(False)
        self.timeline.set_video_path(path)
        blank = QImage()
        self.source_canvas.set_frame(blank)
        self.canvas.set_frame(blank)
        self.source_canvas.set_detections([])
        self.source_canvas.set_selected_overlay_id("")
        self.canvas.set_manual_repair_overlays([])
        self.timeline.set_time_ranges([], ())
        self.timeline.set_state(duration, 0.0, [])
        if notify:
            self.dirty_changed.emit(True)

    def set_imported_audio(self, path: str, *, notify: bool = True) -> None:
        self.audio_path = path
        self.audio_status_label.setText(Path(path).name if path else "")
        self.audio_status_label.setToolTip(path)
        self.audio_status_label.setVisible(bool(path))
        if notify:
            self.dirty_changed.emit(True)

    def _source_audio_mute_changed(self, muted: bool) -> None:
        self.mute_source_audio = muted
        self.source_audio_mute_changed.emit(muted)
        self.dirty_changed.emit(True)

    def draft_state(self) -> dict:
        return {
            "document": self.document.to_dict(),
            "ass_path": self.ass_path,
            "audio_path": self.audio_path,
            "mute_source_audio": self.mute_source_audio,
        }

    def restore_draft_state(self, data: dict | None) -> None:
        self._dirty = False
        data = data if isinstance(data, dict) else {}
        document_data = data.get("document")
        self.document = SubtitleDocument.from_dict(document_data)
        if (
            not isinstance(document_data, dict)
            or not {"bold", "bold_stroke_px"} & document_data.keys()
        ):
            self.document.bold_stroke_px = (
                self._global_bold_stroke_preference
            )
        self.ass_path = str(data.get("ass_path", ""))
        self.set_imported_audio(
            str(data.get("audio_path", "")),
            notify=False,
        )
        self.mute_source_audio = bool(
            data.get("mute_source_audio", False)
        )
        self.mute_source_audio_checkbox.blockSignals(True)
        self.mute_source_audio_checkbox.setChecked(
            self.mute_source_audio
        )
        self.mute_source_audio_checkbox.blockSignals(False)
        self._history.clear()
        self._future.clear()
        self._refresh_canvas()
        self.canvas.set_document(self.document)
        self._sync_style_controls()
        self._set_dirty(False)

    def set_duration(self, duration: float) -> None:
        self.duration = duration
        self.timeline.set_state(
            duration,
            self.timeline.position,
            [],
        )
        self._refresh_manual_overlay_timeline()

    def set_position(self, position: float) -> None:
        self._position = min(self.duration, max(0.0, position))
        self.time_label.setText(
            f"{self._format_time(self._position)} / {self._format_time(self.duration)}"
        )
        self.timeline.set_state(self.duration, self._position, [])
        self.canvas.set_position(self._position)
        self._refresh_manual_overlay_timeline()

    def set_playing(self, playing: bool) -> None:
        self.play_button.setText("⏸ 暂停" if playing else "▶ 播放")

    def set_frame(self, image: QImage, position: float) -> None:
        _sync_new_document_pixel_reference(
            self.document,
            self.ass_path,
            image.width(),
            image.height(),
        )
        self.source_canvas.set_frame(image)
        self.canvas.set_frame(image)
        self._position = min(self.duration, max(0.0, position))
        self.canvas.set_position(self._position)
        self.time_label.setText(
            f"{self._format_time(self._position)} / {self._format_time(self.duration)}"
        )
        self.timeline.set_state(self.duration, self._position, [])
        self._refresh_manual_overlay_canvas()
        self._refresh_manual_overlay_timeline()
        self._refresh_manual_repair_overlays()

    def _sync_zoom_slider(self, value: int) -> None:
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(value)
        self.zoom_slider.blockSignals(False)

    @staticmethod
    def _format_time(seconds: float) -> str:
        total = max(0, int(seconds))
        return f"{total // 60:02}:{total % 60:02}"

    def load_ass(self, path: str) -> None:
        global_font_name = (
            self.global_font.currentText() or self.document.font_name
        )
        self.ass_path = path
        self.document = SubtitleDocument.load(path)
        self.document.set_global_font(global_font_name)
        self.document.bold_stroke_px = (
            self._global_bold_stroke_preference
        )
        self._history.clear()
        self._future.clear()
        self._last_state = deepcopy(self.document)
        self._dirty = False
        self._refresh_canvas()
        self.canvas.set_document(self.document)
        self.global_bold_stroke.blockSignals(True)
        self.global_bold_stroke.setValue(
            self.document.bold_stroke_px
        )
        self.global_bold_stroke.blockSignals(False)
        self.global_color_button.setStyleSheet(
            f"color: {self.document.color};"
        )
        self._set_dirty(False)

    def _refresh_canvas(self) -> None:
        self._last_state = deepcopy(self.document)
        self._update_history_buttons()
        self.canvas.set_document(self.document)
        self._refresh_manual_overlay_canvas()
        self._refresh_manual_overlay_timeline()
        self._refresh_manual_repair_overlays(force=True)

    def _manual_overlay_boxes(self) -> list[OverlayBox]:
        boxes = []
        for cue in self.document.cues:
            if not cue.manual_overlay or cue.source_box is None:
                continue
            x, y, width, height = cue.source_box
            boxes.append(
                OverlayBox(
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    manual_overlay=True,
                    start_time=cue.start,
                    end_time=cue.end,
                    overlay_id=cue.cue_id,
                    source_x=x,
                    source_y=y,
                    source_width=width,
                    source_height=height,
                )
            )
        return boxes

    def _refresh_manual_overlay_canvas(self) -> None:
        boxes = self._manual_overlay_boxes()
        valid_ids = {box.overlay_id for box in boxes}
        self._selected_manual_overlay_ids.intersection_update(valid_ids)
        if self._selected_manual_overlay_id not in valid_ids:
            self._selected_manual_overlay_id = next(
                iter(sorted(self._selected_manual_overlay_ids)),
                "",
            )
        self.source_canvas.set_detections(boxes)
        self.source_canvas.set_selected_overlay_id(
            self._selected_manual_overlay_id
        )

    def _refresh_manual_overlay_timeline(self) -> None:
        ranges = [
            {
                "id": cue.cue_id,
                "start": cue.start,
                "end": cue.end,
            }
            for cue in self.document.cues
            if cue.manual_overlay and cue.source_box is not None
        ]
        available = {item["id"] for item in ranges}
        self._selected_manual_overlay_ids.intersection_update(available)
        if self._selected_manual_overlay_id not in available:
            self._selected_manual_overlay_id = next(
                iter(sorted(self._selected_manual_overlay_ids)),
                "",
            )
        self.timeline.set_time_ranges(
            ranges,
            self._selected_manual_overlay_ids,
        )
        self.source_canvas.set_selected_overlay_id(
            self._selected_manual_overlay_id
        )

    def _manual_overlay_selected(self, box: OverlayBox) -> None:
        self._selected_manual_overlay_id = box.overlay_id
        self._selected_manual_overlay_ids = {box.overlay_id}
        self.canvas.selected_id = box.overlay_id
        self.canvas.update()
        self._refresh_manual_overlay_timeline()

    def _manual_overlay_activated(self, box: OverlayBox) -> None:
        self._manual_overlay_selected(box)
        self._edit_cue(box.overlay_id)

    def _manual_cue_selected(self, cue_id: str) -> None:
        is_manual = any(
            cue.manual_overlay and cue.cue_id == cue_id
            for cue in self.document.cues
        )
        self._selected_manual_overlay_id = cue_id if is_manual else ""
        self._selected_manual_overlay_ids = {cue_id} if is_manual else set()
        self.source_canvas.set_selected_overlay_id(
            self._selected_manual_overlay_id
        )
        self._refresh_manual_overlay_timeline()

    def _manual_time_ranges_selected(self, identifiers) -> None:
        selected = set(identifiers)
        selected.intersection_update(
            cue.cue_id
            for cue in self.document.cues
            if cue.manual_overlay and cue.source_box is not None
        )
        self._selected_manual_overlay_ids = selected
        self._selected_manual_overlay_id = next(
            (
                cue.cue_id
                for cue in self.document.cues
                if cue.manual_overlay and cue.cue_id in selected
            ),
            "",
        )
        self.canvas.selected_id = self._selected_manual_overlay_id
        self.canvas.update()
        self._refresh_manual_overlay_timeline()

    def _manual_time_range_changed(
        self,
        identifiers,
        start: float,
        end: float,
    ) -> None:
        selected = set(identifiers) & self._selected_manual_overlay_ids
        if not selected or self.duration <= 0:
            return
        minimum_span = min(0.01, self.duration)
        start = min(self.duration, max(0.0, start))
        end = min(self.duration, max(start, end))
        if end - start < minimum_span:
            end = min(self.duration, start + minimum_span)
            start = max(0.0, end - minimum_span)
        previous = self._snapshot()
        for cue in self.document.cues:
            if cue.manual_overlay and cue.cue_id in selected:
                cue.start = start
                cue.end = end
        self.document.cues.sort(key=lambda item: (item.start, item.end))
        self._selected_manual_overlay_id = next(
            iter(sorted(selected)),
            "",
        )
        self._record_state(previous)
        self._refresh_canvas()

    def _frame_at_time(self, timestamp: float) -> QImage:
        if (
            not self.source_canvas.frame.isNull()
            and abs(timestamp - self._position) <= 1 / 120
        ):
            return self.source_canvas.frame.copy()
        if not self.video_path:
            return QImage()
        capture = cv2.VideoCapture(self.video_path)
        try:
            capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp) * 1000)
            success, frame = capture.read()
            return _bgr_to_qimage(frame) if success and frame is not None else QImage()
        finally:
            capture.release()

    def _refresh_manual_repair_overlays(
        self,
        *,
        force: bool = False,
    ) -> None:
        cues = [
            cue
            for cue in self.document.cues
            if (
                cue.manual_overlay
                and cue.source_box is not None
                and cue.repair_seed_mask
            )
        ]
        signature = tuple(
            (
                cue.cue_id,
                cue.start,
                cue.end,
                cue.source_box,
                cue.repair_seed_mask,
            )
            for cue in cues
        )
        if not force and signature == self._manual_repair_signature:
            return
        overlays = []
        references_ready = True
        for cue in cues:
            reference = self._frame_at_time(cue.start)
            if reference.isNull():
                references_ready = False
                continue
            rgb = reference.convertToFormat(QImage.Format.Format_RGB888)
            height, width = rgb.height(), rgb.width()
            pixels = np.frombuffer(
                rgb.constBits(),
                dtype=np.uint8,
                count=height * rgb.bytesPerLine(),
            ).reshape((height, rgb.bytesPerLine()))[:, :width * 3].reshape(
                (height, width, 3)
            )
            frame_bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
            overlay = build_manual_repair_overlay(
                frame_bgr,
                cue.cue_id,
                cue.source_box,
                cue.repair_seed_mask,
                cue.start,
                cue.end,
            )
            if overlay is not None:
                overlays.append(overlay)
        self._manual_repair_signature = signature if references_ready else ()
        self.manual_repair_overlays = overlays
        self.canvas.set_manual_repair_overlays(overlays)

    def _snapshot(self) -> SubtitleDocument:
        return deepcopy(self.document)

    def _record_state(self, previous: SubtitleDocument | None = None) -> None:
        state = previous or self._last_state
        self._history.append(deepcopy(state))
        del self._history[:-10]
        self._future.clear()
        self._last_state = deepcopy(self.document)
        self._set_dirty(True)
        self._update_history_buttons()

    def _set_dirty(self, dirty: bool) -> None:
        self._dirty = dirty
        self.dirty_changed.emit(dirty)

    def _update_history_buttons(self) -> None:
        self.undo_button.setEnabled(bool(self._history))
        self.redo_button.setEnabled(bool(self._future))
        self.history_changed.emit()

    def _sync_style_controls(self) -> None:
        self.global_font.blockSignals(True)
        self.global_bold_stroke.blockSignals(True)
        self.global_bold_stroke.setValue(
            self.document.bold_stroke_px
        )
        self.global_bold_stroke.setEnabled(bool(self.global_font.count()))
        self.global_bold_stroke_control.setEnabled(
            bool(self.global_font.count())
        )
        index = self.global_font.findText(self.document.font_name)
        changed = False
        if index >= 0:
            self.global_font.setCurrentIndex(index)
        elif self._font_filter_ready and self.global_font.count():
            self.global_font.setCurrentIndex(0)
            self.document.set_global_font(self.global_font.currentText())
            changed = True
        self.global_font.blockSignals(False)
        self.global_bold_stroke.blockSignals(False)
        if changed:
            self._last_state = deepcopy(self.document)
            self.global_font_changed.emit(self.document.font_name)
            if self._dirty:
                self.dirty_changed.emit(True)
        self.global_color_button.setStyleSheet(
            f"color: {self.document.color};"
        )

    def set_verified_fonts(
        self,
        font_names: list[str],
        preferred_font: str = "",
    ) -> str:
        font_names = load_subtitle_preview_fonts(font_names)
        previous_font = self.document.font_name
        self._font_filter_ready = True
        self.global_font.blockSignals(True)
        self.global_font.clear()
        self.global_font.addItems(font_names)
        for index, font_name in enumerate(font_names):
            display_family, display_weight = subtitle_font_display_spec(
                font_name
            )
            item_font = QFont(display_family)
            item_font.setWeight(QFont.Weight(display_weight))
            self.global_font.setItemData(
                index,
                item_font,
                Qt.ItemDataRole.FontRole,
            )
        selected_font = _preferred_verified_font(
            font_names,
            preferred_font,
            previous_font,
        )
        selected_index = self.global_font.findText(selected_font)
        self.global_font.setCurrentIndex(selected_index)
        self.global_font.setEnabled(bool(font_names))
        self.global_bold_stroke.setEnabled(bool(font_names))
        self.global_bold_stroke_control.setEnabled(bool(font_names))
        self.global_font.blockSignals(False)

        if selected_index >= 0:
            selected_font = self.global_font.currentText()
            if selected_font != previous_font:
                self.document.set_global_font(selected_font)
                self._refresh_canvas()
                self.canvas.set_document(self.document)
                self._set_dirty(self._dirty)
                self.global_font_changed.emit(selected_font)
        return self.global_font.currentText()

    def undo(self) -> None:
        if not self._history:
            return
        self._future.append(self._snapshot())
        del self._future[:-10]
        self.document = self._history.pop()
        self._set_dirty(True)
        self._refresh_canvas()
        self._sync_style_controls()

    def redo(self) -> None:
        if not self._future:
            return
        self._history.append(self._snapshot())
        del self._history[:-10]
        self.document = self._future.pop()
        self._set_dirty(True)
        self._refresh_canvas()
        self._sync_style_controls()

    def _begin_drag(self) -> None:
        self._drag_snapshot = self._snapshot()

    def _cue_moved(self, cue_id: str, x: float, y: float) -> None:
        cue = next(
            (item for item in self.document.cues if item.cue_id == cue_id),
            None,
        )
        if cue is None:
            return
        cue.x = x
        cue.y = y
        self.canvas.update()

    def _finish_drag(self) -> None:
        if self._drag_snapshot is None:
            return
        changed = any(
            old.x != new.x or old.y != new.y
            for old, new in zip(
                self._drag_snapshot.cues,
                self.document.cues,
            )
        )
        if changed:
            self._record_state(self._drag_snapshot)
        self._drag_snapshot = None

    def _manual_cue_mode_changed(self, enabled: bool) -> None:
        if enabled and (
            not self.video_path or self.source_canvas.frame.isNull()
        ):
            self.manual_overlay_button.blockSignals(True)
            self.manual_overlay_button.setChecked(False)
            self.manual_overlay_button.blockSignals(False)
            QMessageBox.information(
                self,
                "手动添加字幕",
                "请先导入视频并等待画面显示。",
            )
            return
        self.source_canvas.selecting_region = enabled
        self.source_canvas.setCursor(
            Qt.CursorShape.CrossCursor
            if enabled
            else Qt.CursorShape.ArrowCursor
        )

    def _manual_cue_region_selected(self, region: dict) -> None:
        self.manual_overlay_button.setChecked(False)
        if not self.duration:
            return

        start = min(
            max(0.0, self.timeline.position),
            max(0.0, self.duration - 0.01),
        )
        end = min(self.duration, start + 2.0)
        if end <= start:
            start = max(0.0, self.duration - 1.0)
            end = self.duration

        cue = SubtitleCue(
            start=start,
            end=end,
            text="",
            x=region["x"] + region["width"] / 2,
            y=region["y"] + region["height"] / 2,
            font_name=self.document.font_name,
            font_size=self.document.font_size,
            color=self.document.color,
            manual_overlay=True,
            source_box=(
                float(region["x"]),
                float(region["y"]),
                float(region["width"]),
                float(region["height"]),
            ),
            uses_global_font_family=True,
            uses_global_font_size=True,
            uses_global_color=True,
        )
        previous = self._snapshot()
        self.document.cues.append(cue)
        self.document.cues.sort(key=lambda item: (item.start, item.end))
        self._selected_manual_overlay_id = cue.cue_id
        self._selected_manual_overlay_ids = {cue.cue_id}
        self.canvas.selected_id = cue.cue_id
        self._refresh_canvas()
        dialog = self._cue_edit_dialog(cue, "手动添加字幕")
        dialog.setWindowTitle("手动添加字幕")
        dialog.exec()
        self.document.cues.sort(key=lambda item: (item.start, item.end))
        self._record_state(previous)
        self._refresh_canvas()

    def _cue_edit_dialog(
        self,
        cue: SubtitleCue,
        title: str = "编辑字幕",
    ):
        from .dialogs import CueEditDialog

        dialog = CueEditDialog(
            cue,
            self,
            global_font_family=self.document.font_name,
            global_font_size=self.document.font_size,
            global_color=self.document.color,
            repair_reference_frame=self._frame_at_time,
        )
        dialog.preview_changed.connect(self.canvas.update)
        dialog.setWindowTitle(title)
        return dialog

    def _edit_cue(self, cue_id: str) -> None:
        cue = next(
            (item for item in self.document.cues if item.cue_id == cue_id),
            None,
        )
        if cue is None:
            return
        self._selected_manual_overlay_id = (
            cue_id if cue.manual_overlay else ""
        )
        self._selected_manual_overlay_ids = (
            {cue_id} if cue.manual_overlay else set()
        )
        previous = self._snapshot()
        dialog = self._cue_edit_dialog(cue)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.document.cues.sort(key=lambda item: (item.start, item.end))
            self._record_state(previous)
            self._refresh_canvas()
        else:
            self.document = previous
            self._refresh_canvas()

    def _global_style_changed(self, *_args) -> None:
        global_font_name = self.global_font.currentText()
        if not global_font_name:
            return
        previous = self._snapshot()
        self.document.set_global_font(global_font_name)
        if previous != self.document:
            self._record_state(previous)
        self.canvas.set_document(self.document)
        self.global_font_changed.emit(self.document.font_name)

    def _global_bold_stroke_changed(self, stroke_px: float) -> None:
        previous = self._snapshot()
        self.document.bold_stroke_px = normalize_global_bold_stroke_px(
            stroke_px
        )
        self._global_bold_stroke_preference = (
            self.document.bold_stroke_px
        )
        if previous != self.document:
            self._record_state(previous)
        self.canvas.set_document(self.document)
        self.global_bold_stroke_changed.emit(
            self.document.bold_stroke_px
        )

    def _adjust_global_size(self, delta: int) -> None:
        previous = self._snapshot()
        self.document.font_size = min(
            256,
            max(1, self.document.font_size + delta),
        )
        for cue in self.document.cues:
            if not cue.manual_overlay or cue.uses_global_font_size:
                cue.font_size = min(256, max(1, cue.font_size + delta))
        if previous != self.document:
            self._record_state(previous)
        self.canvas.set_document(self.document)

    def _choose_global_color(self) -> None:
        color = QColorDialog.getColor(QColor(self.document.color), self)
        if not color.isValid():
            return
        previous = self._snapshot()
        self.document.color = color.name()
        for cue in self.document.cues:
            if not cue.manual_overlay or cue.uses_global_color:
                cue.color = self.document.color
        self.global_color_button.setStyleSheet(f"color: {color.name()};")
        self._record_state(previous)
        self.canvas.set_document(self.document)

    def delete_selected(self) -> None:
        cue = next(
            (item for item in self.document.cues if item.cue_id == self.canvas.selected_id),
            None,
        )
        if cue is None:
            return
        self._record_state()
        self.document.cues.remove(cue)
        self.canvas.selected_id = ""
        self._refresh_canvas()

    def _request_export(self) -> None:
        if not self.video_path or not self.document.cues:
            return
        if not self.global_font.count():
            QMessageBox.information(
                self,
                "无法导出",
                "当前 FFmpeg 没有检测到可用字体，请先检查 FFmpeg 设置。",
            )
            return
        if self.document.font_name != self.global_font.currentText():
            QMessageBox.information(
                self,
                "无法导出",
                "当前字幕字体尚未通过 FFmpeg 匹配检查，请重新选择字体。",
            )
            return
        self._refresh_manual_repair_overlays(force=True)
        self.export_requested.emit(
            deepcopy(self.document),
            "burn",
        )
