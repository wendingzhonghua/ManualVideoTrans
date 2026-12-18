import base64
import keyring
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import (
    QEvent,
    QRectF,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
)
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFontComboBox,
    QGroupBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QKeySequenceEdit,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QScrollArea,
    QStyle,
    QStyleOptionButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .background_repair import (
    DEFAULT_AFTER_REFERENCE_CANDIDATES,
    DEFAULT_BEFORE_REFERENCE_CANDIDATES,
    DEFAULT_REPAIR_EXPANSION_PIXELS,
    MAX_REPAIR_EXPANSION_PIXELS,
    normalize_repair_expansion_pixels,
    normalize_reference_candidate_count,
)
from .image_similarity import (
    load_image_similarity_settings,
)
from .ocr_filters import (
    DEFAULT_OCR_BOX_EXPANSION_PERCENT,
    DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS,
    DEFAULT_OCR_FOREGROUND_DIFFERENCE,
    DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
    DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
    DEFAULT_OCR_MIN_CONTRAST,
    DEFAULT_OCR_MIN_TEXT_HEIGHT_PX,
    load_ocr_min_confidence_percent,
    normalize_ocr_box_expansion_percent,
    normalize_ocr_excluded_strings,
    normalize_ocr_foreground_cluster_radius,
    normalize_ocr_foreground_difference,
    normalize_ocr_mask_growth_difference,
    normalize_ocr_min_contrast,
    normalize_ocr_min_text_height_px,
)
from .storage import AppConfig, LocalStore
from .subtitle import (
    SubtitleCue,
    _ass_time_to_seconds,
    _seconds_to_ass_time,
)
from .tasks import ConnectionTestTask


KEYRING_SERVICE = "ManualVideoTrans"

SETTINGS_QSS = """
QDialog { background: #0d1118; }
QWidget { background: #151b24; color: #e7edf5; font-family: "Microsoft YaHei UI"; }
QLabel { background: transparent; color: #e7edf5; }
QTabWidget::pane { border: none; background: #151b24; border-radius: 8px; }
QTabBar::tab {
    background: #171e29; color: #8794a7;
    padding: 8px 16px; margin-right: 4px;
    border: 1px solid #283240; border-bottom: none;
    border-top-left-radius: 8px; border-top-right-radius: 8px;
}
QTabBar::tab:selected { background: #238f83; color: #ffffff; border-color: #238f83; }
QTabBar::tab:hover:!selected { background: #1d2630; color: #c8d3e0; }
QPushButton {
    background: #202936; color: #e5edf7;
    border: 1px solid #354154; border-radius: 8px; padding: 8px 12px;
}
QPushButton:hover { background: #2a3544; border-color: #59708d; }
QPushButton:disabled { background: #171d26; color: #697486; border-color: #272f3b; }
QComboBox, QLineEdit, QPlainTextEdit, QDoubleSpinBox, QKeySequenceEdit, QFontComboBox {
    background: #171e29; border: 1px solid #354154; border-radius: 6px;
    padding: 7px; color: #e7edf5;
}
QSpinBox {
    background: #171e29; border: 1px solid #354154; border-radius: 6px;
    padding: 7px; color: #e7edf5;
}
QComboBox QAbstractItemView {
    background: #171e29; color: #e7edf5; selection-background-color: #238f83;
}
QCheckBox { color: #e7edf5; }
QCheckBox::indicator {
    width: 16px; height: 16px;
    border: 1px solid #ffffff; border-radius: 3px;
    background: #171e29;
}
QCheckBox::indicator:checked {
    border-color: #ffffff; background: #238f83;
}
"""


class OCRExcludeListDialog(QDialog):
    def __init__(self, values: list[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("排除名单")
        self.resize(420, 360)
        self.setStyleSheet(SETTINGS_QSS)
        layout = QVBoxLayout(self)
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText(
            "每行输入一个要排除的字符串；按回车换行，区分大小写。"
        )
        self.editor.setPlainText("\n".join(values))
        layout.addWidget(self.editor, 1)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def values(self) -> list[str]:
        return normalize_ocr_excluded_strings(self.editor.toPlainText().splitlines())


class RemovalBatchQueueDialog(QDialog):
    removal_requested = Signal(str)

    def __init__(
        self,
        paths: list[str],
        *,
        active_path: str = "",
        paused: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("文本识别去除队列")
        self.resize(620, 440)
        self.setStyleSheet(SETTINGS_QSS)

        layout = QVBoxLayout(self)
        self.summary_label = QLabel()
        layout.addWidget(self.summary_label)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.entries_widget = QWidget()
        self.entries_layout = QVBoxLayout(self.entries_widget)
        self.entries_layout.setContentsMargins(4, 4, 4, 4)
        self.entries_layout.setSpacing(8)
        self.scroll_area.setWidget(self.entries_widget)
        layout.addWidget(self.scroll_area, 1)
        self.set_paths(
            paths,
            active_path=active_path,
            paused=paused,
        )

        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.accept)
        layout.addWidget(close_button)

    def set_paths(
        self,
        paths: list[str],
        *,
        active_path: str = "",
        paused: bool = False,
    ) -> None:
        while self.entries_layout.count():
            item = self.entries_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        self.summary_label.setText(
            f"队列中有 {len(paths)} 个视频。"
            + ("当前处理已中断。" if paused else "")
        )
        if not paths:
            self.entries_layout.addWidget(QLabel("队列为空。"))
        for index, path in enumerate(paths, 1):
            is_active = bool(
                active_path
                and Path(path).resolve() == Path(active_path).resolve()
            )
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(8, 6, 8, 6)
            labels = QVBoxLayout()
            labels.addWidget(QLabel(f"{index}. {Path(path).name}"))
            if is_active:
                status = (
                    "已中断；移除会放弃已保存进度。"
                    if paused
                    else "正在处理，暂不可移除。"
                )
                status_label = QLabel(status)
                status_label.setStyleSheet("color: #e8bb72;")
                labels.addWidget(status_label)
            path_label = QLabel(path)
            path_label.setWordWrap(True)
            path_label.setStyleSheet("color: #9aa8ba;")
            labels.addWidget(path_label)
            row_layout.addLayout(labels, 1)
            remove_button = QPushButton(
                "放弃并移除"
                if is_active and paused
                else "移除"
            )
            remove_button.setEnabled(not is_active or paused)
            remove_button.clicked.connect(
                lambda _checked=False, item_path=path: (
                    self.removal_requested.emit(item_path)
                )
            )
            row_layout.addWidget(remove_button)
            self.entries_layout.addWidget(row)
        self.entries_layout.addStretch(1)


class CheckMarkCheckBox(QCheckBox):
    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self.isChecked():
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        indicator = self.style().subElementRect(
            QStyle.SubElement.SE_CheckBoxIndicator,
            option,
            self,
        )
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(
            QPen(
                Qt.GlobalColor.white,
                2,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawLine(
            indicator.left() + 3,
            indicator.center().y(),
            indicator.left() + 6,
            indicator.bottom() - 3,
        )
        painter.drawLine(
            indicator.left() + 6,
            indicator.bottom() - 3,
            indicator.right() - 3,
            indicator.top() + 3,
        )


class _RepairSelectionCanvas(QWidget):
    def __init__(
        self,
        frame: QImage,
        seed_mask: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.frame = frame.copy()
        self.mask = np.zeros(
            (self.frame.height(), self.frame.width()),
            dtype=np.uint8,
        )
        if seed_mask:
            try:
                payload = base64.b64decode(seed_mask, validate=True)
                decoded = cv2.imdecode(
                    np.frombuffer(payload, dtype=np.uint8),
                    cv2.IMREAD_GRAYSCALE,
                )
                if decoded is not None:
                    self.mask = cv2.resize(
                        decoded,
                        (self.frame.width(), self.frame.height()),
                        interpolation=cv2.INTER_NEAREST,
                    )
            except (ValueError, TypeError):
                pass
        self._button = Qt.MouseButton.NoButton
        self._last_pixel: tuple[int, int] | None = None
        self._erase_origin: tuple[int, int] | None = None
        self._erase_end: tuple[int, int] | None = None
        self.setMinimumSize(360, 220)
        self.setMouseTracking(True)

    def _content_rect(self):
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

    def _pixel_at(self, point) -> tuple[int, int] | None:
        content = self._content_rect()
        if content.isEmpty() or not content.contains(point):
            return None
        x = round((point.x() - content.left()) / content.width() * self.frame.width())
        y = round((point.y() - content.top()) / content.height() * self.frame.height())
        return (
            max(0, min(self.frame.width() - 1, x)),
            max(0, min(self.frame.height() - 1, y)),
        )

    def mousePressEvent(self, event) -> None:
        pixel = self._pixel_at(event.position())
        if pixel is None:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._button = event.button()
            self._last_pixel = pixel
            self._paint_to(pixel)
        elif event.button() == Qt.MouseButton.RightButton:
            self._button = event.button()
            self._erase_origin = pixel
            self._erase_end = pixel
            self.update()

    def mouseMoveEvent(self, event) -> None:
        pixel = self._pixel_at(event.position())
        if pixel is None:
            return
        if self._button == Qt.MouseButton.LeftButton:
            self._paint_to(pixel)
        elif self._button == Qt.MouseButton.RightButton:
            self._erase_end = pixel
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._button == Qt.MouseButton.RightButton:
            pixel = self._pixel_at(event.position())
            if pixel is not None and self._erase_origin is not None:
                x0, x1 = sorted((self._erase_origin[0], pixel[0]))
                y0, y1 = sorted((self._erase_origin[1], pixel[1]))
                self.mask[y0:y1 + 1, x0:x1 + 1] = 0
        self._button = Qt.MouseButton.NoButton
        self._last_pixel = None
        self._erase_origin = None
        self._erase_end = None
        self.update()

    def _paint_to(self, pixel: tuple[int, int]) -> None:
        radius = max(2, round(min(self.frame.width(), self.frame.height()) * 0.035))
        if self._last_pixel is None:
            cv2.circle(self.mask, pixel, radius, 255, cv2.FILLED)
        else:
            cv2.line(self.mask, self._last_pixel, pixel, 255, radius * 2)
        self._last_pixel = pixel
        self.update()

    def encoded_mask(self) -> str:
        success, encoded = cv2.imencode(".png", self.mask)
        return base64.b64encode(encoded.tobytes()).decode("ascii") if success else ""

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#10151d"))
        if self.frame.isNull():
            return
        content = self._content_rect()
        painter.drawImage(content, self.frame)
        rgba = np.zeros(
            (self.mask.shape[0], self.mask.shape[1], 4),
            dtype=np.uint8,
        )
        rgba[:, :, 0] = 74
        rgba[:, :, 1] = 222
        rgba[:, :, 2] = 128
        rgba[:, :, 3] = np.where(self.mask > 0, 120, 0).astype(np.uint8)
        overlay = QImage(
            rgba.data,
            rgba.shape[1],
            rgba.shape[0],
            rgba.strides[0],
            QImage.Format.Format_RGBA8888,
        ).copy()
        painter.drawImage(content, overlay)
        if self._erase_origin is not None and self._erase_end is not None:
            rect = QRectF(
                content.left()
                + min(self._erase_origin[0], self._erase_end[0])
                / self.frame.width()
                * content.width(),
                content.top()
                + min(self._erase_origin[1], self._erase_end[1])
                / self.frame.height()
                * content.height(),
                abs(self._erase_origin[0] - self._erase_end[0])
                / self.frame.width()
                * content.width(),
                abs(self._erase_origin[1] - self._erase_end[1])
                / self.frame.height()
                * content.height(),
            )
            painter.setPen(QPen(QColor("#f87171"), 1, Qt.PenStyle.DashLine))
            painter.drawRect(rect)


class RepairSelectionDialog(QDialog):
    def __init__(
        self,
        frame: QImage,
        seed_mask: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("修复选择")
        self.setMinimumWidth(420)
        self.canvas = _RepairSelectionCanvas(frame, seed_mask, self)
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel("左键画笔指定文字颜色；右键拖框清除笔画。")
        )
        layout.addWidget(self.canvas)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def seed_mask(self) -> str:
        return self.canvas.encoded_mask()


class CueEditDialog(QDialog):
    """双击画面上的字幕后弹出的编辑框。"""

    preview_changed = Signal()

    def __init__(
        self,
        cue: SubtitleCue,
        parent=None,
        *,
        global_font_family: str = "",
        global_font_size: float | None = None,
        global_color: str = "",
        repair_reference_frame: (
            QImage | Callable[[float], QImage] | None
        ) = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("编辑字幕")
        self.setStyleSheet(SETTINGS_QSS)
        self.cue = cue
        self._original_text = cue.text
        self._repair_seed_mask = cue.repair_seed_mask
        global_font_family = global_font_family or cue.font_name
        global_font_size = (
            cue.font_size
            if global_font_size is None
            else global_font_size
        )
        global_color = global_color or cue.color
        self._color = QColor(
            global_color
            if cue.manual_overlay and cue.uses_global_color
            else cue.color
        )

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.text_edit = QPlainTextEdit(cue.plain_text())
        self.text_edit.textChanged.connect(self._preview_text_changed)
        self.start_edit = QLineEdit(_seconds_to_ass_time(cue.start))
        self.end_edit = QLineEdit(_seconds_to_ass_time(cue.end))
        self.size_spin = QSpinBox()
        self.size_spin.setRange(8, 240)
        self.size_spin.setValue(
            round(
                global_font_size
                if cue.manual_overlay and cue.uses_global_font_size
                else cue.font_size
            )
        )
        self.font_combo = QFontComboBox()
        self.font_combo.setCurrentFont(
            QFont(
                global_font_family
                if cue.manual_overlay and cue.uses_global_font_family
                else cue.font_name
            )
        )
        self.color_button = QPushButton("选择颜色")
        self.color_button.setStyleSheet(f"color: {self._color.name()};")
        self.color_button.clicked.connect(self._pick_color)

        form.addRow("字幕文本", self.text_edit)
        form.addRow("开始", self.start_edit)
        form.addRow("结束", self.end_edit)
        if cue.manual_overlay:
            self.global_size_check = QCheckBox("跟随全局字号")
            self.global_size_check.setChecked(cue.uses_global_font_size)
            self.global_family_check = QCheckBox("跟随全局字体")
            self.global_family_check.setChecked(cue.uses_global_font_family)
            self.global_color_check = QCheckBox("跟随全局颜色")
            self.global_color_check.setChecked(cue.uses_global_color)
            self.global_size_check.toggled.connect(
                lambda checked: self.size_spin.setEnabled(not checked)
            )
            self.global_family_check.toggled.connect(
                lambda checked: self.font_combo.setEnabled(not checked)
            )
            self.global_color_check.toggled.connect(
                lambda checked: self.color_button.setEnabled(not checked)
            )
            size_row = QWidget()
            size_layout = QHBoxLayout(size_row)
            size_layout.setContentsMargins(0, 0, 0, 0)
            size_layout.addWidget(self.size_spin)
            size_layout.addWidget(self.global_size_check)
            form.addRow("字号", size_row)
            family_row = QWidget()
            family_layout = QHBoxLayout(family_row)
            family_layout.setContentsMargins(0, 0, 0, 0)
            family_layout.addWidget(self.font_combo)
            family_layout.addWidget(self.global_family_check)
            form.addRow("字体", family_row)
            color_row = QWidget()
            color_layout = QHBoxLayout(color_row)
            color_layout.setContentsMargins(0, 0, 0, 0)
            color_layout.addWidget(self.color_button)
            color_layout.addWidget(self.global_color_check)
            form.addRow("颜色", color_row)
        else:
            form.addRow("字号", self.size_spin)
            form.addRow("字体", self.font_combo)
            form.addRow("颜色", self.color_button)
        layout.addLayout(form)
        self.repair_choice_button = None
        if cue.manual_overlay:
            self.repair_choice_button = QPushButton(
                "修复选择（已设置）"
                if self._repair_seed_mask
                else "修复选择"
            )
            self.repair_choice_button.clicked.connect(
                lambda: self._edit_repair_selection(
                    repair_reference_frame
                )
            )
            layout.addWidget(self.repair_choice_button)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.rejected.connect(self._restore_preview_text)

    def _preview_text_changed(self) -> None:
        self.cue.text = (
            self.text_edit.toPlainText()
            .replace("\r\n", r"\N")
            .replace("\n", r"\N")
        )
        self.preview_changed.emit()

    def _restore_preview_text(self) -> None:
        self.cue.text = self._original_text
        self.preview_changed.emit()

    def _pick_color(self) -> None:
        color = QColorDialog.getColor(self._color, self)
        if color.isValid():
            self._color = color
            self.color_button.setStyleSheet(f"color: {color.name()};")

    def _edit_repair_selection(
        self,
        frame: QImage | Callable[[float], QImage] | None,
    ) -> None:
        if callable(frame):
            try:
                reference_time = _ass_time_to_seconds(
                    self.start_edit.text()
                )
            except (ValueError, TypeError, IndexError):
                reference_time = self.cue.start
            frame = frame(reference_time)
        if frame is None or frame.isNull() or self.cue.source_box is None:
            QMessageBox.information(
                self,
                "修复选择",
                "当前没有可用的视频画面。",
            )
            return
        x, y, width, height = self.cue.source_box
        x0 = max(0, min(frame.width() - 1, round(x * frame.width())))
        y0 = max(0, min(frame.height() - 1, round(y * frame.height())))
        x1 = max(
            x0 + 1,
            min(frame.width(), round((x + width) * frame.width())),
        )
        y1 = max(
            y0 + 1,
            min(frame.height(), round((y + height) * frame.height())),
        )
        crop = frame.copy(x0, y0, x1 - x0, y1 - y0)
        dialog = RepairSelectionDialog(
            crop,
            self._repair_seed_mask,
            self,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._repair_seed_mask = dialog.seed_mask
            self.repair_choice_button.setText(
                "修复选择（已设置）"
                if self._repair_seed_mask
                else "修复选择"
            )

    def accept(self) -> None:
        try:
            start = _ass_time_to_seconds(self.start_edit.text())
            end = _ass_time_to_seconds(self.end_edit.text())
        except (ValueError, TypeError, IndexError):
            QMessageBox.warning(self, "无法保存", "起止时间格式不正确，应为 0:00:00.00。")
            return
        if end <= start:
            QMessageBox.warning(self, "无法保存", "结束时间必须晚于开始时间。")
            return
        cue = self.cue
        cue.text = self.text_edit.toPlainText().replace("\r\n", r"\N").replace("\n", r"\N")
        cue.start = start
        cue.end = end
        cue.font_size = float(self.size_spin.value())
        cue.font_name = self.font_combo.currentFont().family()
        cue.color = self._color.name()
        if cue.manual_overlay:
            cue.uses_global_font_size = self.global_size_check.isChecked()
            cue.uses_global_font_family = (
                self.global_family_check.isChecked()
            )
            cue.uses_global_color = self.global_color_check.isChecked()
            cue.repair_seed_mask = self._repair_seed_mask
        super().accept()


def get_secret(name: str) -> str:
    try:
        return keyring.get_password(KEYRING_SERVICE, name) or ""
    except Exception:
        return ""


def set_secret(name: str, value: str) -> None:
    if value:
        keyring.set_password(KEYRING_SERVICE, name, value)
    else:
        try:
            keyring.delete_password(KEYRING_SERVICE, name)
        except keyring.errors.PasswordDeleteError:
            pass


class SettingsDialog(QDialog):
    def __init__(
        self,
        settings: AppConfig,
        parent=None,
        action_labels: dict[str, str] | None = None,
        default_shortcuts: dict[str, str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self._connection_task: ConnectionTestTask | None = None
        self._color_buttons: dict[str, QPushButton] = {}
        self.setWindowTitle("设置")
        self.resize(680, 820)
        self.setMinimumWidth(560)
        self.setStyleSheet(SETTINGS_QSS)
        layout = QVBoxLayout(self)

        self.tabs = QTabWidget()
        general_page = QWidget()
        general_layout = QVBoxLayout(general_page)
        general_form = QFormLayout()
        manual_page = QWidget()
        manual_layout = QVBoxLayout(manual_page)
        form = QFormLayout()
        removal_page = QWidget()
        removal_layout = QVBoxLayout(removal_page)
        removal_form = QFormLayout()
        text_params_page = QWidget()
        text_params_layout = QVBoxLayout(text_params_page)

        self.provider = QComboBox()
        self.provider.addItem("百度翻译", "baidu")
        self.provider.addItem("阿里云机器翻译", "aliyun")
        self.provider.addItem("手动输入中文", "manual")
        selected = self.settings.value("provider", "baidu")
        self.provider.setCurrentIndex(max(0, self.provider.findData(selected)))

        self.baidu_app_id = QLineEdit(self.settings.value("baidu_app_id", ""))
        self.baidu_secret = QLineEdit(self._load_secret("baidu_secret"))
        self.baidu_secret.setEchoMode(QLineEdit.EchoMode.Password)
        self.aliyun_access_id = QLineEdit(self.settings.value("aliyun_access_key_id", ""))
        self.aliyun_access_secret = QLineEdit(
            self._load_secret("aliyun_access_key_secret")
        )
        self.aliyun_access_secret.setEchoMode(QLineEdit.EchoMode.Password)
        self.ffmpeg_path = QLineEdit(self.settings.value("ffmpeg_path", ""))
        self.ffmpeg_path.setPlaceholderText("留空时使用工程内置 FFmpeg")
        self.auto_save_interval = QSpinBox()
        self.auto_save_interval.setRange(1, 60)
        self.auto_save_interval.setSuffix(" 分钟")
        try:
            auto_save_minutes = int(
                self.settings.value("auto_save_interval_minutes", 1)
            )
        except (TypeError, ValueError):
            auto_save_minutes = 1
        self.auto_save_interval.setValue(max(1, min(60, auto_save_minutes)))
        self.auto_save_interval.setToolTip(
            "仅在草稿有更改且没有后台任务运行时自动保存。"
        )
        self.ocr_min_contrast = QDoubleSpinBox()
        self.ocr_min_contrast.setRange(0.0, 255.0)
        self.ocr_min_contrast.setDecimals(1)
        self.ocr_min_contrast.setSingleStep(1.0)
        self.ocr_min_contrast.setSuffix(" RGB差异值")
        self.ocr_min_contrast.setToolTip(
            "根据文字框内疑似笔画像素与非笔画像素的 RGB 颜色距离估算；"
            "必须严格大于此值，否则跳过。"
        )
        self.ocr_min_contrast.setValue(
            normalize_ocr_min_contrast(
                self.settings.value(
                    "removal_ocr_min_contrast",
                    DEFAULT_OCR_MIN_CONTRAST,
                )
            )
        )
        self.ocr_min_confidence = QDoubleSpinBox()
        self.ocr_min_confidence.setRange(0.0, 100.0)
        self.ocr_min_confidence.setDecimals(1)
        self.ocr_min_confidence.setSingleStep(1.0)
        self.ocr_min_confidence.setSuffix("%")
        self.ocr_min_confidence.setToolTip(
            "OCR 置信度按百分数显示，必须严格大于此值，否则跳过。"
        )
        self.ocr_min_confidence.setValue(
            load_ocr_min_confidence_percent(self.settings)
        )
        self.ocr_min_text_height_px = QSpinBox()
        self.ocr_min_text_height_px.setRange(0, 4096)
        self.ocr_min_text_height_px.setSuffix(" 像素")
        self.ocr_min_text_height_px.setToolTip(
            "OCR 文字框的像素高度必须严格大于此值，否则跳过。"
        )
        self.ocr_min_text_height_px.setValue(
            normalize_ocr_min_text_height_px(
                self.settings.value(
                    "removal_ocr_min_text_height_px",
                    DEFAULT_OCR_MIN_TEXT_HEIGHT_PX,
                )
            )
        )
        self.repair_expansion_pixels = QSpinBox()
        self.repair_expansion_pixels.setRange(
            0,
            MAX_REPAIR_EXPANSION_PIXELS,
        )
        self.repair_expansion_pixels.setSingleStep(1)
        self.repair_expansion_pixels.setSuffix(" 像素/边")
        self.repair_expansion_pixels.setToolTip(
            "修复区域的上、下、左、右各扩展此像素数；"
            "轨迹匹配时，新框须完整落在同一扩展边界内。"
            "字符模式扩的是字形遮罩，不会填满矩形。"
        )
        self.repair_expansion_pixels.setValue(
            normalize_repair_expansion_pixels(
                self.settings.value(
                    "repair_expansion_pixels",
                    DEFAULT_REPAIR_EXPANSION_PIXELS,
                )
            )
        )
        self.ocr_box_expansion_percent = QDoubleSpinBox()
        self.ocr_box_expansion_percent.setRange(0.0, 100.0)
        self.ocr_box_expansion_percent.setDecimals(1)
        self.ocr_box_expansion_percent.setSingleStep(1.0)
        self.ocr_box_expansion_percent.setSuffix("% 框高/边")
        self.ocr_box_expansion_percent.setToolTip(
            "OCR 原始识别框的上、下、左、右各扩展原始框高度的此百分比；"
            "非零时每边至少扩展 1 像素。"
        )
        self.ocr_box_expansion_percent.setValue(
            normalize_ocr_box_expansion_percent(
                self.settings.value(
                    "removal_ocr_box_expansion_percent",
                    DEFAULT_OCR_BOX_EXPANSION_PERCENT,
                )
            )
        )
        self.ocr_foreground_difference = QDoubleSpinBox()
        self.ocr_foreground_difference.setRange(0.0, 255.0)
        self.ocr_foreground_difference.setDecimals(1)
        self.ocr_foreground_difference.setSingleStep(1.0)
        self.ocr_foreground_difference.setSuffix(" RGB 色差")
        self.ocr_foreground_difference.setToolTip(
            "框内像素与周边平均背景色的归一化 RGB 欧氏距离"
            "高于此值时，作为文字前景候选。"
        )
        self.ocr_foreground_difference.setValue(
            normalize_ocr_foreground_difference(
                self.settings.value(
                    "removal_ocr_foreground_difference",
                    DEFAULT_OCR_FOREGROUND_DIFFERENCE,
                )
            )
        )
        self.ocr_foreground_cluster_radius = QDoubleSpinBox()
        self.ocr_foreground_cluster_radius.setRange(0.0, 255.0)
        self.ocr_foreground_cluster_radius.setDecimals(1)
        self.ocr_foreground_cluster_radius.setSingleStep(1.0)
        self.ocr_foreground_cluster_radius.setSuffix(" 归一化 RGB 距离")
        self.ocr_foreground_cluster_radius.setToolTip(
            "前景颜色聚类半径，使用与颜色差异值相同的归一化 RGB 欧氏距离；"
            "内部通过平方值比较。"
        )
        self.ocr_foreground_cluster_radius.setValue(
            normalize_ocr_foreground_cluster_radius(
                self.settings.value(
                    "removal_ocr_foreground_cluster_radius",
                    DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS,
                )
            )
        )
        self.ocr_foreground_controls = QWidget()
        foreground_layout = QHBoxLayout(self.ocr_foreground_controls)
        foreground_layout.setContentsMargins(0, 0, 0, 0)
        foreground_layout.setSpacing(8)
        foreground_label = QLabel("颜色差异值")
        foreground_label.setBuddy(self.ocr_foreground_difference)
        foreground_layout.addWidget(foreground_label)
        foreground_layout.addWidget(self.ocr_foreground_difference)
        cluster_radius_label = QLabel("聚类半径")
        cluster_radius_label.setBuddy(self.ocr_foreground_cluster_radius)
        foreground_layout.addWidget(cluster_radius_label)
        foreground_layout.addWidget(self.ocr_foreground_cluster_radius)
        foreground_layout.addStretch(1)
        self.ocr_mask_growth_adjacent_difference = QDoubleSpinBox()
        self.ocr_mask_growth_adjacent_difference.setRange(0.0, 255.0)
        self.ocr_mask_growth_adjacent_difference.setDecimals(1)
        self.ocr_mask_growth_adjacent_difference.setSingleStep(1.0)
        self.ocr_mask_growth_adjacent_difference.setSuffix(" RGB 色差")
        self.ocr_mask_growth_adjacent_difference.setToolTip(
            "每一圈候选像素与当前 Mask 内一步可达像素的归一化 RGB "
            "欧氏距离；只要有一个相邻像素在此阈值内，就允许扩散。"
        )
        self.ocr_mask_growth_adjacent_difference.setValue(
            normalize_ocr_mask_growth_difference(
                self.settings.value(
                    "removal_ocr_mask_growth_adjacent_difference",
                    DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
                ),
                DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
            )
        )
        self.ocr_mask_growth_text_difference = QDoubleSpinBox()
        self.ocr_mask_growth_text_difference.setRange(0.0, 255.0)
        self.ocr_mask_growth_text_difference.setDecimals(1)
        self.ocr_mask_growth_text_difference.setSingleStep(1.0)
        self.ocr_mask_growth_text_difference.setSuffix(" RGB 色差")
        self.ocr_mask_growth_text_difference.setToolTip(
            "每一圈候选像素与识别文字平均色的最大归一化 RGB 欧氏距离；"
            "超过后停止向该处扩散。"
        )
        self.ocr_mask_growth_text_difference.setValue(
            normalize_ocr_mask_growth_difference(
                self.settings.value(
                    "removal_ocr_mask_growth_text_difference",
                    DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
                ),
                DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
            )
        )
        self.ocr_mask_growth_controls = QWidget()
        mask_growth_layout = QHBoxLayout(self.ocr_mask_growth_controls)
        mask_growth_layout.setContentsMargins(0, 0, 0, 0)
        mask_growth_layout.setSpacing(8)
        adjacent_label = QLabel("相邻色差")
        adjacent_label.setBuddy(self.ocr_mask_growth_adjacent_difference)
        mask_growth_layout.addWidget(adjacent_label)
        mask_growth_layout.addWidget(
            self.ocr_mask_growth_adjacent_difference
        )
        text_color_label = QLabel("与文字色差")
        text_color_label.setBuddy(self.ocr_mask_growth_text_difference)
        mask_growth_layout.addWidget(text_color_label)
        mask_growth_layout.addWidget(self.ocr_mask_growth_text_difference)
        mask_growth_layout.addStretch(1)
        self.repair_expansion_controls = QWidget()
        repair_expansion_layout = QHBoxLayout(
            self.repair_expansion_controls
        )
        repair_expansion_layout.setContentsMargins(0, 0, 0, 0)
        repair_expansion_layout.setSpacing(12)
        for label_text, control in (
            ("修复区域外扩像素", self.repair_expansion_pixels),
            ("原始识别框外扩", self.ocr_box_expansion_percent),
        ):
            label = QLabel(label_text)
            label.setBuddy(control)
            repair_expansion_layout.addWidget(label)
            repair_expansion_layout.addWidget(control, 1)
        self.before_reference_candidates = QSpinBox()
        self.before_reference_candidates.setRange(0, 30)
        self.before_reference_candidates.setSuffix(" 个候选帧")
        self.before_reference_candidates.setToolTip(
            "文字出现前最多检查的候选帧数量；设为 0 可关闭前帧搜索。"
            "程序按由近到远安排取样时间，不会逐帧 OCR。"
        )
        self.before_reference_candidates.setValue(
            normalize_reference_candidate_count(
                self.settings.value(
                    "before_reference_candidates",
                    DEFAULT_BEFORE_REFERENCE_CANDIDATES,
                ),
                DEFAULT_BEFORE_REFERENCE_CANDIDATES,
            )
        )
        self.after_reference_candidates = QSpinBox()
        self.after_reference_candidates.setRange(0, 30)
        self.after_reference_candidates.setSuffix(" 个候选帧")
        self.after_reference_candidates.setToolTip(
            "文字结束后最多检查的候选帧数量；设为 0 可关闭后帧搜索。"
            "仅前帧没有合适候选时才搜索。"
        )
        self.after_reference_candidates.setValue(
            normalize_reference_candidate_count(
                self.settings.value(
                    "after_reference_candidates",
                    DEFAULT_AFTER_REFERENCE_CANDIDATES,
                ),
                DEFAULT_AFTER_REFERENCE_CANDIDATES,
            )
        )
        reference_frame_row = QWidget()
        reference_frame_layout = QHBoxLayout(reference_frame_row)
        reference_frame_layout.setContentsMargins(0, 0, 0, 0)
        reference_frame_layout.addWidget(QLabel("前"))
        reference_frame_layout.addWidget(self.before_reference_candidates)
        reference_frame_layout.addSpacing(12)
        reference_frame_layout.addWidget(QLabel("后"))
        reference_frame_layout.addWidget(self.after_reference_candidates)
        reference_frame_layout.addStretch(1)
        reference_frame_help = QLabel(
            "候选数量决定比较几帧；程序会优先检查近帧，再逐步扩大间隔。"
            "允许设置 0–30 个，默认各 8 个；0 表示不搜索该方向。"
        )
        reference_frame_help.setWordWrap(True)
        similarity_settings = load_image_similarity_settings(self.settings)
        self.image_similarity_color_delta_percent = QDoubleSpinBox()
        self.image_similarity_color_delta_percent.setRange(0.0, 100.0)
        self.image_similarity_color_delta_percent.setDecimals(2)
        self.image_similarity_color_delta_percent.setSingleStep(0.1)
        self.image_similarity_color_delta_percent.setSuffix("%")
        self.image_similarity_color_delta_percent.setToolTip(
            "BGR 任一通道的色差超过该通道满量程的此比例时，"
            "该像素计为差异像素。"
        )
        self.image_similarity_color_delta_percent.setValue(
            similarity_settings.color_delta_percent
        )
        self.image_similarity_noise_component_percent = QDoubleSpinBox()
        self.image_similarity_noise_component_percent.setRange(0.0, 100.0)
        self.image_similarity_noise_component_percent.setDecimals(6)
        self.image_similarity_noise_component_percent.setSingleStep(0.0001)
        self.image_similarity_noise_component_percent.setSuffix("%")
        self.image_similarity_noise_component_percent.setToolTip(
            "连通块面积不超过整幅画面此比例时，按噪点忽略。"
        )
        self.image_similarity_noise_component_percent.setValue(
            similarity_settings.noise_component_frame_percent
        )
        self.image_similarity_max_single_component_percent = QDoubleSpinBox()
        self.image_similarity_max_single_component_percent.setRange(
            0.0,
            100.0,
        )
        self.image_similarity_max_single_component_percent.setDecimals(3)
        self.image_similarity_max_single_component_percent.setSingleStep(0.01)
        self.image_similarity_max_single_component_percent.setSuffix("%")
        self.image_similarity_max_single_component_percent.setToolTip(
            "滤除噪点后，最大单块差异超过有效比较区域的此比例，"
            "就判定图像不一致。"
        )
        self.image_similarity_max_single_component_percent.setValue(
            similarity_settings.max_single_component_percent
        )
        self.image_similarity_max_total_difference_percent = QDoubleSpinBox()
        self.image_similarity_max_total_difference_percent.setRange(
            0.0,
            100.0,
        )
        self.image_similarity_max_total_difference_percent.setDecimals(3)
        self.image_similarity_max_total_difference_percent.setSingleStep(0.01)
        self.image_similarity_max_total_difference_percent.setSuffix("%")
        self.image_similarity_max_total_difference_percent.setToolTip(
            "滤除噪点后，总差异超过有效比较区域的此比例，"
            "就判定图像不一致。"
        )
        self.image_similarity_max_total_difference_percent.setValue(
            similarity_settings.max_total_difference_percent
        )
        self.font_family = QFontComboBox()
        self.font_family.setCurrentFont(
            QFont(self.settings.value("font_family", "Microsoft YaHei UI"))
        )
        self.baidu_interval = QDoubleSpinBox()
        self.baidu_interval.setRange(1.0, 60.0)
        self.baidu_interval.setDecimals(2)
        self.baidu_interval.setSingleStep(0.05)
        self.baidu_interval.setSuffix(" 秒")
        try:
            baidu_interval = float(self.settings.value("baidu_interval", 1.05))
        except (TypeError, ValueError):
            baidu_interval = 1.05
        self.baidu_interval.setValue(max(1.0, min(60.0, baidu_interval)))

        self.removal_sample_interval = QDoubleSpinBox()
        self.removal_sample_interval.setRange(0.0, 60.0)
        self.removal_sample_interval.setDecimals(2)
        self.removal_sample_interval.setSingleStep(0.05)
        self.removal_sample_interval.setSuffix(" 秒")
        self.removal_sample_interval.setToolTip(
            "检查相邻取样画面变化的频率；设为 0 表示逐帧取样。"
        )
        try:
            removal_sample_interval = float(
                self.settings.value("removal_sample_interval", 0.35)
            )
        except (TypeError, ValueError):
            removal_sample_interval = 0.35
        self.removal_sample_interval.setValue(
            max(0.0, min(60.0, removal_sample_interval))
        )

        self.removal_ocr_fallback_interval = QDoubleSpinBox()
        self.removal_ocr_fallback_interval.setRange(0.0, 60.0)
        self.removal_ocr_fallback_interval.setDecimals(2)
        self.removal_ocr_fallback_interval.setSingleStep(0.1)
        self.removal_ocr_fallback_interval.setSuffix(" 秒")
        self.removal_ocr_fallback_interval.setToolTip(
            "即使画面变化检测未触发，也会按此间隔重新运行整帧 OCR；"
            "设为 0 表示每个取样帧都运行 OCR。"
        )
        try:
            removal_ocr_fallback_interval = float(
                self.settings.value("removal_ocr_fallback_interval", 1.4)
            )
        except (TypeError, ValueError):
            removal_ocr_fallback_interval = 1.4
        self.removal_ocr_fallback_interval.setValue(
            max(0.0, min(60.0, removal_ocr_fallback_interval))
        )

        ocr_filter_group = QGroupBox("目标过滤")
        ocr_filter_layout = QVBoxLayout(ocr_filter_group)
        ocr_filter_help = QLabel(
            "都大于预阈值才会处理，文字高度按 OCR 识别框的高度。"
        )
        ocr_filter_help.setWordWrap(True)
        ocr_filter_layout.addWidget(ocr_filter_help)
        ocr_filter_controls = QHBoxLayout()
        for label, control in (
            ("对比度", self.ocr_min_contrast),
            ("置信度", self.ocr_min_confidence),
            ("文字高度", self.ocr_min_text_height_px),
        ):
            field = QWidget()
            field_layout = QFormLayout(field)
            field_layout.setContentsMargins(0, 0, 0, 0)
            field_layout.addRow(label, control)
            ocr_filter_controls.addWidget(field)
        ocr_filter_layout.addLayout(ocr_filter_controls)
        self.ocr_exclude_arabic_digits = CheckMarkCheckBox("阿拉伯数字")
        self.ocr_exclude_arabic_digits.setChecked(
            bool(self.settings.value("removal_ocr_exclude_arabic_digits", True))
        )
        self.ocr_exclude_single_character = CheckMarkCheckBox("单个字符")
        self.ocr_exclude_single_character.setChecked(
            bool(self.settings.value("removal_ocr_exclude_single_character", True))
        )
        self.ocr_exclude_non_lexical = CheckMarkCheckBox("非词汇字符串")
        self.ocr_exclude_non_lexical.setChecked(
            bool(self.settings.value("removal_ocr_exclude_non_lexical", False))
        )
        self.ocr_excluded_strings = normalize_ocr_excluded_strings(
            self.settings.value("removal_ocr_excluded_strings", [])
        )
        self.ocr_exclude_list_button = QPushButton("排除名单")
        self.ocr_exclude_list_button.setToolTip(
            "按完整字符串精确匹配，区分大小写。"
        )
        self.ocr_exclude_list_button.clicked.connect(
            self._edit_ocr_excluded_strings
        )
        ocr_exclude_row = QHBoxLayout()
        ocr_exclude_row.addWidget(QLabel("排除项："))
        ocr_exclude_row.addWidget(self.ocr_exclude_arabic_digits)
        ocr_exclude_row.addWidget(self.ocr_exclude_single_character)
        ocr_exclude_row.addWidget(self.ocr_exclude_non_lexical)
        ocr_exclude_row.addWidget(self.ocr_exclude_list_button)
        ocr_exclude_row.addStretch(1)
        ocr_filter_layout.addLayout(ocr_exclude_row)
        text_params_layout.addWidget(ocr_filter_group)
        image_similarity_group = QGroupBox("图片相同判定")
        image_similarity_layout = QVBoxLayout(image_similarity_group)
        self.image_similarity_fields_container = QWidget()
        self.image_similarity_fields_container.installEventFilter(self)
        self.image_similarity_fields_layout = QGridLayout(
            self.image_similarity_fields_container
        )
        self.image_similarity_fields_layout.setContentsMargins(0, 0, 0, 0)
        self.image_similarity_fields_layout.setHorizontalSpacing(8)
        self.image_similarity_fields_layout.setVerticalSpacing(6)
        self._image_similarity_fields = []
        for label_text, control in (
            ("像素色差阈值", self.image_similarity_color_delta_percent),
            ("单块差异滤除", self.image_similarity_noise_component_percent),
            (
                "单块差异面积上限",
                self.image_similarity_max_single_component_percent,
            ),
            (
                "总差异面积上限",
                self.image_similarity_max_total_difference_percent,
            ),
        ):
            control.setMaximumWidth(132)
            field = QWidget()
            field_layout = QVBoxLayout(field)
            field_layout.setContentsMargins(0, 0, 0, 0)
            field_layout.setSpacing(3)
            label = QLabel(label_text)
            field_layout.addWidget(label)
            field_layout.addWidget(control)
            self._image_similarity_fields.append(field)
        image_similarity_layout.addWidget(
            self.image_similarity_fields_container
        )
        image_similarity_help = QLabel(
            "统一用于 OCR 变化触发和前后帧背景比较。差异像素按 BGR 三通道"
            "最大色差生成连通块；噪点门槛按整幅画面面积计算，单块与总差异"
            "上限按实际有效比较区域计算。"
        )
        image_similarity_help.setWordWrap(True)
        image_similarity_layout.addWidget(image_similarity_help)
        text_params_layout.addWidget(image_similarity_group)
        repair_settings_group = QGroupBox("修复设置")
        self.repair_settings_form = QFormLayout(repair_settings_group)
        self.repair_settings_form.addRow(
            "前景筛选",
            self.ocr_foreground_controls,
        )
        self.repair_settings_form.addRow(
            "Mask 扩散结束条件",
            self.ocr_mask_growth_controls,
        )
        self.repair_settings_form.addRow(self.repair_expansion_controls)
        self.repair_settings_form.addRow(
            "前后候选帧数量",
            reference_frame_row,
        )
        self.repair_settings_form.addRow("", reference_frame_help)
        text_params_layout.addWidget(repair_settings_group)
        text_params_layout.addStretch(1)

        self.baidu_app_label = QLabel("百度 AppID")
        self.baidu_secret_label = QLabel("百度密钥")
        self.aliyun_id_label = QLabel("阿里云 AccessKey ID")
        self.aliyun_secret_label = QLabel("阿里云 AccessKey Secret")
        self.ffmpeg_label = QLabel("FFmpeg 路径（可选）")
        general_form.addRow(self.ffmpeg_label, self.ffmpeg_path)
        general_form.addRow("自动保存间隔", self.auto_save_interval)
        form.addRow("默认翻译服务", self.provider)
        form.addRow(self.baidu_app_label, self.baidu_app_id)
        form.addRow(self.baidu_secret_label, self.baidu_secret)
        form.addRow(self.aliyun_id_label, self.aliyun_access_id)
        form.addRow(self.aliyun_secret_label, self.aliyun_access_secret)
        form.addRow("默认译文字体", self.font_family)
        form.addRow("百度请求最小间隔", self.baidu_interval)
        repair_help = QLabel(
            "修复只作用于导出和处理预览；复杂运动背景可能仍留有修补痕迹。"
        )
        repair_help.setWordWrap(True)
        form.addRow("", repair_help)
        manual_layout.addLayout(form)

        removal_form.addRow("画面取样间隔", self.removal_sample_interval)
        removal_form.addRow(
            "整帧 OCR 兜底间隔",
            self.removal_ocr_fallback_interval,
        )
        removal_help = QLabel(
            "取样间隔为 0 时逐帧取样；兜底间隔为 0 时每个取样帧都运行整帧 OCR。"
            "两项都设为 0 即每帧全量 OCR，会显著增加处理时间。"
        )
        removal_help.setWordWrap(True)
        removal_form.addRow("", removal_help)
        removal_layout.addLayout(removal_form)
        removal_layout.addStretch(1)

        self.action_labels = action_labels or {}
        self.default_shortcuts = default_shortcuts or {}
        self.shortcut_values = {
            action: str(
                self.settings.value(
                    f"shortcuts/{action}",
                    self.default_shortcuts.get(action, ""),
                )
            )
            for action in self.action_labels
        }
        self.shortcut_button = QPushButton("编辑快捷键…")
        self.shortcut_button.clicked.connect(self._edit_shortcuts)
        general_layout.addLayout(general_form)
        general_layout.addWidget(self.shortcut_button)

        color_hint = QLabel("三个功能选项卡各自的选中颜色，点击色块修改。")
        color_hint.setWordWrap(True)
        general_layout.addWidget(color_hint)
        color_form = QFormLayout()
        self.workspace_colors: dict[str, QColor] = {}
        for mode, title, default in (
            ("manual", "手动翻译", "#45c9b6"),
            ("removal", "文本识别去除", "#5b9bd5"),
            ("merge", "字幕视频合并", "#b085f5"),
        ):
            value = str(self.settings.value(f"workspace_colors/{mode}", default))
            color = QColor(value)
            if not color.isValid():
                color = QColor(default)
            self.workspace_colors[mode] = color
            button = QPushButton()
            button.setMinimumWidth(150)
            button.clicked.connect(
                lambda _checked=False, m=mode, b=button: self._pick_workspace_color(m, b)
            )
            self._color_buttons[mode] = button
            self._update_color_button(button, color)
            color_form.addRow(title, button)
        general_layout.addLayout(color_form)

        config_info = QLabel(
            f"配置文件：{self.settings.path}\n"
            "API 密钥保存在本地 JSON 中，并由 Windows DPAPI 加密。"
        )
        config_info.setWordWrap(True)
        general_layout.addWidget(config_info)
        general_layout.addStretch(1)

        self.test_button = QPushButton("测试连接")
        self.test_button.setToolTip(
            "会向所选服务发送短文本“test”进行试译，可能计入服务商用量。"
        )
        self.test_button.clicked.connect(self._test_connection)
        self.test_status = QLabel("")
        test_row = QHBoxLayout()
        test_row.addWidget(self.test_button)
        test_row.addWidget(self.test_status, 1)
        manual_layout.addLayout(test_row)
        manual_layout.addStretch(1)

        self.tabs.addTab(general_page, "通用设置")
        self.tabs.addTab(manual_page, "手动翻译")
        self.tabs.addTab(removal_page, "文本识别与去除")
        self.tabs.addTab(QWidget(), "字幕视频合并")
        self.tabs.addTab(text_params_page, "文字处理参数")
        self.tabs.setCurrentWidget(text_params_page)
        layout.addWidget(self.tabs, 1)
        self._relayout_image_similarity_fields()

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self._save)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.provider.currentIndexChanged.connect(self._update_provider_fields)
        self._update_provider_fields()

    def _relayout_image_similarity_fields(self) -> None:
        if (
            not hasattr(self, "image_similarity_fields_container")
            or not hasattr(self, "_image_similarity_fields")
        ):
            return
        available_width = self.image_similarity_fields_container.width()
        field_widths = []
        for field in self._image_similarity_fields:
            label = field.layout().itemAt(0).widget()
            control = field.layout().itemAt(1).widget()
            field_widths.append(
                max(
                    label.sizeHint().width(),
                    min(control.sizeHint().width(), control.maximumWidth()),
                )
            )
        required_width = sum(field_widths) + (
            self.image_similarity_fields_layout.horizontalSpacing()
            * (len(self._image_similarity_fields) - 1)
        )
        columns = (
            len(self._image_similarity_fields)
            if available_width >= required_width
            else 2
        )
        previous_columns = getattr(self, "_image_similarity_columns", 0)
        if columns == previous_columns:
            return
        self._image_similarity_columns = columns
        for column in range(max(previous_columns, columns)):
            self.image_similarity_fields_layout.setColumnStretch(column, 0)
        while self.image_similarity_fields_layout.count():
            self.image_similarity_fields_layout.takeAt(0)
        for index, field in enumerate(self._image_similarity_fields):
            row, column = divmod(index, columns)
            self.image_similarity_fields_layout.addWidget(field, row, column)
        for column in range(columns):
            self.image_similarity_fields_layout.setColumnStretch(column, 1)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout_image_similarity_fields()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._relayout_image_similarity_fields()

    def eventFilter(self, watched, event) -> bool:
        if (
            watched is self.image_similarity_fields_container
            and event.type() == QEvent.Type.Resize
        ):
            self._relayout_image_similarity_fields()
        return super().eventFilter(watched, event)

    def _load_secret(self, name: str) -> str:
        try:
            return self.settings.secret(name) or get_secret(name)
        except Exception:
            return get_secret(name)

    def _edit_ocr_excluded_strings(self) -> None:
        dialog = OCRExcludeListDialog(self.ocr_excluded_strings, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.ocr_excluded_strings = dialog.values()

    def _credentials(self) -> dict[str, str]:
        return {
            "baidu_app_id": self.baidu_app_id.text().strip(),
            "baidu_secret": self.baidu_secret.text().strip(),
            "aliyun_access_key_id": self.aliyun_access_id.text().strip(),
            "aliyun_access_key_secret": self.aliyun_access_secret.text().strip(),
        }

    def _update_provider_fields(self, *_args) -> None:
        provider = self.provider.currentData()
        baidu_visible = provider == "baidu"
        aliyun_visible = provider == "aliyun"
        for widget in (self.baidu_app_label, self.baidu_app_id,
                       self.baidu_secret_label, self.baidu_secret):
            widget.setVisible(baidu_visible)
        for widget in (self.aliyun_id_label, self.aliyun_access_id,
                       self.aliyun_secret_label, self.aliyun_access_secret):
            widget.setVisible(aliyun_visible)
        self.test_button.setEnabled(provider != "manual")

    def _test_connection(self) -> None:
        provider = str(self.provider.currentData())
        credentials = self._credentials()
        if provider == "baidu" and not all(
            (credentials["baidu_app_id"], credentials["baidu_secret"])
        ):
            QMessageBox.warning(self, "缺少密钥", "请先填写百度 AppID 和百度密钥。")
            return
        if provider == "aliyun" and not all(
            (
                credentials["aliyun_access_key_id"],
                credentials["aliyun_access_key_secret"],
            )
        ):
            QMessageBox.warning(
                self,
                "缺少密钥",
                "请先填写阿里云 AccessKey ID 和 AccessKey Secret。",
            )
            return

        self.test_button.setEnabled(False)
        self.shortcut_button.setEnabled(False)
        self.buttons.setEnabled(False)
        self.test_status.setText("正在测试，请稍候…")
        task = ConnectionTestTask(
            provider,
            credentials,
            self,
            baidu_interval=self.baidu_interval.value(),
        )
        self._connection_task = task
        task.succeeded.connect(self._test_succeeded)
        task.failed.connect(self._test_failed)
        task.finished.connect(self._test_finished)
        task.start()

    def _test_succeeded(self, translated: str) -> None:
        self.test_status.setText(f"连接成功，试译结果：{translated}")
        QMessageBox.information(
            self,
            "连接成功",
            f"密钥和网络正常。\n测试译文：{translated}\n\n"
            "本次试译可能计入服务商用量。",
        )

    def _test_failed(self, message: str) -> None:
        self.test_status.setText("连接失败")
        QMessageBox.warning(
            self,
            "连接失败",
            f"{message}\n\n请检查密钥、服务权限和网络连接。",
        )

    def _test_finished(self) -> None:
        self.test_button.setEnabled(self.provider.currentData() != "manual")
        self.shortcut_button.setEnabled(True)
        self.buttons.setEnabled(True)
        self._connection_task = None

    def _pick_workspace_color(self, mode: str, button: QPushButton) -> None:
        color = QColorDialog.getColor(
            self.workspace_colors[mode],
            self,
            "选择选项卡颜色",
        )
        if color.isValid():
            self.workspace_colors[mode] = color
            self._update_color_button(button, color)

    def _update_color_button(self, button: QPushButton, color: QColor) -> None:
        button.setText(color.name().upper())
        fg = "#0d1118" if color.lightness() > 150 else "#ffffff"
        button.setStyleSheet(
            f"QPushButton {{ background: {color.name()}; color: {fg};"
            " border: 1px solid #354154; border-radius: 6px; padding: 7px 12px; }"
            " QPushButton:hover { border-color: #59708d; }"
        )

    def _edit_shortcuts(self) -> None:
        dialog = ShortcutDialog(
            self.shortcut_values,
            self.action_labels,
            self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        assigned: dict[str, str] = {}
        for action, sequence in values.items():
            if not sequence:
                continue
            if sequence in assigned:
                QMessageBox.warning(
                    self,
                    "快捷键冲突",
                    f"{sequence} 已同时分配给“{self.action_labels[assigned[sequence]]}”"
                    f"和“{self.action_labels[action]}”。",
                )
                return
            assigned[sequence] = action
        self.shortcut_values.update(values)
        self.shortcut_button.setText("编辑快捷键…（已更新）")

    def _save(self) -> None:
        self.settings.setValue("provider", self.provider.currentData())
        self.settings.setValue("baidu_app_id", self.baidu_app_id.text().strip())
        self.settings.setValue("aliyun_access_key_id", self.aliyun_access_id.text().strip())
        self.settings.setValue("ffmpeg_path", self.ffmpeg_path.text().strip())
        self.settings.setValue(
            "auto_save_interval_minutes",
            self.auto_save_interval.value(),
        )
        self.settings.setValue(
            "removal_ocr_min_contrast",
            self.ocr_min_contrast.value(),
        )
        self.settings.setValue(
            "removal_ocr_min_confidence_percent",
            self.ocr_min_confidence.value(),
        )
        self.settings.setValue(
            "removal_ocr_min_text_height_px",
            self.ocr_min_text_height_px.value(),
        )
        self.settings.setValue(
            "removal_ocr_exclude_arabic_digits",
            self.ocr_exclude_arabic_digits.isChecked(),
        )
        self.settings.setValue(
            "removal_ocr_exclude_single_character",
            self.ocr_exclude_single_character.isChecked(),
        )
        self.settings.setValue(
            "removal_ocr_exclude_non_lexical",
            self.ocr_exclude_non_lexical.isChecked(),
        )
        self.settings.setValue(
            "removal_ocr_excluded_strings",
            self.ocr_excluded_strings,
        )
        self.settings.setValue(
            "repair_expansion_pixels",
            self.repair_expansion_pixels.value(),
        )
        self.settings.setValue(
            "removal_ocr_box_expansion_percent",
            self.ocr_box_expansion_percent.value(),
        )
        self.settings.setValue(
            "removal_ocr_foreground_difference",
            self.ocr_foreground_difference.value(),
        )
        self.settings.setValue(
            "removal_ocr_foreground_cluster_radius",
            self.ocr_foreground_cluster_radius.value(),
        )
        self.settings.setValue(
            "removal_ocr_mask_growth_adjacent_difference",
            self.ocr_mask_growth_adjacent_difference.value(),
        )
        self.settings.setValue(
            "removal_ocr_mask_growth_text_difference",
            self.ocr_mask_growth_text_difference.value(),
        )
        self.settings.setValue(
            "before_reference_candidates",
            self.before_reference_candidates.value(),
        )
        self.settings.setValue(
            "after_reference_candidates",
            self.after_reference_candidates.value(),
        )
        self.settings.setValue(
            "image_similarity_color_delta_percent",
            self.image_similarity_color_delta_percent.value(),
        )
        self.settings.setValue(
            "image_similarity_noise_component_frame_percent",
            self.image_similarity_noise_component_percent.value(),
        )
        self.settings.setValue(
            "image_similarity_max_single_component_percent",
            self.image_similarity_max_single_component_percent.value(),
        )
        self.settings.setValue(
            "image_similarity_max_total_difference_percent",
            self.image_similarity_max_total_difference_percent.value(),
        )
        self.settings.setValue(
            "reference_pixel_delta",
            round(
                255
                * self.image_similarity_color_delta_percent.value()
                / 100
            ),
        )
        self.settings.setValue(
            "reference_agreement_percent",
            100.0
            - self.image_similarity_max_total_difference_percent.value(),
        )
        self.settings.setValue(
            "font_family", self.font_family.currentFont().family()
        )
        self.settings.setValue("baidu_interval", self.baidu_interval.value())
        self.settings.setValue(
            "removal_sample_interval",
            self.removal_sample_interval.value(),
        )
        self.settings.setValue(
            "removal_ocr_fallback_interval",
            self.removal_ocr_fallback_interval.value(),
        )
        for action, sequence in self.shortcut_values.items():
            self.settings.setValue(f"shortcuts/{action}", sequence)
        for mode, color in self.workspace_colors.items():
            self.settings.setValue(f"workspace_colors/{mode}", color.name())
        try:
            self.settings.set_secret("baidu_secret", self.baidu_secret.text().strip())
            self.settings.set_secret(
                "aliyun_access_key_secret", self.aliyun_access_secret.text().strip()
            )
            self.settings.sync()
        except Exception as exc:
            QMessageBox.critical(
                self,
                "无法保存密钥",
                f"无法加密并保存密钥：{exc}",
            )
            return
        self.accept()

    def closeEvent(self, event) -> None:
        if self._connection_task is not None and self._connection_task.isRunning():
            QMessageBox.information(
                self, "连接测试中", "请等待连接测试结束后再关闭设置窗口。"
            )
            event.ignore()
            return
        event.accept()


class ShortcutDialog(QDialog):
    def __init__(self, shortcuts: dict[str, str], labels: dict[str, str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("快捷键设置")
        self.setMinimumWidth(460)
        self.edits: dict[str, QKeySequenceEdit] = {}
        layout = QVBoxLayout(self)
        form = QFormLayout()
        for action, title in labels.items():
            edit = QKeySequenceEdit(QKeySequence(shortcuts.get(action, "")))
            self.edits[action] = edit
            form.addRow(title, edit)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> dict[str, str]:
        return {
            action: edit.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
            for action, edit in self.edits.items()
        }


class OverlayDialog(QDialog):
    def __init__(
        self,
        source: str,
        translated: str,
        fill: tuple[int, int, int],
        parent=None,
        font_family: str = "",
        global_font_family: str = "Microsoft YaHei UI",
        allow_delete: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("编辑覆盖框")
        self.setMinimumWidth(380)
        self.fill = QColor(*fill)
        self.deleted = False
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.source = QLineEdit(source)
        self.translated = QLineEdit(translated)
        self.translated.setPlaceholderText("留空可只修复原文区域，不叠加译文")
        self.font_family = QComboBox()
        self.font_family.addItem("跟随全局设置", "")
        self.font_family.addItems(
            QFontDatabase().families()
        )
        for index in range(1, self.font_family.count()):
            self.font_family.setItemData(
                index, self.font_family.itemText(index)
            )
        if font_family and self.font_family.findData(font_family) < 0:
            self.font_family.addItem(font_family, font_family)
        self.font_family.setCurrentIndex(
            max(0, self.font_family.findData(font_family))
        )
        self.font_family.setToolTip(
            f"当前全局字体：{global_font_family}"
        )
        form.addRow("原文", self.source)
        form.addRow("中文译文", self.translated)
        form.addRow("译文字体", self.font_family)
        layout.addLayout(form)
        style_note = QLabel(
            "遮盖区域将自动修复；译文颜色和字号按原文字样估算。"
        )
        style_note.setWordWrap(True)
        layout.addWidget(style_note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        if allow_delete:
            delete_button = buttons.addButton(
                "删除文本框", QDialogButtonBox.ButtonRole.DestructiveRole
            )
            delete_button.clicked.connect(self._delete_overlay)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def selected_font_family(self) -> str:
        return str(self.font_family.currentData() or "")

    def _delete_overlay(self) -> None:
        self.deleted = True
        self.accept()

class GlossaryDialog(QDialog):
    def __init__(self, store: LocalStore, parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet(SETTINGS_QSS)
        self.store = store
        self.setWindowTitle("关键术语表")
        self.resize(760, 520)
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel("每行一条术语，英文原文与固定译文之间用 Tab 分隔，可直接复制粘贴。")
        )
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText("Engine Oil\t机油\nBrake Pad\t刹车片")
        self.editor.setPlainText(
            "\n".join(f"{source}\t{target}" for source, target in self.store.all_terms())
        )
        layout.addWidget(self.editor, 1)

        controls = QHBoxLayout()
        copy_button = QPushButton("复制全部")
        paste_button = QPushButton("粘贴文本")
        copy_button.clicked.connect(
            lambda: QApplication.clipboard().setText(self.editor.toPlainText())
        )
        paste_button.clicked.connect(
            lambda: self.editor.insertPlainText(QApplication.clipboard().text())
        )
        controls.addWidget(copy_button)
        controls.addWidget(paste_button)
        controls.addStretch()
        layout.addLayout(controls)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _save(self) -> None:
        terms = []
        for line_number, line in enumerate(self.editor.toPlainText().splitlines(), 1):
            if not line.strip():
                continue
            if "\t" not in line:
                QMessageBox.warning(
                    self,
                    "术语格式错误",
                    f"第 {line_number} 行没有 Tab 分隔符。",
                )
                return
            source, target = line.split("\t", 1)
            if not source.strip() or not target.strip():
                QMessageBox.warning(
                    self,
                    "术语格式错误",
                    f"第 {line_number} 行的原文或译文为空。",
                )
                return
            terms.append((source, target))
        try:
            self.store.replace_terms(terms)
        except Exception as exc:
            QMessageBox.warning(self, "术语未保存", str(exc))
            return
        self.accept()
