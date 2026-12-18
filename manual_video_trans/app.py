from copy import copy, deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import cv2
from PySide6.QtCore import (
    QPoint,
    QSettings,
    Signal,
    Qt,
    QTimer,
    QUrl,
)
from PySide6.QtGui import QColor, QFontMetrics, QImage, QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .canvas import VideoCanvas
from .background_repair import (
    CHARACTER_MODE,
    DEFAULT_AFTER_REFERENCE_CANDIDATES,
    DEFAULT_BEFORE_REFERENCE_CANDIDATES,
    DEFAULT_REPAIR_EXPANSION_PIXELS,
    LOCAL_REPAIR,
    RECTANGLE_MASK,
    SCENE_FRAME_REPAIR,
    TEXTBOX_FILL,
    WORD_BLOCK_MODE,
    estimate_text_style,
    infer_text_processing_mode,
    normalize_repair_algorithm,
    normalize_repair_expansion_pixels,
    normalize_reference_candidate_count,
    resolve_overlay_repair_options,
    resolve_repair_options,
    select_suitable_reference,
)
from .image_similarity import load_image_similarity_settings
from .dialogs import (
    GlossaryDialog,
    OverlayDialog,
    RemovalBatchQueueDialog,
    SettingsDialog,
    get_secret,
)
from .exporter import ExportTask, find_ffmpeg
from .export_errors import (
    is_output_file_write_blocked,
    output_file_write_blocker,
)
from .export_paths import next_processed_export_path
from .models import OverlayBox, Project, TranslationSegment, WorkspaceDraft
from .ocr_filters import (
    DEFAULT_OCR_BOX_EXPANSION_PERCENT,
    DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS,
    DEFAULT_OCR_FOREGROUND_DIFFERENCE,
    DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
    DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
    DEFAULT_OCR_MIN_CONTRAST,
    DEFAULT_OCR_MIN_TEXT_HEIGHT_PX,
    load_ocr_min_confidence_percent,
    normalize_ocr_excluded_strings,
    normalize_ocr_foreground_cluster_radius,
    normalize_ocr_min_contrast,
    normalize_ocr_foreground_difference,
    normalize_ocr_mask_growth_difference,
    normalize_ocr_min_text_height_px,
)
from .ocr_removal import (
    DEFAULT_REPAIR_PREVIEW_ENABLED,
    DEFAULT_REPAIR_PREVIEW_INTERVAL_SECONDS,
    TextRemovalScanTask,
    _bgr_to_qimage,
    build_removal_ass,
    normalize_repair_preview_enabled,
    normalize_repair_preview_interval_seconds,
)
from .playback_compat import (
    find_ffprobe,
    probe_video_codec,
    probe_video_codec_with_ffmpeg,
    supported_decode_file_formats,
    supported_decode_video_codecs,
    video_format_supported,
)
from .removal_batch import RemovalBatchQueue
from .storage import (
    AppConfig,
    LocalStore,
    app_data_dir,
    load_project,
    save_project,
)
from .tasks import (
    NeighborReferenceTask,
    OCRTranslateTask,
    _qimage_to_bgr,
)
from .timeline import TimelineWidget
from .subtitle import (
    DEFAULT_GLOBAL_BOLD_STROKE_PX,
    SubtitleDocument,
    SubtitleExportTask,
    SubtitleFontDiscoveryTask,
    enumerate_subtitle_font_candidates,
    normalize_global_bold_stroke_px,
)
from .workspaces import (
    BOTTOM_BAR_HEIGHT,
    VideoPanel,
    SubtitleMergePage,
    TextRemovalPage,
    _build_playback_row,
    _dual_panel_row,
    _video_panel,
)
from .workspace_frames import route_frame_to_workspace


EXPORT_FORMAT_FILTERS = {
    "MP4 视频 (*.mp4)": ".mp4",
    "Matroska 视频 (*.mkv)": ".mkv",
    "QuickTime 视频 (*.mov)": ".mov",
}

@dataclass
class _ProjectHistorySnapshot:
    project: Project
    active_index: int | None


@dataclass
class _OverlayMoveHistorySnapshot:
    overlay_id: str
    before_position: tuple[float, float]
    after_position: tuple[float, float]


_HistoryEntry = _ProjectHistorySnapshot | _OverlayMoveHistorySnapshot


def _normalize_export_path(path: str, selected_filter: str) -> tuple[str, str]:
    extension = EXPORT_FORMAT_FILTERS.get(selected_filter, ".mp4")
    output = Path(path)
    if output.suffix.lower() != extension:
        output = output.with_suffix(extension)
    return str(output), extension


def _confirm_export_overwrite(parent, paths: list[str | Path]) -> bool:
    existing = [Path(path) for path in paths if Path(path).exists()]
    if not existing:
        return True
    names = "\n".join(f"  - {path}" for path in existing)
    answer = QMessageBox.question(
        parent,
        "确认替换文件",
        f"以下文件已存在，是否替换？\n\n{names}",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes


class _MainWindowUiLoader(QUiLoader):
    def createWidget(self, class_name, parent=None, name=""):
        if class_name == "VideoCanvas":
            widget = VideoCanvas(interactive=True, parent=parent)
            widget.setObjectName(name)
            return widget
        if class_name == "TimelineWidget":
            widget = TimelineWidget(parent=parent)
            widget.setObjectName(name)
            return widget
        return super().createWidget(class_name, parent, name)


class _WorkspaceTabButton(QPushButton):
    """工作区标签按钮，选中指示条独立绘制以保持直角端点。"""

    _INDICATOR_WIDTH = 6
    _CORNER_RADIUS = 10

    def __init__(self, text: str, parent=None) -> None:
        super().__init__(text, parent)
        self._indicator = QWidget(self)
        self._indicator.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )
        self._indicator.setStyleSheet(
            "background: #3dffb0; border: none; border-radius: 0px;"
        )
        self._indicator.hide()

    def set_indicator_visible(self, visible: bool) -> None:
        self._indicator.setVisible(visible)
        if visible:
            self._indicator.raise_()

    def resizeEvent(self, event) -> None:
        self._indicator.setGeometry(
            0,
            self._CORNER_RADIUS,
            self._INDICATOR_WIDTH,
            max(0, self.height() - 2 * self._CORNER_RADIUS),
        )
        super().resizeEvent(event)


class _WorkspaceNavigation(QWidget):
    """竖向工作区按钮与页面堆栈，选中背景直接接到页面边缘。"""

    currentChanged = Signal(int)
    _BASE_COLOR = "#0d1118"

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._buttons: list[QPushButton] = []
        self._tints: dict[int, QColor] = {}

        font = self.font()
        font.setPointSize(max(9, font.pointSize() + 2))
        metrics = QFontMetrics(font)

        self._button_panel = QWidget(self)
        self._button_panel.setFixedWidth(metrics.horizontalAdvance("国") + 24)
        self._button_panel.setStyleSheet(
            f"background-color: {self._BASE_COLOR};"
        )
        self._button_layout = QVBoxLayout(self._button_panel)
        self._button_layout.setContentsMargins(0, 0, 0, 0)
        self._button_layout.setSpacing(10)
        self._button_layout.addStretch(1)

        self._page_stack = QStackedWidget(self)
        self._page_stack.setFrameShape(QFrame.Shape.NoFrame)
        self._page_stack.setLineWidth(0)
        self._page_stack.setContentsMargins(0, 0, 0, 0)
        self._page_stack.setStyleSheet(
            "QStackedWidget { border: none; background: transparent; }"
        )
        self._page_stack.currentChanged.connect(self.currentChanged.emit)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._button_panel)
        layout.addWidget(self._page_stack, 1)

        self._font = font
        self._metrics = metrics

    def addTab(self, page: QWidget, label: str) -> int:
        index = self._page_stack.addWidget(page)
        button = _WorkspaceTabButton(
            "\n".join(label), self._button_panel
        )
        button.setObjectName("workspaceNavigationButton")
        button.setFont(self._font)
        button.setCheckable(True)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        button.setFixedHeight(
            len(label) * self._metrics.lineSpacing() + 22
        )
        button.clicked.connect(
            lambda checked=False, tab_index=index: self.setCurrentIndex(
                tab_index
            )
        )
        self._buttons.append(button)
        self._button_layout.insertWidget(index, button)
        self._refresh_button_styles()
        if index == 0:
            self.setCurrentIndex(0)
        return index

    def currentIndex(self) -> int:
        return self._page_stack.currentIndex()

    def set_navigation_enabled(self, enabled: bool) -> None:
        for button in self._buttons:
            button.setEnabled(enabled)

    def setCurrentIndex(self, index: int) -> None:
        if not 0 <= index < len(self._buttons):
            return
        self._page_stack.setCurrentIndex(index)
        for button_index, button in enumerate(self._buttons):
            button.setChecked(button_index == index)
        self._refresh_button_styles()

    def set_workspace_tints(self, tints: dict[int, QColor]) -> None:
        self._tints = dict(tints)
        self._refresh_button_styles()

    def workspace_tint(self, index: int) -> QColor | None:
        return self._tints.get(index)

    def set_current_tint(self, tint: QColor) -> None:
        if tint.isValid():
            self._page_stack.setStyleSheet(
                "QStackedWidget { border: none; "
                f"background: {tint.name()}; }}"
            )

    def _refresh_button_styles(self) -> None:
        selected_index = self.currentIndex()
        for index, button in enumerate(self._buttons):
            selected = index == selected_index
            button.set_indicator_visible(selected)
            if selected:
                tint = self._tints.get(index, QColor(self._BASE_COLOR))
                button.setStyleSheet(
                    "QPushButton {"
                    f"color: #ffffff; background: {tint.name()};"
                    "border: none;"
                    "border-top-left-radius: 10px;"
                    "border-top-right-radius: 0px;"
                    "border-bottom-left-radius: 10px;"
                    "border-bottom-right-radius: 0px;"
                    "padding: 6px 0 6px 6px; margin: 0;"
                    "}"
                )
            else:
                button.setStyleSheet(
                    "QPushButton { color: #c2cdda; background: #222c3a;"
                    "border: 1px solid #3a4759;"
                    "border-top-left-radius: 10px;"
                    "border-top-right-radius: 0px;"
                    "border-bottom-left-radius: 10px;"
                    "border-bottom-right-radius: 0px;"
                    "padding: 6px 0 6px 6px; margin: 0; }"
                    "QPushButton:hover { background: #2a3544; }"
                )


class MainWindow(QMainWindow):
    ACTION_LABELS = {
        "start_translation": "开始翻译",
        "end_translation": "结束翻译",
        "end_and_start": "结束并开始",
        "manual_overlay": "手动覆盖",
        "exclude_region": "忽略区域选择",
        "clear_region": "清除忽略选择",
        "clear_all": "清除全部忽略",
        "mouse_mode": "鼠标",
        "export": "导出",
        "undo": "撤销",
        "redo": "恢复",
    }
    DEFAULT_SHORTCUTS = {
        "start_translation": "F5",
        "end_translation": "F6",
        "end_and_start": "F7",
        "manual_overlay": "F8",
        "exclude_region": "F9",
        "clear_region": "Shift+F9",
        "clear_all": "Ctrl+Shift+X",
        "mouse_mode": "Escape",
        "export": "Ctrl+E",
        "undo": "Ctrl+Z",
        "redo": "Ctrl+Y",
    }

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Video Trans 视频翻译工作台")
        self.resize(1440, 920)
        self.setMinimumSize(1040, 700)
        legacy_settings = QSettings("ManualVideoTrans", "ManualVideoTrans")
        self.settings = AppConfig()
        if not self.settings.path.is_file():
            for key in (
                "provider",
                "baidu_app_id",
                "aliyun_access_key_id",
                "ffmpeg_path",
                "export_format",
            ):
                value = legacy_settings.value(key, None)
                if value is not None:
                    self.settings.setValue(key, value)
            for action in self.ACTION_LABELS:
                value = legacy_settings.value(f"shortcuts/{action}", None)
                if value is not None:
                    self.settings.setValue(f"shortcuts/{action}", value)
            for secret_name in ("baidu_secret", "aliyun_access_key_secret"):
                old_secret = get_secret(secret_name)
                if old_secret:
                    try:
                        self.settings.set_secret(secret_name, old_secret)
                    except Exception:
                        pass
            self.settings.sync()
        self.store = LocalStore()
        self.project = Project()
        self.project_file = ""
        self._project_dirty = False
        self._saved_project_fingerprint = self._project_fingerprint(self.project)
        self.active_segment: TranslationSegment | None = None
        self._undo_history: list[_HistoryEntry] = []
        self._redo_history: list[_HistoryEntry] = []
        self._pending_overlay_move: _OverlayMoveHistorySnapshot | None = None
        self.duration_seconds = 0.0
        self.video_width = 1920
        self.video_height = 1080
        self.current_image = None
        self._repair_reference_cache: dict[tuple, list] = {}
        self._completed_neighbor_reference_searches: set[tuple] = set()
        self._overlay_preview_frames: dict[str, QImage] = {}
        self._neighbor_reference_requests: dict[tuple, tuple] = {}
        self._pending_neighbor_reference_keys: set[tuple] = set()
        self._active_neighbor_reference_task: NeighborReferenceTask | None = None
        self._awaiting_initial_frame = False
        self._shortcuts: list[QShortcut] = []
        self._tasks: list[object] = []
        self._workspace_video_paths: dict[str, str] = {}
        self._active_video_path = ""
        self.current_workspace = "manual"
        self._active_removal_scan: TextRemovalScanTask | None = None
        self._active_subtitle_export: SubtitleExportTask | None = None
        self._active_removal_export: ExportTask | None = None
        self._active_removal_checkpoint: Path | None = None
        self._discard_removal_checkpoint_after_scan = False
        self._removal_interrupt_pending = False
        self._removal_scan_result_ready = False
        self._pending_removal_auto_export: tuple[
            str,
            list[TranslationSegment],
        ] | None = None
        self._active_removal_export_paths: tuple[Path, Path] | None = None
        self._discard_removal_export_after_task = False
        self._active_removal_export_automatic = False
        self._removal_reference_cache: dict[str, list] = {}
        self._removal_batch = RemovalBatchQueue()
        self._removal_batch_start_request: tuple[str, float] | None = None
        self._removal_batch_pause_requested = False
        self._removal_batch_current_error = ""
        self._removal_batch_current_outcome = ""
        self._start_after_translation_task = False
        self._queued_translation_start_scheduled = False
        self._translation_busy = False
        self._ocr_task_pending_result = False
        self._ocr_result_processing = False
        self._queued_seek_ms: int | None = None
        self._seek_timer = QTimer(self)
        self._seek_timer.setSingleShot(True)
        self._seek_timer.setInterval(30)
        self._seek_timer.timeout.connect(self._apply_pending_seek)
        self._merge_font_discovery_task: SubtitleFontDiscoveryTask | None = None
        self._merge_font_discovery_generation = 0

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(0.8)
        self.player.setAudioOutput(self.audio_output)
        self.merge_audio_player = QMediaPlayer(self)
        self.merge_audio_output = QAudioOutput(self)
        self.merge_audio_output.setVolume(0.5)
        self.merge_audio_player.setAudioOutput(self.merge_audio_output)
        self._merge_preview_audio_path = ""
        self._merge_audio_sync_timer = QTimer(self)
        self._merge_audio_sync_timer.setInterval(1000)
        self._merge_audio_sync_timer.timeout.connect(
            lambda: self._sync_merge_audio_preview(self.player.position())
        )
        self._merge_audio_sync_timer.start()
        self.video_sink = QVideoSink(self)
        self.player.setVideoSink(self.video_sink)
        self.player.positionChanged.connect(self._position_changed)
        self.player.durationChanged.connect(self._duration_changed)
        self.player.playbackStateChanged.connect(self._playback_state_changed)
        self.player.errorOccurred.connect(self._player_error)
        self.video_sink.videoFrameChanged.connect(self._frame_changed)

        self._build_ui()
        self.manual_video_row.close_requested.connect(
            lambda: self._close_workspace_video("manual")
        )
        self.removal_page.video_row.close_requested.connect(
            lambda: self._close_workspace_video("removal")
        )
        self.subtitle_page.video_row.close_requested.connect(
            lambda: self._close_workspace_video("merge")
        )
        self.subtitle_page.global_font_changed.connect(
            self._save_merge_global_font
        )
        self.subtitle_page.global_bold_stroke_changed.connect(
            self._save_merge_global_bold_stroke
        )
        self._start_merge_font_discovery()
        self.subtitle_page.dirty_changed.connect(
            self._merge_workspace_dirty_changed
        )
        self.subtitle_page.source_audio_mute_changed.connect(
            self._merge_source_audio_mute_changed
        )
        self.removal_page.video_requested.connect(
            lambda: self._open_workspace_video("removal")
        )
        self.removal_page.batch_queue_requested.connect(
            self._show_removal_batch_queue
        )
        self.removal_page.seek_requested.connect(self._seek_seconds)
        self.removal_page.play_requested.connect(self.toggle_play)
        self.removal_page.preview_options_changed.connect(
            self._preview_options_changed
        )
        self.removal_page.scan_display_options_changed.connect(
            self._scan_display_options_changed
        )
        self.removal_page.process_requested.connect(
            self._start_removal_processing
        )
        self.removal_page.processing_options_changed.connect(
            self._removal_processing_options_changed
        )
        self.removal_page.start_from_beginning_checkbox.toggled.connect(
            lambda checked: self.settings.setValue(
                "removal_start_from_beginning",
                checked,
            )
        )
        self.removal_page.interrupt_resume_requested.connect(
            self._interrupt_or_resume_removal_scan
        )
        self.removal_page.cancel_requested.connect(
            self._cancel_removal_operation
        )
        self.removal_page.export_requested.connect(
            self._export_removal_results
        )
        self.removal_page.status_changed.connect(
            self.statusBar().showMessage
        )
        self.subtitle_page.video_requested.connect(
            lambda: self._open_workspace_video("merge")
        )
        self.subtitle_page.ass_requested.connect(self._open_ass_file)
        self.subtitle_page.video_imported.connect(
            lambda path: self._set_workspace_video("merge", path)
        )
        self.subtitle_page.seek_requested.connect(self._seek_seconds)
        self.subtitle_page.play_requested.connect(self.toggle_play)
        self.subtitle_page.export_requested.connect(
            self._export_merged_video
        )
        self.removal_page.mode_changed.connect(self._removal_mode_changed)
        self._draft_autosave_timer = QTimer(self)
        self._draft_autosave_timer.setInterval(
            self._auto_save_interval_ms()
        )
        self._draft_autosave_timer.timeout.connect(self._auto_save_draft)
        self._draft_autosave_timer.start()
        self.source_canvas.box_created.connect(self._box_created)
        self.source_canvas.exclusions_changed.connect(self._exclusions_updated)
        self.preview_canvas.overlay_activated.connect(self._edit_overlay)
        self.preview_canvas.repair_status.connect(
            self.statusBar().showMessage
        )
        self.preview_canvas.overlay_move_started.connect(
            self._overlay_move_started
        )
        self.preview_canvas.overlay_move_finished.connect(
            self._overlay_move_finished
        )
        self._install_shortcuts()
        self._apply_style()
        self._refresh_views()
        self._update_translation_controls()

    def _build_ui(self) -> None:
        ui_path = Path(__file__).with_name("ui") / "main_window.ui"
        loader = _MainWindowUiLoader(self)
        loader.registerCustomWidget(VideoCanvas)
        loader.registerCustomWidget(TimelineWidget)
        form = loader.load(str(ui_path), self)
        if form is None:
            raise RuntimeError(
                f"无法加载 Qt Designer 界面：{ui_path}\n{loader.errorString()}"
            )
        self.setWindowTitle(form.windowTitle())
        self.resize(form.size())
        status_bar = form.findChild(QStatusBar, "statusbar")
        if status_bar is None:
            raise RuntimeError("Qt Designer 界面缺少状态栏。")
        status_bar.setParent(None)
        central_widget = form.takeCentralWidget()
        if central_widget is None:
            raise RuntimeError("Qt Designer 界面缺少中央区域。")
        old_form = self.takeCentralWidget()
        if old_form is not None:
            old_form.setParent(None)
            self._designer_form = old_form
        self.setCentralWidget(central_widget)
        root_layout = self.centralWidget().layout()
        if root_layout is not None:
            root_layout.setSpacing(4)
            root_layout.setStretch(2, 5)
            root_layout.setStretch(4, 1)
            progress_status_layout = root_layout.itemAt(1).layout()
            progress_status_layout.setStretch(0, 1)
            progress_status_layout.setStretch(1, 1)
        self.setStatusBar(status_bar)
        status_bar.hide()

        def require_widget(widget_type, name: str):
            widget = self.findChild(widget_type, name)
            if widget is None:
                raise RuntimeError(
                    f"Qt Designer 界面缺少控件 {name!r}，"
                    "请保留应用依赖的 objectName。"
                )
            return widget

        self.header_buttons = []
        for name, slot in (
            ("openVideoButton", self._open_current_workspace_video),
            ("openProjectButton", self.open_draft),
            ("saveProjectButton", self.save_draft),
            ("glossaryButton", self.open_glossary),
            ("settingsButton", self.open_settings),
        ):
            button = require_widget(QPushButton, name)
            button.clicked.connect(slot)
            self.header_buttons.append(button)

        self.source_canvas = require_widget(VideoCanvas, "sourceCanvas")
        self.preview_canvas = require_widget(VideoCanvas, "previewCanvas")
        self.source_canvas.interactive = True
        self.preview_canvas.interactive = True
        self.video_splitter = require_widget(QSplitter, "videoSplitter")
        self.video_splitter.setSizes([688, 687])
        self.video_splitter.setStretchFactor(0, 1)
        self.video_splitter.setStretchFactor(1, 1)
        self._wrap_manual_panels()
        for name in (
            "sourcePanelTitle",
            "sourcePanelHint",
            "previewPanelTitle",
            "previewPanelHint",
        ):
            label = self.findChild(QLabel, name)
            if label is None:
                continue
            label.setSizePolicy(
                QSizePolicy.Policy.Maximum,
                QSizePolicy.Policy.Fixed,
            )

        self.play_button = require_widget(QPushButton, "playButton")
        self.play_button.clicked.connect(self.toggle_play)
        self.speed_combo = require_widget(QComboBox, "speedCombo")
        self.speed_combo.currentIndexChanged.connect(
            lambda index: self.player.setPlaybackRate(
                float(self.speed_combo.itemText(index).replace("×", "").strip())
            )
        )
        self.player.setPlaybackRate(
            float(
                self.speed_combo.currentText().replace("×", "").strip()
            )
        )
        self.time_label = require_widget(QLabel, "timeLabel")
        zoom_label = self.findChild(QLabel, "zoomLabel")
        for widget in (self.play_button, self.speed_combo, self.time_label):
            widget.setFixedHeight(32)
        if zoom_label is not None:
            zoom_label.setFixedHeight(32)
        self.zoom_slider = require_widget(QSlider, "zoomSlider")
        self.zoom_slider.setFixedHeight(32)
        self.timeline = require_widget(TimelineWidget, "timelineWidget")
        self.timeline.seek_requested.connect(self._queue_seek_seconds)
        self.timeline.seek_finished.connect(self._finish_seek_seconds)
        self.timeline.zoom_changed.connect(self._sync_zoom_slider)
        self.zoom_slider.valueChanged.connect(self.timeline.set_zoom)
        self.removal_mask_combo = require_widget(QComboBox, "removalMaskCombo")
        self.removal_mask_combo.clear()
        self.removal_mask_combo.addItem("按字块填充", WORD_BLOCK_MODE)
        self.removal_mask_combo.addItem("按字符填充", CHARACTER_MODE)
        legacy_mask = str(self.settings.value("removal_mask_mode", RECTANGLE_MASK))
        legacy_repair = str(
            self.settings.value("background_repair_mode", SCENE_FRAME_REPAIR)
        )
        processing_mode = infer_text_processing_mode(
            str(self.settings.value("text_processing_mode", "")),
            legacy_repair,
            legacy_mask,
        )
        self.removal_mask_combo.setCurrentIndex(
            max(0, self.removal_mask_combo.findData(processing_mode))
        )
        self.settings.setValue("text_processing_mode", processing_mode)
        self.removal_mask_combo.currentIndexChanged.connect(
            self._text_processing_mode_changed
        )
        self.removal_mask_label = require_widget(QLabel, "removalMaskLabel")
        self.fill_algorithm_combo = require_widget(
            QComboBox,
            "fillAlgorithmCombo",
        )
        self.fill_algorithm_combo.clear()
        self.fill_algorithm_combo.addItem("仅单帧邻近修复", LOCAL_REPAIR)
        self.fill_algorithm_combo.addItem(
            "优先前后干净帧",
            SCENE_FRAME_REPAIR,
        )
        self.fill_algorithm_combo.addItem("纯色填充", TEXTBOX_FILL)
        self.fill_algorithm_label = require_widget(QLabel, "fillAlgorithmLabel")
        fill_algorithm = normalize_repair_algorithm(
            legacy_repair,
            SCENE_FRAME_REPAIR,
        )
        self.fill_algorithm_combo.setCurrentIndex(
            max(0, self.fill_algorithm_combo.findData(fill_algorithm))
        )
        self.settings.setValue("background_repair_mode", fill_algorithm)
        _, selected_mask_mode = resolve_repair_options(
            processing_mode,
            fill_algorithm,
            legacy_mask,
        )
        self.settings.setValue("removal_mask_mode", selected_mask_mode)
        self.fill_algorithm_combo.currentIndexChanged.connect(
            self._fill_algorithm_changed
        )
        self._sync_fill_algorithm_visibility()

        action_specs = {
            "start_translation": ("startTranslationButton", self.start_translation),
            "end_translation": ("endTranslationButton", self.end_translation),
            "end_and_start": ("endAndStartButton", self.end_and_start),
            "undo": ("undoButton", self._undo_current_workspace),
            "redo": ("redoButton", self._redo_current_workspace),
            "manual_overlay": (
                "manualOverlayButton",
                lambda: self._set_canvas_mode("manual"),
            ),
            "exclude_region": (
                "excludeRegionButton",
                lambda: self._set_canvas_mode("exclude"),
            ),
            "clear_region": (
                "clearRegionButton",
                lambda: self._set_canvas_mode("clear_region"),
            ),
            "clear_all": ("clearAllButton", self.clear_all_exclusions),
            "mouse_mode": (
                "mouseModeButton",
                lambda: self._set_canvas_mode("mouse"),
            ),
            "export": ("exportButton", self._export_current_workspace),
        }
        self.action_buttons = {}
        for action_id, (name, slot) in action_specs.items():
            button = require_widget(QPushButton, name)
            button.setProperty("actionId", action_id)
            button.clicked.connect(slot)
            button.setToolTip("可在“设置”中配置快捷键")
            self.action_buttons[action_id] = button

        self.auto_save_draft_check = require_widget(
            QCheckBox, "autoSaveDraftCheck"
        )
        self.auto_save_draft_check.setChecked(
            bool(self.settings.value("auto_save_draft", True))
        )
        self.auto_save_draft_check.toggled.connect(
            self._auto_save_draft_toggled
        )

        self.progress = require_widget(QProgressBar, "progress")
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFormat("%p%")
        self.progress.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Fixed,
        )
        self.status_text = require_widget(QLabel, "statusText")
        self.status_text.setWordWrap(False)
        self.status_text.setFixedHeight(self.status_text.fontMetrics().height() + 4)
        self.status_text.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Fixed,
        )
        self.statusBar().messageChanged.connect(self.status_text.setText)
        self.statusBar().messageChanged.connect(self.status_text.setToolTip)
        self.hardware_acceleration = require_widget(
            QCheckBox, "hardwareAcceleration"
        )
        self.hardware_acceleration.setChecked(
            bool(self.settings.value("hardware_acceleration", True))
        )
        self.hardware_acceleration.toggled.connect(
            lambda enabled: self.settings.setValue("hardware_acceleration", enabled)
        )
        self.ocr_model_combo = require_widget(QComboBox, "ocrModelCombo")
        saved_model_path = str(
            self.settings.value("ocr_recognition_model_path", "")
        ).strip()
        if saved_model_path and not Path(saved_model_path).is_file():
            saved_model_path = ""
            self.settings.setValue("ocr_recognition_model_path", "")
        self.ocr_model_combo.clear()
        self.ocr_model_combo.addItem("内置中英模型", "")
        if saved_model_path:
            self.ocr_model_combo.addItem(
                f"自定义：{Path(saved_model_path).name}",
                saved_model_path,
            )
            self.ocr_model_combo.setCurrentIndex(1)
        self.ocr_model_combo.addItem(
            "选择自定义 ONNX 模型…",
            "__choose_model__",
        )
        self.ocr_model_combo.currentIndexChanged.connect(
            self._ocr_model_changed
        )
        self._install_workspace_shell(central_widget, root_layout)
        self.statusBar().showMessage("打开视频开始编辑。API 密钥可在“设置”中配置。")

    @staticmethod
    def _layout_containing_widget(layout, widget):
        """递归查找包含指定控件的布局（可跨嵌套布局与子控件）。"""
        for index in range(layout.count()):
            item = layout.itemAt(index)
            if item.widget() is widget:
                return layout
            child_layout = item.layout()
            if child_layout is not None:
                found = MainWindow._layout_containing_widget(
                    child_layout, widget
                )
                if found is not None:
                    return found
            child_widget = item.widget()
            if child_widget is not None and child_widget.layout() is not None:
                found = MainWindow._layout_containing_widget(
                    child_widget.layout(), widget
                )
                if found is not None:
                    return found
        return None

    def _wrap_manual_panels(self) -> None:
        """把 .ui 的双栏 splitter 换成按 16:9 收缩的左右面板。"""
        splitter = self.video_splitter
        left = _video_panel("原视频", "播放、定位并框选区域", self.source_canvas)
        left_layout = left.layout()
        if left_layout is not None:
            left_layout.setContentsMargins(13, 12, 13, 13)
        right = _video_panel(
            "处理预览", "当前时间点的译文覆盖效果", self.preview_canvas
        )
        container = _dual_panel_row(left, right)
        self.manual_video_row = container
        root_layout = splitter.parentWidget().layout()
        if root_layout is not None:
            index = root_layout.indexOf(splitter)
            root_layout.takeAt(index)
            root_layout.insertWidget(index, container, 0)
        while splitter.count():
            old = splitter.widget(0)
            old.setParent(None)
            old.deleteLater()
        splitter.setParent(None)
        splitter.deleteLater()
        self.video_splitter = None

    def _install_workspace_shell(self, manual_page, manual_layout) -> None:
        # 去掉左右留白，让内容区贴着窗口边；上下边距与另外两页统一
        manual_layout.setContentsMargins(0, 2, 0, 2)
        manual_layout.setSpacing(4)
        toolbar_item = manual_layout.takeAt(0)
        toolbar_layout = toolbar_item.layout() if toolbar_item else None
        if toolbar_layout is None:
            raise RuntimeError("界面缺少公共工具栏。")

        progress_item = manual_layout.takeAt(0)
        progress_layout = progress_item.layout() if progress_item else None
        if progress_layout is None:
            raise RuntimeError("界面缺少公共进度与状态区域。")
        progress_layout.setParent(None)
        progress_widget = QWidget()
        progress_widget.setLayout(progress_layout)
        self.progress_widget = progress_widget

        # 视频/导出/术语这些按工作区变化的操作，放到导航行的右侧。
        timeline_toolbar_item = manual_layout.itemAt(1)
        timeline_toolbar = (
            timeline_toolbar_item.layout()
            if timeline_toolbar_item is not None
            else None
        )
        if timeline_toolbar is None:
            raise RuntimeError("界面缺少视频操作工具栏。")
        # 导入、导出放顶部工具栏“设置”后；关键术语放到手动翻译页“鼠标”按钮右侧
        self.glossary_button = self.findChild(QPushButton, "glossaryButton")
        self.import_button = self.findChild(QPushButton, "openVideoButton")
        self.export_button = self.findChild(QPushButton, "exportButton")
        for button in (
            self.glossary_button,
            self.import_button,
            self.export_button,
        ):
            if button is None:
                continue
            index = timeline_toolbar.indexOf(button)
            if index >= 0:
                item = timeline_toolbar.takeAt(index)
                del item
                button.setParent(None)

        if self.glossary_button is not None:
            mouse_button = manual_page.findChild(
                QPushButton, "mouseModeButton"
            )
            if mouse_button is not None:
                mask_layout = self._layout_containing_widget(
                    manual_layout, mouse_button
                )
                if mask_layout is not None:
                    mask_layout.insertWidget(
                        mask_layout.indexOf(mouse_button) + 1,
                        self.glossary_button,
                    )

        # 手动翻译页的播放条也换成三页共用构造，保证控件宽度与位置完全一致
        old_playback = self._layout_containing_widget(
            manual_layout, self.play_button
        )
        if old_playback is not None:
            while old_playback.count():
                item = old_playback.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()
                del item
            playback_layout, playback = _build_playback_row()
            old_playback.addLayout(playback_layout)
            self.play_button = playback["play"]
            self.speed_combo = playback["speed"]
            self.time_label = playback["time"]
            self.zoom_label = playback["zoom_label"]
            self.zoom_slider = playback["zoom_slider"]
            self.play_button.clicked.connect(self.toggle_play)
            self.zoom_slider.valueChanged.connect(self.timeline.set_zoom)

        settings_button = self.findChild(QPushButton, "settingsButton")
        ocr_combo = self.findChild(QComboBox, "ocrModelCombo")
        if settings_button is not None:
            toolbar_layout.removeWidget(settings_button)
            if ocr_combo is not None:
                ocr_index = toolbar_layout.indexOf(ocr_combo)
                toolbar_layout.insertWidget(ocr_index + 1, settings_button)
            else:
                toolbar_layout.insertWidget(0, settings_button)
        for button, text in (
            (self.import_button, "导入"),
            (self.export_button, "导出"),
        ):
            if button is None:
                continue
            button.setText(text)
            toolbar_layout.addWidget(button)

        self.import_menu = QMenu(self)
        self.import_menu.aboutToShow.connect(self._rebuild_import_menu)
        if self.import_button is not None:
            self.import_button.setMenu(self.import_menu)
        self.export_menu = QMenu(self)
        self.export_menu.aboutToShow.connect(self._rebuild_export_menu)
        if self.export_button is not None:
            self.export_button.setMenu(self.export_menu)

        toolbar_layout.setParent(None)
        toolbar_widget = QWidget()
        toolbar_widget.setLayout(toolbar_layout)
        self.common_toolbar = toolbar_widget

        self.workspace_tabs = _WorkspaceNavigation()

        self.removal_page = TextRemovalPage()
        self.removal_page.set_default_processing_options(
            str(self.removal_mask_combo.currentData()),
            str(self.fill_algorithm_combo.currentData()),
        )
        self.removal_page.start_from_beginning_checkbox.setChecked(
            bool(self.settings.value("removal_start_from_beginning", False))
        )
        self.removal_page.set_preview_options(
            normalize_repair_preview_enabled(
                self.settings.value(
                    "removal_repair_preview_enabled",
                    DEFAULT_REPAIR_PREVIEW_ENABLED,
                )
            ),
            normalize_repair_preview_enabled(
                self.settings.value(
                    "removal_mask_preview_enabled",
                    False,
                )
            ),
            normalize_repair_preview_interval_seconds(
                self.settings.value(
                    "removal_repair_preview_interval_seconds",
                    DEFAULT_REPAIR_PREVIEW_INTERVAL_SECONDS,
                )
            ),
        )
        self.removal_page.set_scan_display_options(
            normalize_repair_preview_enabled(
                self.settings.value(
                    "removal_show_recognition_results",
                    True,
                )
            ),
            normalize_repair_preview_enabled(
                self.settings.value(
                    "removal_show_image_changes",
                    True,
                )
            ),
            normalize_repair_preview_enabled(
                self.settings.value(
                    "removal_show_key_difference_blocks",
                    True,
                )
            ),
        )
        self.removal_page.setObjectName("workspacePageRemoval")
        self.removal_action_buttons = {
            "exclude_region": self.removal_page.ignore_button,
            "clear_region": self.removal_page.clear_one_button,
            "clear_all": self.removal_page.clear_all_button,
            "mouse_mode": self.removal_page.mouse_mode_button,
        }
        saved_stroke_px = self.settings.value(
            "subtitle_merge_stroke_px",
            None,
        )
        if saved_stroke_px is None:
            old_bold_value = str(
                self.settings.value("subtitle_merge_bold", False)
            ).strip().casefold()
            saved_stroke_px = (
                DEFAULT_GLOBAL_BOLD_STROKE_PX
                if old_bold_value in {"1", "true", "yes", "on"}
                else 0.0
            )
        global_bold_stroke_px = normalize_global_bold_stroke_px(
            saved_stroke_px
        )
        self.subtitle_page = SubtitleMergePage(
            global_font=str(
                self.settings.value("subtitle_merge_font_name", "") or ""
            ).strip(),
            global_bold_stroke_px=global_bold_stroke_px,
        )
        self.subtitle_page.setObjectName("workspacePageMerge")
        self.removal_page.open_video_button.hide()
        self.removal_page.export_button.hide()
        self.subtitle_page.open_video_button.hide()
        self.subtitle_page.export_button.hide()
        # 播放速度三页共用一份，切换任一页的下拉都会同步到其它页
        self._speed_combos = [
            self.speed_combo,
            self.removal_page.speed_combo,
            self.subtitle_page.speed_combo,
        ]
        for combo in self._speed_combos:
            combo.currentIndexChanged.connect(
                lambda index, source=combo: self._sync_playback_speed(
                    source, index
                )
            )
        try:
            playback_speed_index = int(
                self.settings.value("playback_speed_index", 2)
            )
        except (TypeError, ValueError):
            playback_speed_index = 2
        playback_speed_index = max(
            0,
            min(self.speed_combo.count() - 1, playback_speed_index),
        )
        for combo in self._speed_combos:
            combo.blockSignals(True)
            combo.setCurrentIndex(playback_speed_index)
            combo.blockSignals(False)
        self._sync_playback_speed(self.speed_combo, playback_speed_index)
        # 撤销/恢复由顶部公共工具栏统一提供，隐藏合并页自带的两个按钮。
        self.subtitle_page.undo_button.hide()
        self.subtitle_page.redo_button.hide()

        # 手动翻译页底部两行操作包进固定高度容器，与另外两页对齐
        def _take_named_layout(root_layout, name):
            for index in range(root_layout.count()):
                item = root_layout.itemAt(index)
                lay = item.layout()
                if lay is not None and lay.objectName() == name:
                    root_layout.takeAt(index)
                    return lay
            return None

        mask_layout = _take_named_layout(
            manual_layout, "maskAndOverlayLayout"
        )
        action_layout = _take_named_layout(
            manual_layout, "translationActionsLayout"
        )
        if mask_layout is not None or action_layout is not None:
            bottom = QWidget()
            bottom_layout = QVBoxLayout(bottom)
            bottom_layout.setContentsMargins(0, 0, 0, 0)
            bottom_layout.setSpacing(6)
            if mask_layout is not None:
                bottom_layout.addLayout(mask_layout)
            if action_layout is not None:
                bottom_layout.addLayout(action_layout)
            bottom.setFixedHeight(BOTTOM_BAR_HEIGHT)
            manual_layout.addWidget(bottom)
        manual_layout.addStretch(1)

        self.manual_page = manual_page
        self.manual_page.setObjectName("workspacePageManual")
        self._tab_modes = ("manual", "removal", "merge")
        for mode, page, label in (
            ("manual", self.manual_page, "手动翻译"),
            ("removal", self.removal_page, "文本识别去除"),
            ("merge", self.subtitle_page, "字幕视频合并"),
        ):
            self.workspace_tabs.addTab(page, label)
        self.workspace_tabs.currentChanged.connect(
            self._on_workspace_tab_changed
        )
        self.subtitle_page.history_changed.connect(
            self._update_workspace_history_controls
        )
        self._apply_workspace_colors()

        shell = QWidget()
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 8)
        shell_layout.setSpacing(2)

        shell_layout.addWidget(toolbar_widget)
        shell_layout.addWidget(progress_widget)
        shell_layout.addWidget(self.workspace_tabs, 1)
        self.setCentralWidget(shell)
        self._switch_workspace("manual")

    def _switch_workspace(self, mode: str) -> None:
        if mode not in ("manual", "removal", "merge"):
            return
        if self._workspace_switch_locked() and mode != self.current_workspace:
            return
        target_video = (
            self.project.video_path
            if mode == "manual"
            else self._workspace_video_paths.get(mode, "")
        )
        if target_video and not self._video_format_is_supported(target_video):
            QMessageBox.warning(
                self,
                "格式不符合",
                "视频格式不符合当前播放器支持范围，未导入。",
            )
            return
        if mode != "merge":
            self.merge_audio_player.pause()
        self.current_workspace = mode
        self._switch_player_source(target_video, format_checked=True)
        if not self._awaiting_initial_frame:
            self.audio_output.setMuted(
                mode == "merge"
                and self.subtitle_page.mute_source_audio
            )
        self._sync_workspace_media(mode)
        if mode == "merge":
            self._sync_merge_audio_preview(
                self.player.position(),
                force=True,
            )
        self._update_workspace_toolbar()
        self._refresh_views()

    def _on_workspace_tab_changed(self, index: int) -> None:
        if self._workspace_switch_locked():
            current_index = self._tab_modes.index(self.current_workspace)
            self.workspace_tabs.blockSignals(True)
            self.workspace_tabs.setCurrentIndex(current_index)
            self.workspace_tabs.blockSignals(False)
            if self._removal_interrupt_pending:
                self.statusBar().showMessage(
                    "正在停止文字识别任务，请等待停止完成后再切换工作区。",
                    5000,
                )
            return
        self._set_workspace_pane_tint(index)
        if 0 <= index < len(self._tab_modes):
            self._switch_workspace(self._tab_modes[index])

    def _workspace_switch_locked(self) -> bool:
        return self._translation_busy or self._removal_interrupt_pending

    def _set_workspace_pane_tint(self, index: int) -> None:
        if not hasattr(self, "workspace_tabs"):
            return
        tint = self.workspace_tabs.workspace_tint(index)
        if tint is None or not tint.isValid():
            return
        self.workspace_tabs.set_current_tint(tint)

    def _apply_workspace_colors(self) -> None:
        if not hasattr(self, "workspace_tabs"):
            return
        defaults = {
            "manual": "#45c9b6",
            "removal": "#5b9bd5",
            "merge": "#b085f5",
        }
        colors: dict[int, QColor] = {}
        for index, mode in enumerate(self._tab_modes):
            value = str(
                self.settings.value(f"workspace_colors/{mode}", defaults[mode])
            )
            color = QColor(value)
            if not color.isValid():
                color = QColor(defaults[mode])
            colors[index] = color
        # 内容区背景用配置色的暗调；标签底色与内容区一致，亮线固定鲜绿
        pages = {
            "manual": self.manual_page,
            "removal": self.removal_page,
            "merge": self.subtitle_page,
        }
        tints: dict[int, QColor] = {}
        for mode, page in pages.items():
            index = self._tab_modes.index(mode)
            tint = colors[index].darker(170)
            tints[index] = tint
            if hasattr(page, "set_theme_color"):
                # 代码构建的页面用自绘铺底，样式表背景会被内部控件压住
                page.set_theme_color(tint)
            else:
                page.setStyleSheet(
                    f"QWidget#{page.objectName()} {{ background: {tint.name()}; }}"
                )
        self.workspace_tabs.set_workspace_tints(tints)
        self._set_workspace_pane_tint(self.workspace_tabs.currentIndex())

    def _open_current_workspace_video(self) -> None:
        if self.current_workspace == "manual":
            self.open_video()
        elif self.current_workspace in {"removal", "merge"}:
            self._open_workspace_video(self.current_workspace)

    def _rebuild_import_menu(self) -> None:
        self.import_menu.clear()
        mode = self.current_workspace
        if mode == "merge":
            self.import_menu.addAction(
                "导入视频…", self._open_current_workspace_video
            )
            self.import_menu.addAction("导入 ASS 字幕…", self._open_ass_file)
            self.import_menu.addAction("导入音频…", self._open_audio_file)
        else:
            label = "打开视频…" if mode == "manual" else "导入视频…"
            if mode == "removal":
                label = "批量导入视频…"
            self.import_menu.addAction(label, self._open_current_workspace_video)

    def _rebuild_export_menu(self) -> None:
        self.export_menu.clear()
        label = {
            "manual": "导出处理后的视频…",
            "removal": "导出去字视频 + 原文 ASS…",
            "merge": "导出合成视频…",
        }.get(self.current_workspace, "导出…")
        self.export_menu.addAction(label, self._export_current_workspace)

    def _export_current_workspace(self) -> None:
        if self.current_workspace == "manual":
            self.export_video()
        elif self.current_workspace == "removal":
            self._export_removal_results(
                self.removal_page.export_segments()
            )
        elif self.current_workspace == "merge":
            if not self.subtitle_page.global_font.count():
                QMessageBox.information(
                    self,
                    "无法导出",
                    "当前 FFmpeg 尚未确认可用字体，请先检查 FFmpeg 设置。",
                )
                return
            self._export_merged_video(
                deepcopy(self.subtitle_page.document),
                "burn",
            )

    def _undo_current_workspace(self) -> None:
        if self.current_workspace == "manual":
            self.undo()
        elif self.current_workspace == "merge":
            self.subtitle_page.undo()

    def _redo_current_workspace(self) -> None:
        if self.current_workspace == "manual":
            self.redo()
        elif self.current_workspace == "merge":
            self.subtitle_page.redo()

    def _update_close_video_buttons(self) -> None:
        if not hasattr(self, "manual_video_row"):
            return
        manual_export_running = any(
            isinstance(task, ExportTask) and task.isRunning()
            for task in self._tasks
        )
        removal_busy = bool(
            self._removal_batch.active
            or (
                self._active_removal_scan
                and self._active_removal_scan.isRunning()
            )
            or (
                self._active_removal_export
                and self._active_removal_export.isRunning()
            )
        )
        merge_busy = bool(
            self._active_subtitle_export
            and self._active_subtitle_export.isRunning()
        )
        rows = (
            (
                self.manual_video_row,
                self.project.video_path,
                self._translation_busy
                or self._manual_pipeline_has_pending_work()
                or manual_export_running,
            ),
            (
                self.removal_page.video_row,
                self._workspace_video_paths.get("removal", ""),
                removal_busy,
            ),
            (
                self.subtitle_page.video_row,
                self._workspace_video_paths.get("merge", ""),
                merge_busy,
            ),
        )
        for row, video_path, busy in rows:
            row.close_video_button.setEnabled(
                bool(video_path and Path(video_path).is_file() and not busy)
            )

    def _close_workspace_video(self, mode: str) -> None:
        if mode != self.current_workspace:
            return
        video_path = (
            self.project.video_path
            if mode == "manual"
            else self._workspace_video_paths.get(mode, "")
        )
        if not video_path:
            return

        if mode == "manual":
            if (
                self._translation_busy
                or self._manual_pipeline_has_pending_work()
                or any(
                    isinstance(task, ExportTask) and task.isRunning()
                    for task in self._tasks
                )
            ):
                self.statusBar().showMessage(
                    "当前翻译或导出任务完成后才能关闭视频。",
                    5000,
                )
                return
            if self._has_unsaved_project_changes():
                prompt = QMessageBox(self)
                prompt.setWindowTitle("关闭视频")
                prompt.setText(
                    "当前手动翻译项目有未保存的更改。关闭视频前要如何处理？"
                )
                save_button = prompt.addButton(
                    "保存草稿并关闭",
                    QMessageBox.ButtonRole.AcceptRole,
                )
                discard_button = prompt.addButton(
                    "放弃更改并关闭",
                    QMessageBox.ButtonRole.DestructiveRole,
                )
                cancel_button = prompt.addButton(
                    "取消",
                    QMessageBox.ButtonRole.RejectRole,
                )
                prompt.setDefaultButton(cancel_button)
                prompt.exec()
                clicked = prompt.clickedButton()
                if clicked is save_button:
                    try:
                        self._save_draft_before_close()
                    except Exception as exc:
                        QMessageBox.critical(
                            self,
                            "保存草稿失败",
                            f"视频保持打开，草稿未能完整保存。\n{exc}",
                        )
                        return
                elif clicked is not discard_button:
                    return
        elif mode == "removal":
            if (
                self._removal_batch.active
                or (
                    self._active_removal_scan
                    and self._active_removal_scan.isRunning()
                )
                or (
                    self._active_removal_export
                    and self._active_removal_export.isRunning()
                )
            ):
                self.statusBar().showMessage(
                    "当前识别、导出或批量任务完成后才能关闭视频。",
                    5000,
                )
                return
            current_queued_path = self._removal_batch.current_path
            if current_queued_path and (
                Path(current_queued_path).resolve()
                == Path(video_path).resolve()
            ):
                self._remove_removal_batch_path(
                    current_queued_path,
                    confirm_current=True,
                )
                return
            has_results = any(
                segment.overlays or segment.exclusions
                for segment in self.removal_page.segments
            )
            if has_results:
                answer = QMessageBox.question(
                    self,
                    "关闭视频",
                    "关闭将丢弃当前视频的识别结果和分段设置；"
                    "源文件不会删除。要继续吗？",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
        elif mode == "merge":
            if (
                self._active_subtitle_export
                and self._active_subtitle_export.isRunning()
            ):
                self.statusBar().showMessage(
                    "字幕视频导出完成后才能关闭视频。",
                    5000,
                )
                return

        self._switch_player_source("")
        if mode == "manual":
            self._workspace_video_paths["manual"] = ""
            self.project = Project()
            self.project_file = ""
            self._project_dirty = False
            self._saved_project_fingerprint = self._project_fingerprint(
                self.project
            )
            self.active_segment = None
            self._clear_undo_history()
            self.timeline.set_video_path("")
            self.timeline.set_state(0.0, 0.0, [])
            self.setWindowTitle("Video Trans 视频翻译工作台")
            self._refresh_views()
        elif mode == "removal":
            self._workspace_video_paths["removal"] = ""
            self.removal_page.set_video("", 0.0)
            self.removal_page.set_processing(False, resumable=False)
        else:
            self._workspace_video_paths["merge"] = ""
            self.subtitle_page.set_video("", 0.0, notify=False)
            self.merge_audio_player.pause()

        self.statusBar().showMessage(
            "当前视频已关闭，源文件未删除。", 4000
        )
        self._update_workspace_toolbar()

    def _update_workspace_toolbar(self) -> None:
        if not hasattr(self, "workspace_tabs"):
            return
        manual = self.current_workspace == "manual"
        busy = self._translation_busy
        # 草稿与撤销/恢复是全局公共控件，任何工作区都保持可见。
        for name in (
            "openProjectButton",
            "saveProjectButton",
            "autoSaveDraftCheck",
            "undoButton",
            "redoButton",
        ):
            widget = self.findChild(QWidget, name)
            if widget is not None:
                widget.setVisible(True)
                if name == "undoButton":
                    has_history = (
                        bool(self._undo_history)
                        if manual
                        else bool(
                            self.subtitle_page._history
                            if self.current_workspace == "merge"
                            else False
                        )
                    )
                    widget.setEnabled(not busy and has_history)
                elif name == "redoButton":
                    has_history = (
                        bool(self._redo_history)
                        if manual
                        else bool(
                            self.subtitle_page._future
                            if self.current_workspace == "merge"
                            else False
                        )
                    )
                    widget.setEnabled(not busy and has_history)
                else:
                    widget.setEnabled(not busy)

        glossary = self.findChild(QWidget, "glossaryButton")
        if glossary is not None:
            glossary.setVisible(manual)
            glossary.setEnabled(not busy)

        open_button = self.findChild(QPushButton, "openVideoButton")
        if open_button is not None:
            open_button.setVisible(True)
            removal_busy = (
                self.current_workspace == "removal"
                and (
                    self._removal_batch.active
                    or (
                    (
                        self._active_removal_scan
                        and self._active_removal_scan.isRunning()
                    )
                    or (
                        self._active_removal_export
                        and self._active_removal_export.isRunning()
                    )
                    )
                )
            )
            open_button.setEnabled(not busy and not removal_busy)

        batch_busy = self._removal_batch.active
        self.workspace_tabs.setEnabled(not busy)
        self.workspace_tabs.set_navigation_enabled(
            not busy and not batch_busy
        )
        if hasattr(self, "manual_page"):
            self.manual_page.setEnabled(not busy)
        if hasattr(self, "common_toolbar"):
            self.common_toolbar.setEnabled(not busy and not batch_busy)

        export_button = self.findChild(QPushButton, "exportButton")
        if export_button is not None:
            export_button.setVisible(True)
            if self.current_workspace == "manual":
                exporting = any(
                    isinstance(task, ExportTask) and task.isRunning()
                    for task in self._tasks
                )
                enabled = bool(
                    self.project.video_path
                    and self.duration_seconds > 0
                    and self.current_image is not None
                    and not busy
                    and not exporting
                    and not self._pending_neighbor_reference_keys
                    and not self._neighbor_reference_requests
                )
            elif self.current_workspace == "removal":
                enabled = bool(
                    any(
                        segment.overlays
                        for segment in self.removal_page.segments
                    )
                    and not self._removal_batch.pending_paths
                    and not (
                        self._active_removal_scan
                        and self._active_removal_scan.isRunning()
                    )
                    and not (
                        self._active_removal_export
                        and self._active_removal_export.isRunning()
                    )
                )
            else:
                enabled = bool(
                    self._workspace_video_paths.get("merge")
                    and self.subtitle_page.document.cues
                    and self.subtitle_page.global_font.count()
                    and self.duration_seconds > 0
                    and not (
                        self._active_subtitle_export
                        and self._active_subtitle_export.isRunning()
                    )
                )
            export_button.setEnabled(enabled)

        self._update_workspace_history_controls()
        self._update_close_video_buttons()

    def _sync_workspace_media(self, mode: str) -> None:
        if self.current_image is None or self.current_image.isNull():
            return
        position = self._current_time()
        if mode == "manual":
            route_frame_to_workspace(
                mode,
                self.current_image,
                position,
                self.source_canvas,
                self.preview_canvas,
                self.removal_page,
                self.subtitle_page,
            )
            return
        if mode == "removal":
            if not (
                self._active_removal_scan
                and self._active_removal_scan.isRunning()
            ):
                self.removal_page.set_duration(self.duration_seconds)
                route_frame_to_workspace(
                    mode,
                    self.current_image,
                    position,
                    self.source_canvas,
                    self.preview_canvas,
                    self.removal_page,
                    self.subtitle_page,
                    removal_scan_active=False,
                )
        elif mode == "merge":
            self.subtitle_page.set_duration(self.duration_seconds)
            route_frame_to_workspace(
                mode,
                self.current_image,
                position,
                self.source_canvas,
                self.preview_canvas,
                self.removal_page,
                self.subtitle_page,
            )

    def _clear_player_canvases(self) -> None:
        self.source_canvas.clear_frame()
        self.preview_canvas.clear_frame()
        self.removal_page.source_canvas.clear_frame()
        self.removal_page.result_canvas.clear_frame()
        self.subtitle_page.source_canvas.clear_frame()
        self.subtitle_page.canvas.clear_frame()

    def _video_format_is_supported(self, video_path: str) -> bool:
        configured_ffmpeg = str(
            self.settings.value("ffmpeg_path", "")
        ).strip()
        ffmpeg_path = (
            configured_ffmpeg
            if configured_ffmpeg and Path(configured_ffmpeg).is_file()
            else find_ffmpeg()
        )
        ffprobe_path = find_ffprobe(ffmpeg_path)
        codec = ""
        if ffprobe_path:
            try:
                codec = probe_video_codec(ffprobe_path, video_path)
            except Exception:
                pass

        if not codec and ffmpeg_path and Path(ffmpeg_path).is_file():
            try:
                codec = probe_video_codec_with_ffmpeg(
                    ffmpeg_path,
                    video_path,
                )
            except Exception:
                pass

        return video_format_supported(
            codec,
            video_path,
            supported_decode_video_codecs(),
            supported_decode_file_formats(),
        )

    def _switch_player_source(
        self,
        video_path: str,
        *,
        format_checked: bool = False,
    ) -> bool:
        normalized_path = (
            str(Path(video_path).resolve()) if video_path else ""
        )
        player_source = self.player.source().toLocalFile()
        if (
            normalized_path
            and normalized_path == self._active_video_path
            and bool(player_source)
        ):
            return True

        if (
            normalized_path
            and not format_checked
            and not self._video_format_is_supported(normalized_path)
        ):
            QMessageBox.warning(
                self,
                "格式不符合",
                "视频格式不符合当前播放器支持范围，未导入。",
            )
            return False

        self.player.stop()
        self._awaiting_initial_frame = False
        self.current_image = None
        self.duration_seconds = 0.0
        self._active_video_path = normalized_path
        self._clear_player_canvases()

        if not normalized_path:
            self.player.setSource(QUrl())
            self.removal_page.set_duration(0.0)
            self.subtitle_page.set_duration(0.0)
            return True

        self.player.setSource(QUrl.fromLocalFile(normalized_path))
        self._awaiting_initial_frame = True
        self.audio_output.setMuted(True)
        self.player.play()
        return True

    def _open_workspace_video(self, mode: str) -> None:
        if mode not in {"removal", "merge"}:
            return
        fallback = self._workspace_video_paths.get(mode, "")
        initial_dir = self._dialog_start_directory("video", fallback)
        file_filter = (
            "视频文件 (*.mp4 *.mkv *.mov *.avi *.webm);;所有文件 (*.*)"
        )
        if mode == "removal":
            paths, _ = QFileDialog.getOpenFileNames(
                self,
                "批量导入视频",
                initial_dir,
                file_filter,
            )
            if not paths:
                return
            compatible_paths = [
                path for path in paths
                if self._video_format_is_supported(path)
            ]
            if len(compatible_paths) != len(paths):
                QMessageBox.warning(
                    self,
                    "格式不符合",
                    "部分视频格式不符合当前播放器支持范围，已跳过。",
                )
            if not compatible_paths:
                return
            self._remember_dialog_directory("video", compatible_paths[0])
            had_pending = bool(self._removal_batch.pending_paths)
            added, rejected = self._removal_batch.add(compatible_paths)
            checkpoint_reset_failed: list[str] = []
            for added_path in list(added):
                checkpoint = self._removal_checkpoint_path(added_path)
                if (
                    checkpoint is not None
                    and checkpoint.is_file()
                    and not self._delete_removal_checkpoint(checkpoint)
                ):
                    self._removal_batch.remove(added_path)
                    added.remove(added_path)
                    checkpoint_reset_failed.append(added_path)
            self._sync_removal_batch_page()
            if not had_pending and self._removal_batch.current_path:
                self._set_workspace_video(
                    "removal",
                    self._removal_batch.current_path,
                    format_checked=True,
                )
            if added:
                self.statusBar().showMessage(
                    f"已加入 {len(added)} 个视频，"
                    f"队列共 {len(self._removal_batch.pending_paths)} 个。",
                    5000,
                )
            if checkpoint_reset_failed:
                self.statusBar().showMessage(
                    "旧断点无法清理，相关视频未加入队列。",
                    7000,
                )
            elif rejected:
                self.statusBar().showMessage(
                    "所选视频已在队列中，或文件格式/路径无效。",
                    5000,
                )
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频",
            initial_dir,
            file_filter,
        )
        if path:
            self._remember_dialog_directory("video", path)
            self._set_workspace_video(mode, path)

    def _sync_removal_batch_page(self) -> None:
        batch = self._removal_batch
        self.removal_page.set_batch_queue(
            batch.pending_paths,
            active=batch.active,
            paused=batch.paused,
            completed_count=batch.completed_count,
            total_count=batch.total_count,
        )
        self._update_workspace_toolbar()

    def _show_removal_batch_queue(self) -> None:
        batch = self._removal_batch
        paused_item = batch.paused or (
            not batch.active and self.removal_page._resumable
        )
        dialog = RemovalBatchQueueDialog(
            batch.pending_paths,
            active_path=(
                batch.current_path
                if batch.active or paused_item
                else ""
            ),
            paused=paused_item,
            parent=self,
        )
        dialog.removal_requested.connect(
            lambda path: self._remove_removal_batch_path(
                path,
                confirm_current=True,
            )
        )
        dialog.removal_requested.connect(
            lambda _path: dialog.set_paths(
                batch.pending_paths,
                active_path=(
                    batch.current_path
                    if batch.active
                    or batch.paused
                    or self.removal_page._resumable
                    else ""
                ),
                paused=(
                    batch.paused
                    or (
                        not batch.active
                        and self.removal_page._resumable
                    )
                ),
            )
        )
        dialog.exec()

    def _remove_removal_batch_path(
        self,
        path: str,
        *,
        confirm_current: bool = True,
    ) -> bool:
        batch = self._removal_batch
        current_path = batch.current_path
        removing_current = bool(
            current_path
            and Path(current_path).resolve()
            == Path(path).expanduser().resolve()
        )
        if batch.active and removing_current:
            self.statusBar().showMessage(
                "当前视频正在处理中，不能移除；请先中断处理。",
                5000,
            )
            return False

        checkpoint = (
            self._removal_checkpoint_path(current_path)
            if removing_current
            else None
        )
        abandoning_progress = bool(
            removing_current
            and (
                batch.paused
                or (checkpoint is not None and checkpoint.is_file())
            )
        )
        if removing_current and abandoning_progress and confirm_current:
            answer = QMessageBox.question(
                self,
                "放弃并移除",
                "当前视频已中断。移除会放弃它未完成的处理进度和识别结果，"
                "并删除对应断点；源文件不会删除，其余队列会保留。要继续吗？",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
            if checkpoint is not None and not self._delete_removal_checkpoint(
                checkpoint
            ):
                return False
        elif removing_current and confirm_current:
            has_results = any(
                segment.overlays or segment.exclusions
                for segment in self.removal_page.segments
            )
            if has_results:
                answer = QMessageBox.question(
                    self,
                    "移除队列视频",
                    "移除当前视频会关闭预览并丢弃它的识别结果和分段设置；"
                    "源文件不会删除。要继续吗？",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return False

        if not batch.remove(path):
            return False
        if removing_current:
            if batch.current_path:
                self._set_workspace_video(
                    "removal",
                    batch.current_path,
                    format_checked=True,
                )
            else:
                self._workspace_video_paths["removal"] = ""
                self.removal_page.set_video("", 0.0)
                self.removal_page.set_processing(
                    False,
                    resumable=False,
                )
                if self.current_workspace == "removal":
                    self._switch_player_source("")
        self._sync_removal_batch_page()
        self.statusBar().showMessage(
            f"已从队列移除：{Path(path).name}。源文件未删除。",
            4000,
        )
        return True

    def _set_workspace_video(
        self,
        mode: str,
        path: str,
        *,
        format_checked: bool = False,
    ) -> bool:
        video = Path(path)
        if mode not in {"removal", "merge"} or not video.is_file():
            if path:
                QMessageBox.warning(self, "找不到视频", f"文件不存在：\n{path}")
            return False
        normalized = str(video.resolve())
        if not format_checked and not self._video_format_is_supported(normalized):
            QMessageBox.warning(
                self,
                "格式不符合",
                "视频格式不符合当前播放器支持范围，未导入。",
            )
            return False
        self._workspace_video_paths[mode] = normalized
        already_loaded = bool(
            self._active_video_path
            and Path(self._active_video_path).resolve()
            == Path(normalized).resolve()
        )
        duration = self.duration_seconds if already_loaded else 0.0
        if mode == "removal":
            self.removal_page.set_video(normalized, duration)
            if not (
                self._active_removal_scan
                and self._active_removal_scan.isRunning()
            ) and not (
                self._active_removal_export
                and self._active_removal_export.isRunning()
            ):
                checkpoint = self._removal_checkpoint_path(normalized)
                self.removal_page.set_processing(
                    False,
                    resumable=bool(checkpoint and checkpoint.is_file()),
                )
        else:
            self.subtitle_page.set_video(normalized, duration)
        if self.current_workspace == mode:
            self._switch_player_source(normalized, format_checked=True)
            self._sync_workspace_media(mode)
            self.statusBar().showMessage(f"已导入：{video.name}", 4000)
        self._update_workspace_toolbar()
        return True

    def _open_ass_file(self) -> None:
        fallback = self._workspace_video_paths.get("merge", "")
        initial_dir = self._dialog_start_directory(
            "subtitle",
            self.subtitle_page.ass_path or fallback,
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 ASS 字幕",
            initial_dir,
            "ASS 字幕 (*.ass);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            self.subtitle_page.load_ass(path)
            self._merge_workspace_dirty_changed(True)
            self._remember_dialog_directory("subtitle", path)
            self.statusBar().showMessage(
                f"已导入字幕：{Path(path).name}", 4000
            )
        except Exception as exc:
            QMessageBox.critical(self, "ASS 导入失败", str(exc))

    def _open_audio_file(self) -> None:
        fallback = (
            self.subtitle_page.audio_path
            or self._workspace_video_paths.get("merge", "")
        )
        initial_dir = self._dialog_start_directory("audio", fallback)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择音频",
            initial_dir,
            "音频文件 (*.mp3 *.wav *.m4a *.aac *.flac *.ogg *.opus *.wma *.aiff *.aif);;所有文件 (*.*)",
        )
        if not path:
            return
        normalized = str(Path(path).resolve())
        self.subtitle_page.set_imported_audio(normalized)
        self._set_merge_audio_preview_source(normalized)
        if (
            self.current_workspace == "merge"
            and self.player.playbackState()
            == QMediaPlayer.PlaybackState.PlayingState
        ):
            self._sync_merge_audio_preview(
                self.player.position(),
                force=True,
            )
        self._remember_dialog_directory("audio", path)
        self.statusBar().showMessage(
            f"已导入音频：{Path(path).name}", 5000
        )

    def _merge_workspace_dirty_changed(self, dirty: bool) -> None:
        self._sync_merge_workspace_draft()
        if dirty:
            self._project_dirty = True
        self._update_workspace_toolbar()

    def _save_merge_global_font(self, family: str) -> None:
        family = str(family).strip()
        if family:
            self.settings.setValue("subtitle_merge_font_name", family)

    def _save_merge_global_bold_stroke(self, stroke_px: float) -> None:
        self.settings.setValue(
            "subtitle_merge_stroke_px",
            normalize_global_bold_stroke_px(stroke_px),
        )

    def _start_merge_font_discovery(self) -> None:
        if not hasattr(self, "subtitle_page"):
            return
        self._merge_font_discovery_generation += 1
        generation = self._merge_font_discovery_generation
        ffmpeg = (
            str(self.settings.value("ffmpeg_path", "")).strip()
            or find_ffmpeg()
        )
        if not ffmpeg or not Path(ffmpeg).is_file():
            self.subtitle_page.set_verified_fonts([])
            self.statusBar().showMessage(
                "找不到当前 FFmpeg，合并页字体列表为空。",
                8000,
            )
            return
        candidates = enumerate_subtitle_font_candidates()
        if not candidates:
            self.subtitle_page.set_verified_fonts([])
            self.statusBar().showMessage(
                "没有枚举到系统字体，合并页字体列表为空。",
                8000,
            )
            return
        task = SubtitleFontDiscoveryTask(ffmpeg, candidates, self)
        task.result_ready.connect(
            lambda fonts, current=generation: self._merge_font_discovery_finished(
                current,
                fonts,
            )
        )
        task.failed.connect(
            lambda reason, current=generation: self._merge_font_discovery_failed(
                current,
                reason,
            )
        )
        task.finished.connect(lambda current=task: self._forget_task(current))
        self._merge_font_discovery_task = task
        self._tasks.append(task)
        task.start()

    def _merge_font_discovery_finished(
        self,
        generation: int,
        fonts: list[str],
    ) -> None:
        if generation != self._merge_font_discovery_generation:
            return
        preferred = str(
            self.settings.value("subtitle_merge_font_name", "") or ""
        ).strip()
        selected = self.subtitle_page.set_verified_fonts(fonts, preferred)
        self._update_workspace_toolbar()
        if fonts:
            self.statusBar().showMessage(
                f"FFmpeg 字体筛选完成，可选 {len(fonts)} 种字体。",
                6000,
            )
        else:
            self.statusBar().showMessage(
                "当前 FFmpeg 未能精确匹配到可用字体，字幕视频暂不可导出。",
                8000,
            )
        if selected:
            self._save_merge_global_font(selected)

    def _merge_font_discovery_failed(
        self,
        generation: int,
        reason: str,
    ) -> None:
        if generation != self._merge_font_discovery_generation:
            return
        self.subtitle_page.set_verified_fonts([])
        self._update_workspace_toolbar()
        self.statusBar().showMessage(
            f"FFmpeg 字体筛选失败，合并页字体列表为空：{reason}",
            10000,
        )

    def _merge_source_audio_mute_changed(self, muted: bool) -> None:
        if (
            self.current_workspace == "merge"
            and not self._awaiting_initial_frame
        ):
            self.audio_output.setMuted(muted)

    def _sync_merge_workspace_draft(self) -> None:
        if not hasattr(self, "subtitle_page"):
            return
        self.project.merge = WorkspaceDraft(
            video_path=self._workspace_video_paths.get("merge", ""),
            data=self.subtitle_page.draft_state(),
        )

    def _restore_merge_workspace_draft(self) -> None:
        draft = self.project.merge
        video_path = draft.video_path
        if video_path and Path(video_path).is_file():
            video_path = str(Path(video_path).resolve())
            self._workspace_video_paths["merge"] = video_path
        else:
            video_path = ""
            self._workspace_video_paths["merge"] = ""
        self.subtitle_page.set_video(video_path, 0.0, notify=False)
        self.subtitle_page.restore_draft_state(draft.data)
        audio_path = self.subtitle_page.audio_path
        self._set_merge_audio_preview_source(
            audio_path if Path(audio_path).is_file() else ""
        )

    def _set_merge_audio_preview_source(self, path: str) -> None:
        normalized = str(Path(path).resolve()) if path else ""
        if normalized == self._merge_preview_audio_path:
            return
        self.merge_audio_player.stop()
        self.merge_audio_player.setSource(
            QUrl.fromLocalFile(normalized) if normalized else QUrl()
        )
        self._merge_preview_audio_path = normalized

    def _sync_merge_audio_preview(
        self,
        position_ms: int | None = None,
        *,
        force: bool = False,
    ) -> None:
        if (
            self.current_workspace != "merge"
            or not self.subtitle_page.audio_path
            or not Path(self.subtitle_page.audio_path).is_file()
        ):
            self.merge_audio_player.pause()
            return
        if position_ms is not None:
            audio_position = self.merge_audio_player.position()
            if force or abs(audio_position - position_ms) > 1000:
                self.merge_audio_player.setPosition(max(0, position_ms))
        video_playing = (
            self.player.playbackState()
            == QMediaPlayer.PlaybackState.PlayingState
        )
        if not video_playing:
            self.merge_audio_player.pause()
            return
        audio_duration = self.merge_audio_player.duration()
        audio_target = (
            position_ms
            if position_ms is not None
            else self.merge_audio_player.position()
        )
        audio_target_at_end = (
            audio_duration > 0
            and audio_target >= audio_duration - 100
        )
        if (
            self.merge_audio_player.playbackState()
            != QMediaPlayer.PlaybackState.PlayingState
            and not audio_target_at_end
        ):
            self.merge_audio_player.play()

    def _removal_mode_changed(self, mode: str) -> None:
        selecting = mode in {"exclude", "manual", "clear_region"}
        self.removal_page.source_canvas.selecting_region = selecting
        self.removal_page.source_canvas.setCursor(
            Qt.CursorShape.CrossCursor
            if selecting
            else Qt.CursorShape.ArrowCursor
        )

    @staticmethod
    def _removal_checkpoint_path(video_path: str) -> Path | None:
        if not video_path:
            return None
        identity = sha256(
            str(Path(video_path).resolve()).casefold().encode("utf-8")
        ).hexdigest()[:16]
        return app_data_dir() / "checkpoints" / f"ocr-{identity}.json"

    def _delete_removal_checkpoint(self, checkpoint: Path) -> bool:
        temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
        try:
            checkpoint.unlink(missing_ok=True)
            temporary.unlink(missing_ok=True)
        except OSError as exc:
            self.statusBar().showMessage(
                f"无法删除断点文件：{exc}", 8000
            )
            return False
        return True

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow { background: #0d1118; color: #e7edf5; font-family: "Microsoft YaHei UI"; }
            QWidget { color: #e7edf5; font-family: "Microsoft YaHei UI"; }
            QLabel { background: transparent; }
            QLabel#subtitle, QLabel[styleRole="hint"] { color: #8794a7; font-size: 11px; }
            QLabel[styleRole="sectionTitle"] { font-size: 15px; font-weight: 700; }
            QLabel[styleRole="panelTitle"] { font-size: 14px; font-weight: 700; }
            QLabel[styleRole="panelTitle"], QLabel[styleRole="hint"] { background: transparent; }
            QCheckBox#autoSaveDraftCheck, QCheckBox#hardwareAcceleration { color: #ffffff; background: transparent; }
            QCheckBox#autoSaveDraftCheck::indicator, QCheckBox#hardwareAcceleration::indicator { width: 14px; height: 14px; border: 1px solid #ffffff; border-radius: 3px; background: transparent; }
            QCheckBox#autoSaveDraftCheck::indicator:checked, QCheckBox#hardwareAcceleration::indicator:checked { background: #ffffff; border-color: #ffffff; }
            QWidget[styleRole="videoPanel"] { background: transparent; border: none; border-radius: 0; }
            QLabel#statusText { color: #aebbd0; background: transparent; }
            QPushButton { background: #202936; color: #e5edf7; border: 1px solid #354154; border-radius: 8px; padding: 8px 12px; }
            QPushButton:hover { background: #2a3544; border-color: #59708d; }
            QMessageBox { background-color: #151b24; color: #e7edf5; }
            QMessageBox QLabel { background: transparent; color: #e7edf5; }
            QMessageBox QTextEdit { background: #0f151d; color: #d7e0ec; border: 1px solid #354154; }
            QMessageBox QPushButton { background: #202936; color: #e5edf7; border: 1px solid #526174; border-radius: 6px; padding: 6px 16px; min-width: 72px; }
            QMessageBox QPushButton:hover { background: #2a3544; border-color: #45c9b6; }
            QPushButton[styleRole="headerButton"] { padding: 8px 11px; }
            QLabel#appTitle { font-size: 17px; font-weight: 700; }
            QLabel#workspaceTitle { font-size: 26px; font-weight: 700; }
            QLabel#workspaceSubtitle { color: #94a2b6; font-size: 13px; }
            QPushButton#workspaceCard { background: #151d28; border: 1px solid #354154; border-radius: 16px; font-size: 16px; font-weight: 700; padding: 24px; }
            QPushButton#workspaceCard:hover { background: #1c2a37; border-color: #45c9b6; }
            QPushButton[workspaceNav="true"]:checked { background: #238f83; border-color: #238f83; }
            QPushButton#playButton { background: #263548; min-width: 96px; }
            QPushButton[role="primary"] { background: #238f83; border-color: #238f83; font-weight: 700; }
            QPushButton[role="primary"]:hover { background: #2ca99a; }
            QPushButton[role="export"] { background: #326fa9; border-color: #326fa9; font-weight: 700; }
            QPushButton[role="danger"] { color: #ffb0b0; }
            QPushButton:disabled { background: #171d26; color: #697486; border-color: #272f3b; }
            QLabel#progressText { color: #aebbd0; }
            QComboBox, QLineEdit, QSpinBox { background: #171e29; border: 1px solid #354154; border-radius: 6px; padding: 7px; }
            QComboBox QAbstractItemView { background: #171e29; color: #e5edf7; border: 1px solid #354154; selection-background-color: #238f83; selection-color: #ffffff; outline: none; }
            QComboBox QAbstractItemView::item { padding: 6px 10px; }
            QMenu { background: #171e29; color: #e5edf7; border: 1px solid #354154; }
            QMenu::item { padding: 7px 18px; }
            QMenu::item:selected { background: #238f83; color: #ffffff; }
            QMenu::separator { background: #354154; height: 1px; }
            QSlider { background: transparent; }
            QSlider::groove:horizontal { height: 5px; background: #2b3543; border-radius: 2px; }
            QSlider::handle:horizontal { background: #45c9b6; width: 13px; margin: -5px 0; border-radius: 6px; }
            QProgressBar { border: 1px solid #354154; border-radius: 5px; background: #171e29; text-align: center; height: 18px; }
            QProgressBar::chunk { background: #238f83; border-radius: 4px; }
            QStackedWidget { border: none; background: transparent; }
            QTableWidget { background: #0f151d; alternate-background-color: #121a24; gridline-color: #202937; border: none; selection-background-color: #238f83; }
            QTableWidget::item { padding: 4px; }
            QHeaderView::section { background: #1b2431; color: #93a0b4; border: none; border-right: 1px solid #26313f; border-bottom: 1px solid #26313f; padding: 6px; }
            QTableCornerButton::section { background: #1b2431; border: none; }
            QScrollBar:vertical { background: #12181f; width: 10px; margin: 0; border: none; }
            QScrollBar::handle:vertical { background: #354154; border-radius: 4px; min-height: 28px; }
            QScrollBar::handle:vertical:hover { background: #4a5a70; }
            QScrollBar:horizontal { background: #12181f; height: 10px; margin: 0; border: none; }
            QScrollBar::handle:horizontal { background: #354154; border-radius: 4px; min-width: 28px; }
            QScrollBar::handle:horizontal:hover { background: #4a5a70; }
            QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; border: none; background: transparent; }
            QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
            QStatusBar { color: #97a4b7; }
            """
        )
        manual_toolbar_widgets = (
            (self.removal_mask_label, self.removal_page.processing_label),
            (self.removal_mask_combo, self.removal_page.mask_combo),
            (self.fill_algorithm_label, self.removal_page.fill_label),
            (self.fill_algorithm_combo, self.removal_page.fill_combo),
            (
                self.action_buttons["exclude_region"],
                self.removal_action_buttons["exclude_region"],
            ),
            (
                self.action_buttons["clear_region"],
                self.removal_action_buttons["clear_region"],
            ),
            (
                self.action_buttons["clear_all"],
                self.removal_action_buttons["clear_all"],
            ),
            (
                self.action_buttons["mouse_mode"],
                self.removal_action_buttons["mouse_mode"],
            ),
        )
        for manual_widget, removal_widget in manual_toolbar_widgets:
            removal_widget.setFixedWidth(manual_widget.sizeHint().width())

    def _current_time(self) -> float:
        return self.player.position() / 1000.0

    def _frame_changed(self, frame) -> None:
        image = frame.toImage()
        if image.isNull():
            return
        self.current_image = image.copy()
        self.video_width, self.video_height = image.width(), image.height()
        route_frame_to_workspace(
            self.current_workspace,
            image,
            self._current_time(),
            self.source_canvas,
            self.preview_canvas,
            self.removal_page,
            self.subtitle_page,
            removal_scan_active=bool(
                self._active_removal_scan
                and self._active_removal_scan.isRunning()
            ),
        )
        if self._awaiting_initial_frame:
            self._awaiting_initial_frame = False
            self.player.pause()
            self.player.setPosition(0)
            self.audio_output.setMuted(
                self.current_workspace == "merge"
                and self.subtitle_page.mute_source_audio
            )
            self.play_button.setText("▶ 播放")
        self._update_workspace_toolbar()
        self._refresh_views()

    def _duration_changed(self, duration_ms: int) -> None:
        self.duration_seconds = max(0, duration_ms / 1000)
        if self.current_workspace == "removal":
            self.removal_page.set_duration(self.duration_seconds)
        elif self.current_workspace == "merge":
            self.subtitle_page.set_duration(self.duration_seconds)
        self._update_workspace_toolbar()
        self._refresh_views()
        if self._removal_batch.active:
            self._try_start_removal_batch_video()

    def _position_changed(self, position_ms: int) -> None:
        position = position_ms / 1000
        self.time_label.setText(
            f"{self._format_time(position)} / {self._format_time(self.duration_seconds)}"
        )
        if self.current_workspace == "removal":
            self.removal_page.set_position(position)
        elif self.current_workspace == "merge":
            self.subtitle_page.set_position(position)
            if self.player.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
                self._sync_merge_audio_preview(position_ms)
        self._refresh_views()

    def _playback_state_changed(self, state) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play_button.setText(
            "⏸ 暂停" if playing else "▶ 播放"
        )
        self.removal_page.set_playing(playing)
        self.subtitle_page.set_playing(playing)
        if self.current_workspace == "merge":
            self._sync_merge_audio_preview(
                self.player.position(),
                force=True,
            )

    @staticmethod
    def _format_time(seconds: float) -> str:
        total = max(0, int(seconds))
        hours, remainder = divmod(total, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"

    def _refresh_views(self) -> None:
        if self.current_workspace != "manual":
            return
        now = self._current_time()
        visible = []
        visible_contexts = []
        for segment in self.project.segments:
            segment_end = (
                self.duration_seconds if segment.end is None else segment.end
            )
            if not segment.start <= now < segment_end:
                continue
            for box in segment.overlays:
                box_start = max(
                    segment.start,
                    segment.start
                    if box.start_time is None
                    else box.start_time,
                )
                box_end = min(
                    segment_end,
                    segment_end if box.end_time is None else box.end_time,
                )
                if box_start <= now < box_end:
                    visible.append(box)
                    visible_contexts.append((segment, box))
        self.source_canvas.set_exclusions(self.project.exclusions)
        self.source_canvas.set_ocr_labels(
            [
                box
                for box in visible
                if box.ocr_contrast is not None
                and box.ocr_confidence_percent is not None
                and box.ocr_text_height_px is not None
            ]
        )
        font_family = str(
            self.settings.value("font_family", "Microsoft YaHei UI")
        )
        self.source_canvas.set_font_family(font_family)
        self.preview_canvas.set_font_family(font_family)
        self.preview_canvas.set_repair_expansion_pixels(
            self._repair_expansion_pixels()
        )
        self.preview_canvas.set_reference_candidate_counts(
            *self._reference_candidate_counts()
        )
        self.preview_canvas.set_image_similarity_settings(
            self._image_similarity_settings()
        )
        self.preview_canvas.set_video_path(self.project.video_path)
        self.source_canvas.set_overlays([])
        repair_mode, removal_mask_mode = resolve_repair_options(
            str(self.removal_mask_combo.currentData()),
            str(self.fill_algorithm_combo.currentData()),
            str(self.settings.value("removal_mask_mode", RECTANGLE_MASK)),
            SCENE_FRAME_REPAIR,
        )
        self.preview_canvas.set_removal_mask_mode(removal_mask_mode)
        self.preview_canvas.set_repair_mode(repair_mode)
        repair_references = {}
        overlay_repair_options = {}
        if self.project.video_path:
            for segment, box in visible_contexts:
                box_repair_mode, box_mask_mode = (
                    resolve_overlay_repair_options(
                        box,
                        segment,
                        repair_mode,
                        removal_mask_mode,
                    )
                )
                overlay_repair_options[box.overlay_id] = (
                    box_repair_mode,
                    box_mask_mode,
                )
                if box_repair_mode == SCENE_FRAME_REPAIR:
                    reference_key = self._neighbor_reference_key(segment, box)
                    references = self._repair_reference_cache.get(reference_key)
                    if references is not None:
                        repair_references[box.overlay_id] = references
        self.preview_canvas.set_overlay_repair_options(overlay_repair_options)
        self.preview_canvas.set_repair_references(repair_references)
        self.preview_canvas.set_overlays(visible)
        self.timeline.set_state(self.duration_seconds, now, self.project.segments)

    def _neighbor_reference_key(
        self,
        segment: TranslationSegment,
        box: OverlayBox,
    ) -> tuple:
        return (
            self.project.video_path,
            box.overlay_id,
            box.source_rect,
            self.video_width,
            self.video_height,
            self._repair_expansion_pixels(),
            self._reference_candidate_counts(),
        )

    def _queue_translation_reference_search(
        self,
        segment: TranslationSegment,
        overlays: list[OverlayBox],
        phase: str = "before",
    ) -> None:
        if not self.project.video_path:
            return

        fallback_repair_mode = normalize_repair_algorithm(
            str(self.fill_algorithm_combo.currentData()),
            SCENE_FRAME_REPAIR,
        )
        fallback_mask_mode = str(
            self.settings.value("removal_mask_mode", RECTANGLE_MASK)
        )
        expansion_pixels = self._repair_expansion_pixels()
        before_candidate_count, after_candidate_count = (
            self._reference_candidate_counts()
        )
        requests = []
        for box in overlays:
            repair_mode, mask_mode = resolve_overlay_repair_options(
                box,
                segment,
                fallback_repair_mode,
                fallback_mask_mode,
            )
            if repair_mode != SCENE_FRAME_REPAIR:
                continue
            reference_key = self._neighbor_reference_key(segment, box)
            search_key = (reference_key, phase)
            if (
                search_key in self._completed_neighbor_reference_searches
                or search_key in self._pending_neighbor_reference_keys
            ):
                continue
            if phase == "after":
                self._repair_reference_cache[reference_key] = []
            requests.append(
                (
                    reference_key,
                    phase,
                    self.project.video_path,
                    copy(segment),
                    copy(box),
                    self.video_width,
                    self.video_height,
                    self.duration_seconds,
                    mask_mode,
                    expansion_pixels,
                    before_candidate_count,
                    after_candidate_count,
                )
            )
        if requests:
            self._queue_neighbor_reference_requests(requests)
            self.statusBar().showMessage(
                "正在搜索文字出现前的干净帧，完成后会更新预览。"
                if phase == "before"
                else "前帧不可用，正在搜索文字结束后的干净帧。"
            )

    def _has_suitable_repair_reference(
        self,
        segment: TranslationSegment,
        box: OverlayBox,
    ) -> bool:
        reference_key = self._neighbor_reference_key(segment, box)
        references = self._repair_reference_cache.get(reference_key, [])
        if not references:
            return False

        preview_image = self._overlay_preview_frames.get(box.overlay_id)
        if preview_image is not None and not preview_image.isNull():
            frame = _qimage_to_bgr(preview_image)
        else:
            timestamp = (
                segment.start if box.start_time is None else box.start_time
            )
            frame = self._read_video_frame(timestamp)
        if frame is None:
            return False
        if frame.shape[1] != self.video_width or frame.shape[0] != self.video_height:
            frame = cv2.resize(frame, (self.video_width, self.video_height))

        repair_mode, mask_mode = resolve_overlay_repair_options(
            box,
            segment,
            normalize_repair_algorithm(
                str(self.fill_algorithm_combo.currentData()),
                SCENE_FRAME_REPAIR,
            ),
            str(self.settings.value("removal_mask_mode", RECTANGLE_MASK)),
        )
        if repair_mode != SCENE_FRAME_REPAIR:
            return True
        timestamp = segment.start if box.start_time is None else box.start_time
        active_overlays = [
            candidate
            for candidate in segment.overlays
            if (candidate.start_time is None or candidate.start_time <= timestamp)
            and (candidate.end_time is None or timestamp < candidate.end_time)
        ]
        return (
            select_suitable_reference(
                frame,
                box,
                references,
                active_overlays,
                mask_mode,
                self._repair_expansion_pixels(),
                similarity_settings=self._image_similarity_settings(),
            )
            is not None
        )

    def _read_video_frame(self, timestamp: float):
        capture = cv2.VideoCapture(self.project.video_path)
        if not capture.isOpened():
            capture.release()
            return None
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
            last_time = max(0.0, duration - 1.0 / max(1.0, fps))
            target = max(0.0, min(float(timestamp), last_time))
            capture.set(cv2.CAP_PROP_POS_MSEC, target * 1000.0)
            success, frame = capture.read()
        finally:
            capture.release()
        if not success:
            return None
        if (
            frame.shape[1] != self.video_width
            or frame.shape[0] != self.video_height
        ):
            frame = cv2.resize(
                frame,
                (self.video_width, self.video_height),
            )
        return frame

    def _queue_neighbor_reference_requests(self, requests: list[tuple]) -> None:
        if not requests:
            return
        for request in requests:
            search_key = (request[0], request[1])
            self._pending_neighbor_reference_keys.add(search_key)
            self._neighbor_reference_requests.setdefault(search_key, request)
        self._set_translation_busy(True)
        self._start_neighbor_reference_task()

    def _start_neighbor_reference_task(self) -> None:
        if (
            self._active_neighbor_reference_task is not None
            or not self._neighbor_reference_requests
        ):
            return
        requests = list(self._neighbor_reference_requests.values())
        self._neighbor_reference_requests.clear()
        task = NeighborReferenceTask(requests, self)
        task.references_ready.connect(self._cache_neighbor_references)
        task.finished.connect(
            lambda current=task: self._finish_neighbor_reference_task(current)
        )
        self._active_neighbor_reference_task = task
        self._tasks.append(task)
        try:
            task.start()
        except RuntimeError as exc:
            self._pending_neighbor_reference_keys.difference_update(
                task.request_keys
            )
            if self._active_neighbor_reference_task is task:
                self._active_neighbor_reference_task = None
            if task in self._tasks:
                self._tasks.remove(task)
            self.statusBar().showMessage(
                f"无法启动前后帧搜索：{exc}",
                6000,
            )
            if self._neighbor_reference_requests:
                self._start_neighbor_reference_task()
            elif self.current_workspace == "manual":
                try:
                    self._refresh_views()
                except Exception as followup_error:
                    self.statusBar().showMessage(
                        f"更新预览失败：{followup_error}",
                        6000,
                    )
            self._sync_manual_pipeline_busy()

    def _cache_neighbor_references(self, references: dict) -> None:
        for (reference_key, phase), found in references.items():
            cached = self._repair_reference_cache.setdefault(
                reference_key,
                [],
            )
            cached.extend(found)
            self._completed_neighbor_reference_searches.add(
                (reference_key, phase)
            )

    def _finish_neighbor_reference_task(
        self,
        task: NeighborReferenceTask,
    ) -> None:
        self._pending_neighbor_reference_keys.difference_update(
            task.request_keys
        )
        if self._active_neighbor_reference_task is task:
            self._active_neighbor_reference_task = None
        try:
            for request in task.requests:
                reference_key, phase, _path, segment, box = request[:5]
                live_segment = next(
                    (
                        item
                        for item in self.project.segments
                        if any(
                            candidate.overlay_id == box.overlay_id
                            for candidate in item.overlays
                        )
                    ),
                    segment,
                )
                live_box = next(
                    (
                        candidate
                        for candidate in live_segment.overlays
                        if candidate.overlay_id == box.overlay_id
                    ),
                    box,
                )
                references = self._repair_reference_cache.get(
                    reference_key,
                    [],
                )
                if phase == "before":
                    before_is_suitable = (
                        self._has_suitable_repair_reference(
                            live_segment,
                            live_box,
                        )
                    )
                    if before_is_suitable:
                        self.statusBar().showMessage(
                            "前帧参考适合当前文字框；预览仍会逐帧复核，"
                            "不匹配时回退邻近修复。"
                        )
                    elif live_segment.end is not None:
                        self.statusBar().showMessage(
                            "前帧参考不适合当前画面，正在搜索文字结束后的后帧。"
                        )
                        self._queue_translation_reference_search(
                            live_segment,
                            [live_box],
                            phase="after",
                        )
                    else:
                        self.statusBar().showMessage(
                            "前帧参考不适合当前画面；当前帧使用邻近修复，"
                            "分段结束后再搜索后帧。"
                        )
                else:
                    phase_references = [
                        reference
                        for reference in references
                        if reference.phase == phase
                    ]
                    self.statusBar().showMessage(
                        f"后帧搜索完成：找到 {len(phase_references)} 个候选；"
                        "预览会逐帧复核，不匹配时回退邻近修复。"
                    )
            if self._neighbor_reference_requests:
                self._start_neighbor_reference_task()
            elif self.current_workspace == "manual":
                self._refresh_views()
        except Exception as exc:
            self.statusBar().showMessage(
                f"更新前后帧修复预览失败：{exc}",
                6000,
            )
        finally:
            self._forget_task(task)

    def _text_processing_mode_changed(self, _index: int) -> None:
        processing_mode = str(self.removal_mask_combo.currentData())
        self.settings.setValue("text_processing_mode", processing_mode)
        self.removal_page.set_default_processing_options(
            processing_mode,
            str(self.fill_algorithm_combo.currentData()),
        )
        _, mask_mode = resolve_repair_options(
            processing_mode,
            str(self.fill_algorithm_combo.currentData()),
        )
        self.settings.setValue("removal_mask_mode", mask_mode)
        self._sync_fill_algorithm_visibility()
        self._refresh_views()

    def _removal_processing_options_changed(
        self,
        processing_mode: str,
        fill_algorithm: str,
    ) -> None:
        processing_mode = infer_text_processing_mode(
            processing_mode,
            fill_algorithm,
        )
        fill_algorithm = normalize_repair_algorithm(
            fill_algorithm,
            SCENE_FRAME_REPAIR,
        )
        self.removal_page.set_default_processing_options(
            processing_mode,
            fill_algorithm,
        )
        self.settings.setValue("text_processing_mode", processing_mode)
        self.settings.setValue("background_repair_mode", fill_algorithm)
        _, mask_mode = resolve_repair_options(
            processing_mode,
            fill_algorithm,
        )
        self.settings.setValue("removal_mask_mode", mask_mode)

    def _fill_algorithm_changed(self, _index: int) -> None:
        mode = normalize_repair_algorithm(
            str(self.fill_algorithm_combo.currentData()),
            SCENE_FRAME_REPAIR,
        )
        self.settings.setValue("background_repair_mode", mode)
        self.removal_page.set_default_processing_options(
            str(self.removal_mask_combo.currentData()),
            mode,
        )
        self._refresh_views()

    def _sync_fill_algorithm_visibility(self) -> None:
        self.fill_algorithm_label.setVisible(True)
        self.fill_algorithm_combo.setVisible(True)

    def _record_undo(self) -> None:
        self._commit_undo_entry(self._history_snapshot())

    def _commit_undo_entry(self, entry: _HistoryEntry) -> None:
        self._undo_history.append(entry)
        del self._undo_history[:-10]
        self._redo_history.clear()
        self._project_dirty = True
        self._update_history_controls()

    def _active_segment_index(self) -> int | None:
        return next(
            (
                index
                for index, segment in enumerate(self.project.segments)
                if segment is self.active_segment
            ),
            None,
        )

    def _history_snapshot(self) -> _ProjectHistorySnapshot:
        return _ProjectHistorySnapshot(
            deepcopy(self.project),
            self._active_segment_index(),
        )

    def _restore_history_snapshot(
        self,
        snapshot: _HistoryEntry,
    ) -> None:
        if isinstance(snapshot, _OverlayMoveHistorySnapshot):
            self._set_overlay_position(snapshot.overlay_id, snapshot.before_position)
            return
        self.project = snapshot.project
        active_index = snapshot.active_index
        self.active_segment = (
            self.project.segments[active_index]
            if active_index is not None and active_index < len(self.project.segments)
            else None
        )

    def _set_overlay_position(
        self,
        overlay_id: str,
        position: tuple[float, float],
    ) -> None:
        target = None
        for segment in self.project.segments:
            for overlay in segment.overlays:
                if overlay.overlay_id == overlay_id:
                    overlay.x, overlay.y = position
                    target = overlay
        if target is None:
            return
        for exclusion in self.project.exclusions:
            if exclusion.get("overlay_id") == overlay_id:
                exclusion.update(
                    {
                        "x": target.source_x,
                        "y": target.source_y,
                        "width": target.source_width,
                        "height": target.source_height,
                    }
                )

    def _clear_undo_history(self) -> None:
        self._undo_history.clear()
        self._redo_history.clear()
        self._pending_overlay_move = None
        self._update_history_controls()

    def _update_history_controls(self) -> None:
        self._update_workspace_history_controls()

    def _update_workspace_history_controls(self) -> None:
        if not hasattr(self, "action_buttons"):
            return
        undo_button = self.action_buttons.get("undo")
        redo_button = self.action_buttons.get("redo")
        if undo_button is None or redo_button is None:
            return
        mode = getattr(self, "current_workspace", "manual")
        if mode == "manual":
            busy = (
                self._translation_busy
                or self._manual_pipeline_has_pending_work()
            )
            undo_button.setEnabled(not busy and bool(self._undo_history))
            redo_button.setEnabled(not busy and bool(self._redo_history))
        elif mode == "merge" and hasattr(self, "subtitle_page"):
            undo_button.setEnabled(bool(self.subtitle_page._history))
            redo_button.setEnabled(bool(self.subtitle_page._future))
        else:
            undo_button.setEnabled(False)
            redo_button.setEnabled(False)

    def undo(self) -> None:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage("请等待当前识别或翻译任务完成后再撤销。", 3000)
            return
        if not self._undo_history:
            return
        entry = self._undo_history.pop()
        if isinstance(entry, _OverlayMoveHistorySnapshot):
            self._redo_history.append(entry)
            del self._redo_history[:-10]
            self._set_overlay_position(entry.overlay_id, entry.before_position)
        else:
            self._redo_history.append(
                _ProjectHistorySnapshot(
                    self.project,
                    self._active_segment_index(),
                )
            )
            del self._redo_history[:-10]
            self._restore_history_snapshot(entry)
        self._project_dirty = True
        self._update_history_controls()
        self._update_translation_controls()
        self._refresh_views()
        self.statusBar().showMessage("已撤销一步。", 3000)

    def redo(self) -> None:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage("请等待当前识别或翻译任务完成后再恢复。", 3000)
            return
        if not self._redo_history:
            return
        entry = self._redo_history.pop()
        if isinstance(entry, _OverlayMoveHistorySnapshot):
            self._undo_history.append(entry)
            del self._undo_history[:-10]
            self._set_overlay_position(entry.overlay_id, entry.after_position)
        else:
            self._undo_history.append(
                _ProjectHistorySnapshot(
                    self.project,
                    self._active_segment_index(),
                )
            )
            del self._undo_history[:-10]
            self._restore_history_snapshot(entry)
        self._project_dirty = True
        self._update_history_controls()
        self._update_translation_controls()
        self._refresh_views()
        self.statusBar().showMessage("已恢复一步。", 3000)

    def _update_translation_controls(self) -> None:
        if not hasattr(self, "action_buttons"):
            return
        task_running = self._manual_pipeline_has_pending_work()
        can_queue_next = self._can_queue_translation_after_ocr()
        export_running = any(
            isinstance(task, ExportTask) and task.isRunning()
            for task in self._tasks
        )
        active = self.active_segment is not None
        self.action_buttons["start_translation"].setEnabled(
            not self._translation_busy
            and not active
            and not task_running
            and not export_running
        )
        self.action_buttons["end_translation"].setEnabled(
            not self._translation_busy and active
        )
        self.action_buttons["end_and_start"].setEnabled(
            (not self._translation_busy and active) or can_queue_next
        )
        controls_enabled = (
            not self._translation_busy
            and not task_running
            and not export_running
        )
        self.removal_mask_combo.setEnabled(controls_enabled)
        self.fill_algorithm_combo.setEnabled(controls_enabled)
        self._update_workspace_toolbar()
        if can_queue_next:
            # OCR uses snapshots of the frame and exclusions; only this
            # explicitly supported segment-boundary action stays available.
            self.workspace_tabs.setEnabled(True)
            self.manual_page.setEnabled(True)
            self.common_toolbar.setEnabled(True)
            for action, button in self.action_buttons.items():
                button.setEnabled(action == "end_and_start")

    def _can_queue_translation_after_ocr(self) -> bool:
        return bool(
            self.active_segment is not None
            and not self._start_after_translation_task
            and not self._ocr_result_processing
            and not self._pending_neighbor_reference_keys
            and not self._neighbor_reference_requests
            and any(
                isinstance(task, OCRTranslateTask) and task.isRunning()
                for task in self._tasks
            )
            and not any(
                isinstance(task, NeighborReferenceTask)
                and task.isRunning()
                for task in self._tasks
            )
        )

    def _manual_pipeline_has_pending_work(self) -> bool:
        pipeline_tasks = (
            OCRTranslateTask,
            NeighborReferenceTask,
        )
        return bool(
            self._ocr_task_pending_result
            or self._ocr_result_processing
            or self._pending_neighbor_reference_keys
            or self._neighbor_reference_requests
            or any(
                isinstance(task, pipeline_tasks) and task.isRunning()
                for task in self._tasks
            )
        )

    def _sync_manual_pipeline_busy(self) -> None:
        busy = self._manual_pipeline_has_pending_work()
        if busy:
            if not self._translation_busy:
                self._set_translation_busy(True)
            return
        if self._start_after_translation_task:
            if not self._queued_translation_start_scheduled:
                self._queued_translation_start_scheduled = True
                QTimer.singleShot(0, self._start_queued_translation)
            return
        if self._translation_busy:
            self._set_translation_busy(False)

    def _start_queued_translation(self) -> None:
        self._queued_translation_start_scheduled = False
        if self._manual_pipeline_has_pending_work():
            self._sync_manual_pipeline_busy()
            return
        if not self._start_after_translation_task:
            if self._translation_busy:
                self._set_translation_busy(False)
            return
        self._start_after_translation_task = False
        self._set_translation_busy(False)
        self.start_translation()

    def _set_translation_busy(self, busy: bool) -> None:
        self._translation_busy = busy
        for button in self.header_buttons:
            button.setEnabled(not busy)
        for button in self.action_buttons.values():
            button.setEnabled(not busy)
        self._update_history_controls()
        self.action_buttons["export"].setEnabled(
            not busy
            and not any(
                isinstance(task, ExportTask) and task.isRunning()
                for task in self._tasks
            )
        )
        for widget in (
            self.source_canvas,
            self.preview_canvas,
        ):
            widget.setEnabled(not busy)
        if hasattr(self, "manual_page"):
            self.manual_page.setEnabled(not busy)
        if hasattr(self, "workspace_tabs"):
            self.workspace_tabs.setEnabled(not busy)
        if hasattr(self, "common_toolbar"):
            self.common_toolbar.setEnabled(not busy)
        exporting = any(
            isinstance(task, ExportTask) and task.isRunning()
            for task in self._tasks
        )
        self.hardware_acceleration.setEnabled(not busy and not exporting)
        self.auto_save_draft_check.setEnabled(not busy and not exporting)
        self.ocr_model_combo.setEnabled(not busy and not exporting)
        self._update_translation_controls()

    def _translation_progress(self, percent: int, message: str) -> None:
        self.progress.setValue(max(0, min(100, percent)))
        self.statusBar().showMessage(message)

    def _preview_options_changed(
        self,
        repair_enabled: bool,
        mask_enabled: bool,
        interval_seconds: float,
    ) -> None:
        repair_enabled = normalize_repair_preview_enabled(repair_enabled)
        mask_enabled = normalize_repair_preview_enabled(mask_enabled)
        interval_seconds = normalize_repair_preview_interval_seconds(
            interval_seconds
        )
        self.settings.setValue(
            "removal_repair_preview_enabled",
            repair_enabled,
        )
        self.settings.setValue(
            "removal_mask_preview_enabled",
            mask_enabled,
        )
        self.settings.setValue(
            "removal_repair_preview_interval_seconds",
            interval_seconds,
        )
        task = self._active_removal_scan
        if task is not None and task.isRunning():
            task.set_preview_options(
                repair_enabled,
                mask_enabled,
                interval_seconds,
            )

    def _scan_display_options_changed(
        self,
        recognition_enabled: bool,
        image_changes_enabled: bool,
        key_difference_blocks_enabled: bool,
    ) -> None:
        options = (
            normalize_repair_preview_enabled(recognition_enabled),
            normalize_repair_preview_enabled(image_changes_enabled),
            normalize_repair_preview_enabled(
                key_difference_blocks_enabled
            ),
        )
        for key, value in zip(
            (
                "removal_show_recognition_results",
                "removal_show_image_changes",
                "removal_show_key_difference_blocks",
            ),
            options,
        ):
            self.settings.setValue(key, value)
        task = self._active_removal_scan
        if task is not None and task.isRunning():
            task.set_scan_display_options(*options)

    def _start_removal_processing(
        self,
        segments: list[TranslationSegment],
        start_from_beginning: bool = False,
        timeline_position: float = 0.0,
    ) -> None:
        start_time = (
            0.0
            if start_from_beginning
            else float(timeline_position)
        )
        if self._removal_batch.pending_paths:
            self._removal_batch_start_request = None
            queued_path = self._removal_batch.current_path
            visible_paths = (
                self._workspace_video_paths.get("removal", ""),
                self._active_video_path,
            )
            if queued_path and all(
                path
                and Path(path).resolve() == Path(queued_path).resolve()
                for path in visible_paths
            ):
                self._removal_batch_start_request = (
                    str(Path(queued_path).resolve()),
                    start_time,
                )
            self._start_removal_batch()
        else:
            self._start_removal_scan(segments, start_time=start_time)

    def _start_removal_batch(self, *, resume: bool = False) -> None:
        if (
            self._active_removal_scan
            and self._active_removal_scan.isRunning()
        ) or (
            self._active_removal_export
            and self._active_removal_export.isRunning()
        ):
            self._removal_batch_start_request = None
            return
        if not self._removal_batch.start(resume=resume):
            self._removal_batch_start_request = None
            return
        if resume:
            self._removal_batch_start_request = None
        self._removal_batch_pause_requested = False
        self._removal_batch_current_error = ""
        self._removal_batch_current_outcome = ""
        self.removal_page.set_processing(
            True,
            resumable=False,
            supports_interrupt=True,
        )
        self._sync_removal_batch_page()
        if self.current_workspace != "removal":
            self._switch_workspace("removal")
        self._load_current_removal_batch_video()

    def _load_current_removal_batch_video(self) -> None:
        batch = self._removal_batch
        video_path = batch.current_path
        if not batch.active or not video_path:
            return
        if not Path(video_path).is_file():
            self._complete_removal_batch_current(
                "failed",
                "视频文件不存在。",
            )
            return

        workspace_path = self._workspace_video_paths.get("removal", "")
        player_path = self._active_video_path
        same_workspace_video = bool(
            workspace_path
            and Path(workspace_path).resolve()
            == Path(video_path).resolve()
        )
        same_player_video = bool(
            player_path
            and Path(player_path).resolve() == Path(video_path).resolve()
        )
        if not same_workspace_video or not same_player_video:
            self._set_workspace_video("removal", video_path)
        self._try_start_removal_batch_video()

    def _try_start_removal_batch_video(self) -> None:
        batch = self._removal_batch
        if (
            not batch.active
            or batch.cancel_requested
            or not batch.current_path
            or self.duration_seconds <= 0
            or (
                self._active_removal_scan
                and self._active_removal_scan.isRunning()
            )
            or (
                self._active_removal_export
                and self._active_removal_export.isRunning()
            )
        ):
            return
        current_path = self._workspace_video_paths.get("removal", "")
        player_path = self._active_video_path
        if not current_path or (
            Path(current_path).resolve()
            != Path(batch.current_path).resolve()
        ) or not player_path or (
            Path(player_path).resolve()
            != Path(batch.current_path).resolve()
        ):
            return
        self.statusBar().showMessage(
            f"批量处理 {batch.completed_count + 1}/{batch.total_count}："
            f"{Path(batch.current_path).name}，正在扫描…"
        )
        start_time = None
        start_request = self._removal_batch_start_request
        if start_request is not None:
            requested_path, requested_time = start_request
            self._removal_batch_start_request = None
            if Path(requested_path).resolve() == Path(batch.current_path).resolve():
                start_time = requested_time
        self._start_removal_scan(
            deepcopy(self.removal_page.segments),
            start_time=start_time,
        )

    def _complete_removal_batch_current(
        self,
        outcome: str,
        error: str = "",
    ) -> None:
        batch = self._removal_batch
        completed_path = batch.complete_current(outcome, error)
        if not completed_path:
            return
        self._removal_batch_current_error = ""
        self._removal_batch_current_outcome = ""
        checkpoint = self._removal_checkpoint_path(completed_path)
        self.removal_page.set_processing(
            False,
            resumable=bool(checkpoint and checkpoint.is_file()),
        )
        self._sync_removal_batch_page()
        if batch.pending_paths:
            QTimer.singleShot(
                0,
                self._load_current_removal_batch_video,
            )
            return
        self._finish_removal_batch()

    def _finish_removal_batch_cancel(self) -> None:
        batch = self._removal_batch
        batch.finish_cancel()
        self._removal_batch_pause_requested = False
        self._removal_batch_current_error = ""
        self._removal_batch_current_outcome = ""
        self._sync_removal_batch_page()
        self.removal_page.set_processing(False, resumable=False)
        self.progress.setValue(0)
        self.statusBar().showMessage(
            "批量处理已停止，未完成视频仍保留在队列中，可单独移除或再次处理。",
            8000,
        )

    def _finish_removal_batch(self) -> None:
        batch = self._removal_batch
        total = batch.total_count
        exported = batch.exported_count
        skipped = batch.skipped_count
        failures = list(batch.failures)
        batch.clear()
        self._sync_removal_batch_page()
        self.removal_page.set_processing(False, resumable=False)
        summary = (
            f"批量处理完成：{exported} 个已导出，"
            f"{skipped} 个未识别到文字而跳过，"
            f"{len(failures)} 个失败，共 {total} 个。"
        )
        if failures:
            details = "\n".join(
                f"{Path(path).name}：{error}"
                for path, error in failures[:8]
            )
            if len(failures) > 8:
                details += f"\n另有 {len(failures) - 8} 个失败项。"
            QMessageBox.warning(
                self,
                "批量处理完成",
                f"{summary}\n\n失败详情：\n{details}",
            )
        self.statusBar().showMessage(summary, 12000)

    def _removal_task_status(self, message: str) -> None:
        batch = self._removal_batch
        if batch.active and batch.current_path:
            message = (
                f"批量处理 {batch.completed_count + 1}/"
                f"{batch.total_count}："
                f"{Path(batch.current_path).name}；{message}"
            )
        self.statusBar().showMessage(message)

    def _start_removal_scan(
        self,
        segments: list[TranslationSegment],
        *,
        start_time: float | None = None,
    ) -> None:
        video_path = self._workspace_video_paths.get("removal", "")
        if not video_path or not Path(video_path).is_file():
            if self._removal_batch.active:
                self._complete_removal_batch_current(
                    "failed",
                    "当前队列视频不存在。",
                )
            else:
                QMessageBox.information(
                    self,
                    "尚未导入视频",
                    "请先导入视频。",
                )
            return
        if self._active_removal_scan and self._active_removal_scan.isRunning():
            return
        if self._active_removal_export and self._active_removal_export.isRunning():
            return
        self._removal_reference_cache.clear()
        checkpoint = self._removal_checkpoint_path(video_path)
        if checkpoint is None:
            if self._removal_batch.active:
                self._complete_removal_batch_current(
                    "failed",
                    "无法创建扫描断点文件。",
                )
            return
        if start_time is not None:
            start_time = max(
                0.0,
                min(float(start_time), self.duration_seconds),
            )
            if (
                checkpoint.is_file()
                and not self._removal_batch.active
                and QMessageBox.question(
                    self,
                    "重新开始扫描",
                    (
                        "发现未完成的扫描断点。重新开始会丢弃该断点，"
                        "继续处理则会从断点恢复。是否继续重新开始？"
                    ),
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
            if not self._delete_removal_checkpoint(checkpoint):
                return
        self._active_removal_checkpoint = checkpoint
        self._discard_removal_checkpoint_after_scan = False
        self._removal_interrupt_pending = False
        self._removal_scan_result_ready = False
        self._pending_removal_auto_export = None
        if self._removal_batch.active:
            self._removal_batch_current_error = ""
            self._removal_batch_current_outcome = ""
        try:
            sample_interval = float(
                self.settings.value("removal_sample_interval", 0.35)
            )
        except (TypeError, ValueError):
            sample_interval = 0.35
        try:
            ocr_fallback_interval = float(
                self.settings.value("removal_ocr_fallback_interval", 1.4)
            )
        except (TypeError, ValueError):
            ocr_fallback_interval = 1.4
        before_candidate_count, after_candidate_count = (
            self._reference_candidate_counts()
        )
        ocr_thresholds = self._removal_ocr_thresholds()
        ocr_exclusions = self._removal_ocr_exclusions()
        (
            repair_preview_enabled,
            mask_preview_enabled,
            repair_preview_interval_seconds,
        ) = (
            self.removal_page.preview_options()
        )
        (
            recognition_enabled,
            image_changes_enabled,
            key_difference_blocks_enabled,
        ) = self.removal_page.scan_display_options()
        task = TextRemovalScanTask(
            video_path,
            segments,
            str(checkpoint),
            self.hardware_acceleration.isChecked(),
            str(self.settings.value("ocr_recognition_model_path", "")),
            sample_interval=sample_interval,
            parent=self,
            repair_expansion_pixels=self._repair_expansion_pixels(),
            ocr_fallback_interval=ocr_fallback_interval,
            before_candidate_count=before_candidate_count,
            after_candidate_count=after_candidate_count,
            similarity_settings=self._image_similarity_settings(),
            ocr_min_contrast=ocr_thresholds[0],
            ocr_min_confidence_percent=ocr_thresholds[1],
            ocr_min_text_height_px=ocr_thresholds[2],
            ocr_box_expansion_percent=float(
                self.settings.value(
                    "removal_ocr_box_expansion_percent",
                    DEFAULT_OCR_BOX_EXPANSION_PERCENT,
                )
            ),
            ocr_foreground_difference=normalize_ocr_foreground_difference(
                self.settings.value(
                    "removal_ocr_foreground_difference",
                    DEFAULT_OCR_FOREGROUND_DIFFERENCE,
                )
            ),
            ocr_foreground_cluster_radius=(
                normalize_ocr_foreground_cluster_radius(
                    self.settings.value(
                        "removal_ocr_foreground_cluster_radius",
                        DEFAULT_OCR_FOREGROUND_CLUSTER_RADIUS,
                    )
                )
            ),
            ocr_mask_growth_adjacent_difference=(
                normalize_ocr_mask_growth_difference(
                    self.settings.value(
                        "removal_ocr_mask_growth_adjacent_difference",
                        DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
                    ),
                    DEFAULT_OCR_MASK_GROWTH_ADJACENT_DIFFERENCE,
                )
            ),
            ocr_mask_growth_text_difference=(
                normalize_ocr_mask_growth_difference(
                    self.settings.value(
                        "removal_ocr_mask_growth_text_difference",
                        DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
                    ),
                    DEFAULT_OCR_MASK_GROWTH_TEXT_DIFFERENCE,
                )
            ),
            exclude_arabic_digits=ocr_exclusions[0],
            exclude_single_character=ocr_exclusions[1],
            excluded_strings=ocr_exclusions[2],
            repair_preview_enabled=repair_preview_enabled,
            mask_preview_enabled=mask_preview_enabled,
            repair_preview_interval_seconds=repair_preview_interval_seconds,
            recognition_results_visible=recognition_enabled,
            image_changes_visible=image_changes_enabled,
            key_difference_blocks_visible=key_difference_blocks_enabled,
            start_time=start_time,
        )
        task.progress.connect(self.progress.setValue)
        task.status.connect(self._removal_task_status)
        task.preview_frame.connect(self._removal_scan_preview)
        task.succeeded.connect(self._removal_scan_succeeded)
        task.failed.connect(self._removal_scan_failed)
        task.cancelled.connect(
            lambda task=task: self._removal_scan_cancelled(task)
        )
        task.finished.connect(lambda: self._finish_removal_scan(task))
        self._active_removal_scan = task
        self._tasks.append(task)
        self.removal_page.set_processing(True, supports_interrupt=True)
        self.progress.setValue(0)
        self.progress.setFormat(
            (
                f"批量扫描 {self._removal_batch.completed_count + 1}/"
                f"{self._removal_batch.total_count} %p%"
            )
            if self._removal_batch.active
            else "文字扫描 %p%"
        )
        self._removal_task_status(
            "正在校验扫描断点…"
            if start_time is None and checkpoint.is_file()
            else (
                f"正在从 {self._format_time(start_time)} 开始扫描…"
                if start_time is not None and start_time > 0
                else "正在扫描视频中的文字…"
            )
        )
        self._update_workspace_toolbar()
        self.player.pause()
        task.start()

    def _removal_scan_preview(
        self,
        original: QImage,
        detections: list[OverlayBox],
        repaired: QImage | None,
        timestamp: float,
        ocr_diagnostics: list[dict],
        trigger_components,
    ) -> None:
        self.current_image = original.copy()
        self.video_width, self.video_height = original.width(), original.height()
        self.removal_page.set_scan_preview(
            original,
            detections,
            repaired,
            timestamp,
            ocr_diagnostics,
            trigger_components,
        )

    def _removal_scan_succeeded(
        self,
        segments: list[TranslationSegment],
        width: int,
        height: int,
        reference_cache: dict[str, list],
    ) -> None:
        if self._discard_removal_checkpoint_after_scan:
            return
        self._removal_scan_result_ready = True
        scan_task = self._active_removal_scan
        source_path = (
            scan_task.video_path
            if scan_task is not None
            else self._workspace_video_paths.get("removal", "")
        )
        self._pending_removal_auto_export = (
            source_path,
            deepcopy(segments),
        )
        self.removal_page.set_processing(
            True,
            supports_interrupt=False,
        )
        self.removal_page.set_cancel_pending(True)
        self.video_width, self.video_height = width, height
        self._removal_reference_cache = {
            overlay_id: list(found)
            for overlay_id, found in reference_cache.items()
        }
        self.removal_page.set_scan_result(segments)
        self._update_workspace_toolbar()

    def _removal_scan_failed(self, message: str) -> None:
        if self._discard_removal_checkpoint_after_scan:
            return
        if self._removal_batch.active:
            self._removal_batch_current_error = (
                message.split("Traceback")[0].strip()
                or "文字扫描失败。"
            )
            self.statusBar().showMessage(
                f"当前视频扫描失败，将继续处理队列："
                f"{self._removal_batch_current_error[:180]}",
                8000,
            )
            return
        self.statusBar().showMessage("文本识别去除处理失败。", 5000)
        QMessageBox.critical(
            self,
            "文本识别去除失败",
            message.split("Traceback")[0].strip(),
        )

    def _removal_scan_cancelled(self, task: TextRemovalScanTask) -> None:
        if self._active_removal_scan is not task:
            return
        if self._discard_removal_checkpoint_after_scan:
            self.statusBar().showMessage(
                "扫描已停止，正在清理断点…"
                if not self._removal_batch.active
                else "当前视频已停止，正在清理断点…"
            )
            return
        if self._removal_batch.active:
            self.statusBar().showMessage(
                "当前视频已中断，批量队列将保留在此位置。",
                8000,
            )
            return
        self.statusBar().showMessage(
            "扫描已中断，进度已保存；点击“继续处理”可接着运行。",
            8000,
        )

    def _finish_removal_scan(self, task: TextRemovalScanTask) -> None:
        checkpoint = (
            self._active_removal_checkpoint
            or self._removal_checkpoint_path(
                self._workspace_video_paths.get("removal", "")
            )
        )
        discard_checkpoint = self._discard_removal_checkpoint_after_scan
        pending_auto_export = (
            None
            if discard_checkpoint
            else self._pending_removal_auto_export
        )
        checkpoint_removed = True
        if discard_checkpoint and checkpoint is not None:
            checkpoint_removed = self._delete_removal_checkpoint(checkpoint)
        if self._active_removal_scan is task:
            self._active_removal_scan = None
        self._active_removal_checkpoint = None
        self._removal_interrupt_pending = False
        self._discard_removal_checkpoint_after_scan = False
        self._removal_scan_result_ready = False
        self._pending_removal_auto_export = None
        resumable = bool(checkpoint and checkpoint.is_file())
        self.removal_page.set_processing(False, resumable=resumable)
        if discard_checkpoint:
            self._removal_reference_cache.clear()
            self.statusBar().showMessage(
                "已彻底取消，本次未完成进度已丢弃。"
                if checkpoint_removed
                else "处理已停止，但断点暂未删除；请检查文件权限后重试。",
                6000 if checkpoint_removed else 8000,
            )
            self.progress.setValue(0)
            if self.current_image is not None:
                self.removal_page.set_frame(
                    self.current_image,
                    self._current_time(),
                )
        self._forget_task(task)
        self._update_workspace_toolbar()
        if self._removal_batch.active:
            if self._removal_batch.cancel_requested:
                self._finish_removal_batch_cancel()
                return
            if self._removal_batch_pause_requested:
                self._removal_batch_pause_requested = False
                self._removal_batch.pause()
                resumable = bool(checkpoint and checkpoint.is_file())
                self.removal_page.set_processing(
                    False,
                    resumable=resumable,
                )
                self._sync_removal_batch_page()
                self.statusBar().showMessage(
                    "批量队列已暂停；当前视频断点已保存，可继续处理。",
                    8000,
                )
                return
            if self._removal_batch_current_error:
                self._complete_removal_batch_current(
                    "failed",
                    self._removal_batch_current_error,
                )
                return
        if pending_auto_export is not None:
            source_path, segments = pending_auto_export
            current_source = self._workspace_video_paths.get("removal", "")
            if (
                current_source
                and Path(source_path).resolve()
                == Path(current_source).resolve()
            ):
                self._export_removal_results(
                    segments,
                    automatic=True,
                )
            else:
                if self._removal_batch.active:
                    self._complete_removal_batch_current(
                        "failed",
                        "扫描完成时当前视频与队列项目不一致。",
                    )
                else:
                    self.statusBar().showMessage(
                        "扫描完成，但当前视频已切换，未启动自动导出。",
                        8000,
                    )
        elif (
            self._removal_batch.active
            and not self._removal_batch.cancel_requested
        ):
            self._complete_removal_batch_current(
                "failed",
                "扫描任务结束，但没有生成识别结果。",
            )

    def _interrupt_or_resume_removal_scan(self) -> None:
        batch = self._removal_batch
        if batch.paused:
            self._start_removal_batch(resume=True)
            return

        if batch.active and batch.current_path:
            task = self._active_removal_scan
            if task is not None and task.isRunning():
                if self._removal_scan_result_ready:
                    return
                if self._removal_interrupt_pending:
                    return
                self._removal_batch_pause_requested = True
                self._removal_interrupt_pending = True
                self.removal_page.set_interrupt_pending(True)
                task.requestInterruption()
                self.statusBar().showMessage(
                    "正在中断当前视频并保存断点；队列会暂停在此视频。"
                )
                return
            if self._active_removal_export and self._active_removal_export.isRunning():
                return
            batch.pause()
            self._sync_removal_batch_page()
            self.removal_page.set_processing(False, resumable=True)
            self.statusBar().showMessage("批量处理已暂停。", 6000)
            return

        task = self._active_removal_scan
        checkpoint = self._removal_checkpoint_path(
            self._workspace_video_paths.get("removal", "")
        )
        if (
            task is not None
            and task.isRunning()
            and not self._removal_scan_result_ready
        ):
            if self._removal_interrupt_pending:
                return
            self._removal_interrupt_pending = True
            self.removal_page.set_interrupt_pending(True)
            task.requestInterruption()
            self.statusBar().showMessage(
                "正在完成当前识别步骤并保存断点…"
            )
            return
        if self._active_removal_export and self._active_removal_export.isRunning():
            return
        if checkpoint is None or not checkpoint.is_file():
            self.removal_page.set_processing(False, resumable=False)
            return
        self._start_removal_scan(deepcopy(self.removal_page.segments))

    def _cancel_removal_operation(self) -> None:
        batch = self._removal_batch
        if batch.active or batch.paused:
            batch.request_cancel()
            if self._active_removal_scan and self._active_removal_scan.isRunning():
                self._discard_removal_checkpoint_after_scan = True
                self._removal_batch_pause_requested = False
                self.removal_page.set_cancel_pending(True)
                self.removal_page.set_interrupt_pending(True)
                self._active_removal_scan.requestInterruption()
                self.statusBar().showMessage(
                    "正在取消整批处理；当前识别步骤结束后会清理断点。"
                )
                return
            if self._active_removal_export and self._active_removal_export.isRunning():
                self._discard_removal_export_after_task = True
                self.removal_page.set_cancel_pending(True)
                self._active_removal_export.cancel()
                self.statusBar().showMessage(
                    "正在取消整批处理并清理当前未完成导出…"
                )
                return
            checkpoint = self._removal_checkpoint_path(batch.current_path)
            if checkpoint is not None:
                self._delete_removal_checkpoint(checkpoint)
            self._finish_removal_batch_cancel()
            return

        if (
            self._active_removal_scan
            and self._active_removal_scan.isRunning()
            and self._removal_scan_result_ready
        ):
            return
        if self._active_removal_scan and self._active_removal_scan.isRunning():
            self._discard_removal_checkpoint_after_scan = True
            self.removal_page.set_cancel_pending(True)
            self.removal_page.set_interrupt_pending(True)
            self._active_removal_scan.requestInterruption()
            self.statusBar().showMessage(
                "正在彻底取消；当前识别步骤结束后会删除断点…"
            )
        elif self._active_removal_export and self._active_removal_export.isRunning():
            self._discard_removal_export_after_task = True
            self.removal_page.set_cancel_pending(True)
            self._active_removal_export.cancel()
            self.statusBar().showMessage(
                "正在取消导出并清理未完成文件…"
            )
        else:
            checkpoint = self._removal_checkpoint_path(
                self._workspace_video_paths.get("removal", "")
            )
            checkpoint_removed = (
                True
                if checkpoint is None
                else self._delete_removal_checkpoint(checkpoint)
            )
            self._removal_reference_cache.clear()
            self.removal_page.set_processing(
                False,
                resumable=bool(
                    not checkpoint_removed
                    and checkpoint is not None
                    and checkpoint.is_file()
                ),
            )
            self.statusBar().showMessage(
                "已彻底取消，本次未完成进度已丢弃。"
                if checkpoint_removed
                else "断点暂未删除；请检查文件权限后重试。",
                6000 if checkpoint_removed else 8000,
            )
            self.progress.setValue(0)
            if self.current_image is not None:
                self.removal_page.set_frame(
                    self.current_image,
                    self._current_time(),
                )

    def _export_removal_results(
        self,
        segments: list[TranslationSegment],
        automatic: bool = False,
    ) -> None:
        batch_auto = automatic and self._removal_batch.active
        video_path = self._workspace_video_paths.get("removal", "")
        if not video_path or not Path(video_path).is_file():
            if batch_auto:
                self._complete_removal_batch_current(
                    "failed",
                    "当前队列视频不存在。",
                )
            else:
                QMessageBox.information(self, "尚未导入视频", "请先导入视频。")
            return
        if self._active_removal_export and self._active_removal_export.isRunning():
            return
        if self._active_removal_scan and self._active_removal_scan.isRunning():
            return
        if self.duration_seconds <= 0:
            if batch_auto:
                self._complete_removal_batch_current(
                    "failed",
                    "视频时长尚未加载，无法导出。",
                )
            else:
                QMessageBox.information(
                    self,
                    "视频尚未准备好",
                    "请等待视频信息加载。",
                )
            return
        if automatic:
            if not any(segment.overlays for segment in segments):
                self.statusBar().showMessage(
                    "扫描完成，没有需要去除的文字框，跳过视频导出。",
                    8000,
                )
                if batch_auto:
                    self._complete_removal_batch_current("skipped")
                return
            output = str(next_processed_export_path(video_path))
        else:
            initial_filter = next(iter(EXPORT_FORMAT_FILTERS))
            initial_dir = self._dialog_start_directory("export", video_path)
            initial_name = Path(video_path).stem + "_clean.mp4"
            output, selected_filter = QFileDialog.getSaveFileName(
                self,
                "导出去字视频",
                str(Path(initial_dir) / initial_name),
                ";;".join(EXPORT_FORMAT_FILTERS),
                initial_filter,
                QFileDialog.Option.DontConfirmOverwrite,
            )
            if not output:
                return
            output, _extension = _normalize_export_path(
                output,
                selected_filter,
            )
        ass_path = str(Path(output).with_name(Path(output).stem + "_original.ass"))
        resolved_source = Path(video_path).resolve()
        resolved_output = Path(output).resolve()
        resolved_ass = Path(ass_path).resolve()
        if resolved_output == resolved_source or resolved_ass in {
            resolved_source,
            resolved_output,
        }:
            if batch_auto:
                self._complete_removal_batch_current(
                    "failed",
                    "导出路径与源视频冲突。",
                )
            else:
                QMessageBox.warning(
                    self,
                    "导出位置无效",
                    "导出文件不能覆盖输入视频，也不能让视频与 ASS 使用同一路径。",
                )
            return
        if not automatic and not _confirm_export_overwrite(
            self,
            [output, ass_path],
        ):
            return
        try:
            ass_text = build_removal_ass(
                segments,
                self.video_width,
                self.video_height,
            )
            Path(ass_path).write_text(ass_text, encoding="utf-8")
        except Exception as exc:
            try:
                Path(ass_path).unlink(missing_ok=True)
            except OSError:
                pass
            if batch_auto:
                self._complete_removal_batch_current(
                    "failed",
                    f"ASS 导出失败：{exc}",
                )
            else:
                QMessageBox.critical(self, "ASS 导出失败", str(exc))
            return

        ffmpeg = str(self.settings.value("ffmpeg_path", "")).strip() or find_ffmpeg()
        task = ExportTask(
            ffmpeg,
            video_path,
            output,
            self.video_width,
            self.video_height,
            self.duration_seconds,
            segments,
            self,
            str(self.settings.value("font_family", "Microsoft YaHei UI")),
            self.hardware_acceleration.isChecked(),
            normalize_repair_algorithm(
                str(
                    self.settings.value(
                        "background_repair_mode",
                        SCENE_FRAME_REPAIR,
                    )
                ),
                SCENE_FRAME_REPAIR,
            ),
            resolve_repair_options(
                str(self.settings.value("text_processing_mode", WORD_BLOCK_MODE)),
                str(
                    self.settings.value(
                        "background_repair_mode",
                        SCENE_FRAME_REPAIR,
                    )
                ),
                str(self.settings.value("removal_mask_mode", RECTANGLE_MASK)),
                SCENE_FRAME_REPAIR,
            )[1],
            repair_expansion_pixels=self._repair_expansion_pixels(),
            precomputed_references=self._removal_reference_cache,
            before_candidate_count=self._reference_candidate_counts()[0],
            after_candidate_count=self._reference_candidate_counts()[1],
            similarity_settings=self._image_similarity_settings(),
        )
        task.progress.connect(self.progress.setValue)
        task.status.connect(self._removal_task_status)
        task.succeeded.connect(
            lambda path: self._removal_export_succeeded(
                task,
                path,
                ass_path,
            )
        )
        task.failed.connect(
            lambda message: self._removal_export_failed(task, message)
        )
        task.cancelled.connect(
            lambda: self.statusBar().showMessage(
                "去字视频导出已取消。", 5000
            )
        )
        task.finished.connect(lambda: self._finish_removal_export(task))
        self._active_removal_export = task
        self._active_removal_export_paths = (
            Path(output),
            Path(ass_path),
        )
        self._discard_removal_export_after_task = False
        self._active_removal_export_automatic = automatic
        self._tasks.append(task)
        self.removal_page.set_processing(
            True,
            supports_interrupt=False,
        )
        self.progress.setValue(0)
        self.progress.setFormat("邻帧搜索与视频导出 %p%")
        self.statusBar().showMessage(
            "正在自动导出去字视频…"
            if automatic
            else "正在导出去字视频…"
        )
        self._update_workspace_toolbar()
        task.start()

    def _removal_export_succeeded(
        self,
        task: ExportTask,
        path: str,
        ass_path: str,
    ) -> None:
        if (
            self._active_removal_export is task
            and self._discard_removal_export_after_task
        ):
            return
        if (
            self._active_removal_export is task
            and self._active_removal_export_automatic
        ):
            if self._removal_batch.active:
                self._removal_batch_current_outcome = "exported"
            self.progress.setValue(100)
            self.statusBar().showMessage(
                f"自动导出完成：{path}（原文 ASS：{ass_path}）",
                10000,
            )
            return
        self._workspace_export_succeeded(
            path,
            f"去字视频与原文 ASS 已导出：\n{ass_path}",
        )

    def _removal_export_failed(self, task: ExportTask, message: str) -> None:
        if (
            self._active_removal_export is task
            and self._discard_removal_export_after_task
        ):
            return
        if (
            self._active_removal_export is task
            and self._active_removal_export_automatic
            and self._removal_batch.active
        ):
            self._removal_batch_current_error = (
                message.split("Traceback")[0].strip()
                or "视频导出失败。"
            )
            self.statusBar().showMessage(
                f"当前视频导出失败，将继续处理队列："
                f"{self._removal_batch_current_error[:180]}",
                8000,
            )
            return
        self._workspace_task_failed(message)

    def _finish_removal_export(self, task: ExportTask) -> None:
        batch_auto = (
            self._active_removal_export is task
            and self._active_removal_export_automatic
            and self._removal_batch.active
        )
        discard_export = (
            self._active_removal_export is task
            and self._discard_removal_export_after_task
        )
        batch_cancelled = bool(
            batch_auto and self._removal_batch.cancel_requested
        )
        cleanup_succeeded = True
        cleanup_incomplete = bool(
            batch_auto
            and (
                discard_export
                or bool(self._removal_batch_current_error)
            )
        )
        if (
            (discard_export or cleanup_incomplete)
            and self._active_removal_export_paths is not None
        ):
            for path in self._active_removal_export_paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    cleanup_succeeded = False
        if self._active_removal_export is task:
            self._active_removal_export = None
        self._active_removal_export_paths = None
        self._discard_removal_export_after_task = False
        self._active_removal_export_automatic = False
        checkpoint = self._removal_checkpoint_path(
            self._workspace_video_paths.get("removal", "")
        )
        self.removal_page.set_processing(
            False,
            resumable=bool(checkpoint and checkpoint.is_file()),
        )
        if discard_export:
            if cleanup_succeeded:
                self.statusBar().showMessage(
                    "去字视频导出已取消，未完成文件已删除。", 6000
                )
            else:
                self.statusBar().showMessage(
                    "取消完成，但有未完成文件仍被占用，未能删除。", 8000
                )
        self._forget_task(task)
        self._update_workspace_toolbar()
        if batch_cancelled:
            checkpoint = self._removal_checkpoint_path(
                self._removal_batch.current_path
            )
            if checkpoint is not None:
                self._delete_removal_checkpoint(checkpoint)
            self._finish_removal_batch_cancel()
            return
        if batch_auto:
            if self._removal_batch_current_error:
                self._complete_removal_batch_current(
                    "failed",
                    self._removal_batch_current_error,
                )
            elif self._removal_batch_current_outcome == "exported":
                self._complete_removal_batch_current("exported")
            else:
                self._complete_removal_batch_current(
                    "failed",
                    "导出任务结束，但未收到成功结果。",
                )

    def _export_merged_video(
        self,
        document: SubtitleDocument,
        mode: str,
    ) -> None:
        video_path = self._workspace_video_paths.get("merge", "")
        if not video_path or not Path(video_path).is_file():
            QMessageBox.information(self, "尚未导入视频", "请先导入视频。")
            return
        if not document.cues:
            QMessageBox.information(self, "没有字幕", "请导入或添加至少一条字幕。")
            return
        if (
            not self.subtitle_page.global_font.count()
            or document.font_name != self.subtitle_page.global_font.currentText()
        ):
            QMessageBox.information(
                self,
                "字体尚未确认",
                "当前字幕字体未通过 FFmpeg 匹配检查，请从合并页可选字体中重新选择。",
            )
            return
        if self.duration_seconds <= 0 or self.current_image is None:
            QMessageBox.information(
                self,
                "视频尚未准备好",
                "请等待视频信息和预览画面加载后再导出。",
            )
            return
        if self._active_subtitle_export and self._active_subtitle_export.isRunning():
            return
        initial_dir = self._dialog_start_directory("export", video_path)
        initial_name = Path(video_path).stem + "_subtitled.mp4"
        output, selected_filter = QFileDialog.getSaveFileName(
            self,
            "导出字幕合成视频",
            str(Path(initial_dir) / initial_name),
            ";;".join(EXPORT_FORMAT_FILTERS),
            next(iter(EXPORT_FORMAT_FILTERS)),
            QFileDialog.Option.DontConfirmOverwrite,
        )
        if not output:
            return
        output, _extension = _normalize_export_path(output, selected_filter)
        if Path(output).resolve() == Path(video_path).resolve():
            QMessageBox.warning(self, "导出位置无效", "不能覆盖输入视频。")
            return
        audio_path = self.subtitle_page.audio_path
        if audio_path and Path(output).resolve() == Path(audio_path).resolve():
            QMessageBox.warning(self, "导出位置无效", "不能覆盖已导入的音频。")
            return
        write_blocker = output_file_write_blocker(output)
        if write_blocker:
            self._workspace_task_failed(write_blocker)
            return
        if not _confirm_export_overwrite(self, [output]):
            return
        ass_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                prefix="mvt_subtitle_",
                suffix=".ass",
                delete=False,
                mode="w",
                encoding="utf-8",
                newline="\n",
            ) as ass_file:
                ass_file.write(document.to_ass(self.video_width, self.video_height))
                ass_path = ass_file.name
        except Exception as exc:
            QMessageBox.critical(self, "字幕准备失败", str(exc))
            return
        ffmpeg = str(self.settings.value("ffmpeg_path", "")).strip() or find_ffmpeg()
        task = SubtitleExportTask(
            ffmpeg,
            video_path,
            ass_path,
            output,
            mode,
            self,
            audio_path=self.subtitle_page.audio_path,
            mute_original_audio=self.subtitle_page.mute_source_audio,
            repair_overlays=list(
                self.subtitle_page.manual_repair_overlays
            ),
        )
        task.progress.connect(self.progress.setValue)
        task.status.connect(self.statusBar().showMessage)
        task.succeeded.connect(
            lambda path: self._workspace_export_succeeded(
                path,
                "字幕合成视频已导出。",
            )
        )
        task.failed.connect(self._workspace_task_failed)
        task.cancelled.connect(
            lambda: self.statusBar().showMessage("字幕视频导出已取消。", 5000)
        )
        task.finished.connect(lambda: self._finish_subtitle_export(task, ass_path))
        self._active_subtitle_export = task
        self._tasks.append(task)
        self.progress.setValue(0)
        self.statusBar().showMessage("正在导出字幕合成视频…")
        self._update_workspace_toolbar()
        task.start()

    def _finish_subtitle_export(
        self,
        task: SubtitleExportTask,
        ass_path: str,
    ) -> None:
        Path(ass_path).unlink(missing_ok=True)
        if self._active_subtitle_export is task:
            self._active_subtitle_export = None
        self._forget_task(task)

    def _workspace_export_succeeded(self, path: str, message: str) -> None:
        self.progress.setValue(100)
        self.statusBar().showMessage(f"导出完成：{path}", 8000)
        QMessageBox.information(self, "导出完成", f"{message}\n{path}")

    def _workspace_task_failed(self, message: str) -> None:
        detail = message.split("Traceback")[0].strip()
        output_blocked = is_output_file_write_blocked(message)
        if output_blocked:
            self.statusBar().showMessage(
                "导出目标无法写入，可能仍在播放或被其他程序占用。",
                8000,
            )
            title = "目标视频无法写入"
            text = (
                "无法写入导出目标文件。它可能仍在播放或被其他程序占用，"
                "也可能没有写入权限。"
            )
            informative_text = (
                "请关闭正在播放该文件的播放器后重试，"
                "或选择新的导出文件名。"
            )
            icon = QMessageBox.Icon.Warning
        else:
            self.statusBar().showMessage("工作区任务失败。", 5000)
            title = "处理失败"
            text = detail or "操作失败，请重试。"
            informative_text = ""
            icon = QMessageBox.Icon.Critical

        dialog = QMessageBox(self)
        dialog.setIcon(icon)
        dialog.setWindowTitle(title)
        dialog.setText(text)
        if informative_text:
            dialog.setInformativeText(informative_text)
        if output_blocked and detail:
            dialog.setDetailedText(detail)
        dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
        dialog.setStyleSheet(
            """
            QMessageBox {
                background-color: #151b24;
                color: #e7edf5;
            }
            QMessageBox QLabel {
                background: transparent;
                color: #e7edf5;
            }
            QMessageBox QTextEdit {
                background: #0f151d;
                color: #d7e0ec;
                border: 1px solid #354154;
            }
            QMessageBox QPushButton {
                background: #202936;
                color: #e5edf7;
                border: 1px solid #526174;
                border-radius: 6px;
                padding: 6px 16px;
                min-width: 72px;
            }
            QMessageBox QPushButton:hover {
                background: #2a3544;
                border-color: #45c9b6;
            }
            """
        )
        dialog.exec()

    def _load_video(
        self,
        path: str,
        reset_project: bool = True,
        *,
        format_checked: bool = False,
    ) -> None:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage(
                "请等待当前翻译和参考帧搜索完成后再切换视频。",
                4000,
            )
            return
        video = Path(path)
        if not video.is_file():
            QMessageBox.warning(self, "找不到视频", f"文件不存在：\n{path}")
            return
        if not self._switch_player_source(
            str(video.resolve()),
            format_checked=format_checked,
        ):
            return
        self._workspace_video_paths["manual"] = str(video.resolve())
        self._repair_reference_cache.clear()
        self._completed_neighbor_reference_searches.clear()
        self._overlay_preview_frames.clear()
        self._start_after_translation_task = False
        if reset_project:
            self._clear_undo_history()
            self.project = Project(video_path=str(video))
            self.project_file = ""
            self._project_dirty = False
            self._saved_project_fingerprint = self._project_fingerprint(
                self.project
            )
            self.active_segment = None
        else:
            self.project.video_path = str(video)
        self.current_image = None
        self.duration_seconds = 0
        self.timeline.set_video_path(str(video.resolve()))
        self.timeline.set_state(0.0, 0.0, self.project.segments)
        self.setWindowTitle(f"{video.name} · Video Trans")
        self._update_translation_controls()
        self._refresh_views()
        self.statusBar().showMessage(f"已打开：{video}")

    def open_video(self) -> None:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage(
                "请等待当前翻译和参考帧搜索完成后再切换视频。",
                4000,
            )
            return
        initial_dir = self._dialog_start_directory(
            "video", self.project.video_path
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频",
            initial_dir,
            "视频文件 (*.mp4 *.mkv *.mov *.avi *.webm);;所有文件 (*.*)",
        )
        if path:
            self._remember_dialog_directory("video", path)
            self._load_video(path)

    def _dialog_start_directory(self, key: str, fallback_path: str = "") -> str:
        saved = str(self.settings.value(f"last_dirs/{key}", "")).strip()
        if saved and Path(saved).is_dir():
            return saved
        if fallback_path:
            fallback = Path(fallback_path)
            folder = fallback if fallback.is_dir() else fallback.parent
            if folder.is_dir():
                return str(folder)
        return ""

    def _remember_dialog_directory(self, key: str, selected_path: str) -> None:
        selected = Path(selected_path)
        folder = selected if selected.is_dir() else selected.parent
        if folder.is_dir():
            self.settings.setValue(f"last_dirs/{key}", str(folder))

    def _auto_save_draft_toggled(self, enabled: bool) -> None:
        self.settings.setValue("auto_save_draft", enabled)
        if enabled:
            self._auto_save_draft()

    def _auto_save_interval_ms(self) -> int:
        try:
            minutes = int(
                self.settings.value("auto_save_interval_minutes", 1)
            )
        except (TypeError, ValueError):
            minutes = 1
        minutes = max(1, min(60, minutes))
        return minutes * 60_000

    def _repair_expansion_pixels(self) -> int:
        return normalize_repair_expansion_pixels(
            self.settings.value(
                "repair_expansion_pixels",
                DEFAULT_REPAIR_EXPANSION_PIXELS,
            )
        )

    def _reference_candidate_counts(self) -> tuple[int, int]:
        return (
            normalize_reference_candidate_count(
                self.settings.value(
                    "before_reference_candidates",
                    DEFAULT_BEFORE_REFERENCE_CANDIDATES,
                ),
                DEFAULT_BEFORE_REFERENCE_CANDIDATES,
            ),
            normalize_reference_candidate_count(
                self.settings.value(
                    "after_reference_candidates",
                    DEFAULT_AFTER_REFERENCE_CANDIDATES,
                ),
                DEFAULT_AFTER_REFERENCE_CANDIDATES,
            ),
        )

    def _image_similarity_settings(self):
        return load_image_similarity_settings(self.settings)

    def _removal_ocr_thresholds(self) -> tuple[float, float, int]:
        return (
            normalize_ocr_min_contrast(
                self.settings.value(
                    "removal_ocr_min_contrast",
                    DEFAULT_OCR_MIN_CONTRAST,
                )
            ),
            load_ocr_min_confidence_percent(self.settings),
            normalize_ocr_min_text_height_px(
                self.settings.value(
                    "removal_ocr_min_text_height_px",
                    DEFAULT_OCR_MIN_TEXT_HEIGHT_PX,
                )
            ),
        )

    def _removal_ocr_exclusions(self) -> tuple[bool, bool, list[str]]:
        return (
            bool(
                self.settings.value(
                    "removal_ocr_exclude_arabic_digits",
                    True,
                )
            ),
            bool(
                self.settings.value(
                    "removal_ocr_exclude_single_character",
                    True,
                )
            ),
            normalize_ocr_excluded_strings(
                self.settings.value("removal_ocr_excluded_strings", [])
            ),
        )

    def _auto_draft_path(self) -> Path:
        video_path = Path(self.project.video_path).expanduser().resolve()
        identity = sha256(
            str(video_path).casefold().encode("utf-8")
        ).hexdigest()[:12]
        directory = app_data_dir() / "drafts"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{video_path.stem}-{identity}.mvtproj"

    @staticmethod
    def _project_fingerprint(project: Project) -> str:
        serialized = json.dumps(
            project.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256(serialized.encode("utf-8")).hexdigest()

    def _has_unsaved_project_changes(self) -> bool:
        return (
            self._project_fingerprint(self.project)
            != self._saved_project_fingerprint
        )

    def _auto_save_draft(self) -> None:
        if (
            not hasattr(self, "auto_save_draft_check")
            or not self.auto_save_draft_check.isChecked()
            or not self.project.video_path
            or not self._project_dirty
            or self._translation_busy
            or any(task.isRunning() for task in self._tasks)
        ):
            return
        self._sync_merge_workspace_draft()
        if not self._has_unsaved_project_changes():
            self._project_dirty = False
            return
        try:
            path = self._auto_draft_path()
            save_project(str(path), self.project)
            self._project_dirty = False
            self._saved_project_fingerprint = self._project_fingerprint(
                self.project
            )
            self.statusBar().showMessage(
                f"草稿已自动保存：{path}", 4000
            )
        except Exception as exc:
            self.statusBar().showMessage(
                f"自动保存草稿失败：{exc}", 6000
            )

    def _remove_auto_draft(self, preserve_path: str = "") -> None:
        if not self.project.video_path:
            return
        try:
            path = self._auto_draft_path()
            if preserve_path and path.resolve() == Path(preserve_path).resolve():
                return
            if path.is_file():
                path.unlink()
        except OSError:
            pass

    def _ocr_model_changed(self, index: int) -> None:
        model_path = self.ocr_model_combo.itemData(index)
        if model_path == "__choose_model__":
            previous_path = str(
                self.settings.value("ocr_recognition_model_path", "")
            ).strip()
            initial_dir = self._dialog_start_directory(
                "ocr_model",
                previous_path or "",
            )
            path, _ = QFileDialog.getOpenFileName(
                self,
                "选择兼容的 OCR 识别模型",
                initial_dir,
                "ONNX 模型 (*.onnx);;所有文件 (*.*)",
            )
            if not path:
                previous_index = self.ocr_model_combo.findData(previous_path)
                if previous_index < 0:
                    previous_index = 0
                self.ocr_model_combo.blockSignals(True)
                self.ocr_model_combo.setCurrentIndex(previous_index)
                self.ocr_model_combo.blockSignals(False)
                return
            self._remember_dialog_directory("ocr_model", path)
            model_path = path
            model_index = self.ocr_model_combo.findData(path)
            if model_index < 0:
                model_index = self.ocr_model_combo.count() - 1
                self.ocr_model_combo.insertItem(
                    model_index,
                    f"自定义：{Path(path).name}",
                    path,
                )
            self.ocr_model_combo.setCurrentIndex(model_index)
            return
        model_path = str(model_path or "")
        self.settings.setValue("ocr_recognition_model_path", model_path)

    def save_draft(self, force_dialog: bool = False) -> bool:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage(
                "请等待当前翻译和参考帧搜索完成后再保存草稿。",
                4000,
            )
            return False
        if not self.project.video_path:
            QMessageBox.information(self, "尚未打开视频", "请先打开视频再保存草稿。")
            return False
        path = "" if force_dialog else self.project_file
        if not path:
            suggested_path = (
                self.project_file
                or str(Path(self.project.video_path).with_suffix(".mvtproj"))
            )
            initial_dir = self._dialog_start_directory(
                "project", suggested_path
            )
            initial_path = Path(initial_dir) / Path(suggested_path).name
            path, _ = QFileDialog.getSaveFileName(
                self,
                "保存草稿",
                str(initial_path),
                "ManualVideoTrans 草稿 (*.mvtproj)",
            )
        if not path:
            return False
        try:
            self._sync_merge_workspace_draft()
            save_project(path, self.project)
            self.project_file = path
            self._project_dirty = False
            self._saved_project_fingerprint = self._project_fingerprint(
                self.project
            )
            self._remember_dialog_directory("project", path)
            self._remove_auto_draft(path)
            self.statusBar().showMessage(f"草稿已保存：{path}", 5000)
            return True
        except Exception as exc:
            QMessageBox.critical(self, "保存草稿失败", str(exc))
            return False

    def open_draft(self) -> None:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage(
                "请等待当前翻译和参考帧搜索完成后再切换草稿。",
                4000,
            )
            return
        initial_dir = self._dialog_start_directory("project", self.project_file)
        if not initial_dir:
            auto_drafts = app_data_dir() / "drafts"
            initial_dir = (
                str(auto_drafts)
                if auto_drafts.is_dir()
                else self._dialog_start_directory(
                    "project",
                    self.project.video_path,
                )
            )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开草稿",
            initial_dir,
            "ManualVideoTrans 草稿 (*.mvtproj)",
        )
        if not path:
            return
        self._remember_dialog_directory("project", path)
        try:
            project = load_project(path)
            saved_fingerprint = self._project_fingerprint(project)
            if not Path(project.video_path).is_file():
                video_dir = self._dialog_start_directory("video", path)
                video_path, _ = QFileDialog.getOpenFileName(
                    self,
                    "重新定位草稿关联视频",
                    video_dir,
                    "视频文件 (*.mp4 *.mkv *.mov *.avi *.webm);;所有文件 (*.*)",
                )
                if not video_path:
                    return
                self._remember_dialog_directory("video", video_path)
                project.video_path = video_path
            if not self._video_format_is_supported(project.video_path):
                QMessageBox.warning(
                    self,
                    "格式不符合",
                    "视频格式不符合当前播放器支持范围，未导入。",
                )
                return
            self._clear_undo_history()
            self.project = project
            self.project_file = path
            self._saved_project_fingerprint = saved_fingerprint
            self._project_dirty = self._has_unsaved_project_changes()
            self.active_segment = next(
                (segment for segment in reversed(project.segments) if segment.end is None),
                None,
            )
            self._update_translation_controls()
            self._load_video(
                project.video_path,
                reset_project=False,
                format_checked=True,
            )
            self._restore_merge_workspace_draft()
            self._project_dirty = self._has_unsaved_project_changes()
            self._refresh_views()
        except Exception as exc:
            QMessageBox.critical(self, "无法打开草稿", str(exc))

    def toggle_play(self) -> None:
        video_path = {
            "manual": self.project.video_path,
            "removal": self._workspace_video_paths.get("removal", ""),
            "merge": self._workspace_video_paths.get("merge", ""),
        }.get(self.current_workspace, "")
        if not video_path:
            if self.current_workspace == "manual":
                self.open_video()
                video_path = self.project.video_path
            elif self.current_workspace in {"removal", "merge"}:
                self._open_workspace_video(self.current_workspace)
                video_path = self._workspace_video_paths.get(
                    self.current_workspace,
                    "",
                )
            if not video_path:
                return
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.play_button.setText("▶ 播放")
        else:
            self.player.play()
            self.play_button.setText("⏸ 暂停")

    def _seek_seconds(self, seconds: float) -> None:
        if (
            self.current_workspace == "removal"
            and self._active_removal_scan
            and self._active_removal_scan.isRunning()
        ):
            return
        position_ms = round(seconds * 1000)
        self.player.setPosition(position_ms)
        if self.current_workspace == "merge":
            self._sync_merge_audio_preview(position_ms, force=True)

    def _queue_seek_seconds(self, seconds: float) -> None:
        position = round(seconds * 1000)
        if not self._seek_timer.isActive():
            self._queued_seek_ms = None
            self.player.setPosition(position)
            if self.current_workspace == "merge":
                self._sync_merge_audio_preview(position, force=True)
            self._seek_timer.start()
        else:
            self._queued_seek_ms = position

    def _apply_pending_seek(self) -> None:
        if self._queued_seek_ms is None:
            return
        position = self._queued_seek_ms
        self._queued_seek_ms = None
        self.player.setPosition(position)
        if self.current_workspace == "merge":
            self._sync_merge_audio_preview(position, force=True)

    def _finish_seek_seconds(self, seconds: float) -> None:
        self._seek_timer.stop()
        self._queued_seek_ms = None
        position_ms = round(seconds * 1000)
        self.player.setPosition(position_ms)
        if self.current_workspace == "merge":
            self._sync_merge_audio_preview(position_ms, force=True)

    def _player_error(self, error, error_string: str) -> None:
        if error != QMediaPlayer.Error.NoError:
            self._awaiting_initial_frame = False
            self.audio_output.setMuted(False)
            self.statusBar().showMessage(f"视频播放错误：{error_string}")
            failed_batch_path = self._removal_batch.current_path
            if (
                self._removal_batch.active
                and failed_batch_path
                and not (
                    self._active_removal_scan
                    and self._active_removal_scan.isRunning()
                )
                and not (
                    self._active_removal_export
                    and self._active_removal_export.isRunning()
                )
            ):
                QTimer.singleShot(
                    0,
                    lambda path=failed_batch_path, message=error_string: (
                        self._complete_removal_batch_current(
                            "failed",
                            f"无法读取视频：{message}",
                        )
                        if (
                            self._removal_batch.active
                            and not self._removal_batch.cancel_requested
                            and self._removal_batch.current_path == path
                        )
                        else None
                    ),
                )

    def _ensure_active_segment(self) -> TranslationSegment:
        if self.active_segment is None:
            self.active_segment = TranslationSegment(start=self._current_time())
            self.project.segments.append(self.active_segment)
            self._update_translation_controls()
        return self.active_segment

    def _replace_overlapping_segments(self, replacement: TranslationSegment) -> None:
        if not replacement.overlays:
            return

        updated: list[TranslationSegment] = []
        for segment in self.project.segments:
            if segment is replacement:
                continue
            segment_end = (
                self.duration_seconds if segment.end is None else segment.end
            )
            if segment_end <= replacement.start or segment.start >= replacement.end:
                updated.append(segment)
                continue

            if segment.start < replacement.start:
                before = deepcopy(segment)
                before.end = replacement.start
                updated.append(before)
            if segment_end > replacement.end:
                after = deepcopy(segment)
                after.start = replacement.end
                after.end = segment_end
                updated.append(after)

        updated.append(replacement)
        self.project.segments = sorted(updated, key=lambda item: item.start)

    def _close_active_segment(self) -> bool:
        if self.active_segment is None:
            return False

        self._record_undo()
        segment = self.active_segment
        endpoint = self._current_time()
        start = min(segment.start, endpoint)
        end = max(segment.start, endpoint)
        if end == start:
            frame_duration = 1 / 25
            if end < self.duration_seconds:
                end = min(self.duration_seconds, end + frame_duration)
            else:
                start = max(0.0, start - frame_duration)
        segment.start = start
        segment.end = end
        self._replace_overlapping_segments(segment)
        self.active_segment = None
        for box in segment.overlays:
            repair_mode, _mask_mode = resolve_overlay_repair_options(
                box,
                segment,
                normalize_repair_algorithm(
                    str(self.fill_algorithm_combo.currentData()),
                    SCENE_FRAME_REPAIR,
                ),
                str(self.settings.value("removal_mask_mode", RECTANGLE_MASK)),
            )
            if repair_mode != SCENE_FRAME_REPAIR:
                continue
            reference_key = self._neighbor_reference_key(segment, box)
            before_key = (reference_key, "before")
            if before_key in self._pending_neighbor_reference_keys:
                continue
            if before_key not in self._completed_neighbor_reference_searches:
                self._queue_translation_reference_search(
                    segment,
                    [box],
                    phase="before",
                )
            elif not self._has_suitable_repair_reference(segment, box):
                self._queue_translation_reference_search(
                    segment,
                    [box],
                    phase="after",
                )
        self._update_translation_controls()
        return True

    def end_translation(self) -> None:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage(
                "请等待当前翻译和参考帧搜索完成。",
                4000,
            )
            return
        if not self._close_active_segment():
            self.statusBar().showMessage("当前没有进行中的翻译段。", 3000)
            return
        self._refresh_views()
        self.statusBar().showMessage("当前翻译段已结束。", 3000)

    def end_and_start(self) -> None:
        if self._can_queue_translation_after_ocr():
            self._close_active_segment()
            self._start_after_translation_task = True
            self._refresh_views()
            self._update_translation_controls()
            self.statusBar().showMessage(
                "当前段已结束，识别和参考帧搜索完成后会自动开始下一段。",
                5000,
            )
            return
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage(
                "请等待当前翻译和参考帧搜索完成。",
                4000,
            )
            return
        if self.active_segment is None:
            self.statusBar().showMessage("当前没有进行中的翻译段。", 3000)
            return
        self._start_after_translation_task = True
        self._close_active_segment()
        self._sync_manual_pipeline_busy()

    def _credentials(self) -> dict[str, str]:
        return {
            "baidu_app_id": self.settings.value("baidu_app_id", ""),
            "baidu_secret": self.settings.secret("baidu_secret")
            or get_secret("baidu_secret"),
            "aliyun_access_key_id": self.settings.value("aliyun_access_key_id", ""),
            "aliyun_access_key_secret": self.settings.secret(
                "aliyun_access_key_secret"
            )
            or get_secret("aliyun_access_key_secret"),
        }

    def _baidu_interval(self) -> float:
        try:
            return max(
                1.0,
                float(self.settings.value("baidu_interval", 1.05)),
            )
        except (TypeError, ValueError):
            return 1.05

    def _selected_repair_configuration(self) -> tuple[str, str, str]:
        processing_mode = str(self.removal_mask_combo.currentData())
        repair_mode = normalize_repair_algorithm(
            str(self.fill_algorithm_combo.currentData()),
            SCENE_FRAME_REPAIR,
        )
        selected_mask = str(
            self.settings.value("removal_mask_mode", RECTANGLE_MASK)
        )
        _, mask_mode = resolve_repair_options(
            processing_mode,
            repair_mode,
            selected_mask,
            SCENE_FRAME_REPAIR,
        )
        return processing_mode, repair_mode, mask_mode

    def start_translation(self) -> None:
        if (
            self._active_removal_scan
            and self._active_removal_scan.isRunning()
        ):
            self.statusBar().showMessage(
                "文字识别去除任务完全停止后才能开始手动翻译。",
                5000,
            )
            return
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage(
                "当前翻译及修复预览尚未全部完成，请稍候。",
                4000,
            )
            return
        if self.active_segment is not None:
            self.statusBar().showMessage("请先结束当前翻译段，再开始新的翻译段。", 3000)
            return
        if self.current_image is None or self.current_image.isNull():
            QMessageBox.information(self, "尚无画面", "请先打开视频并等待画面加载。")
            return
        if any(isinstance(task, OCRTranslateTask) and task.isRunning() for task in self._tasks):
            self.statusBar().showMessage("识别或翻译任务正在运行，请稍候。", 3000)
            return
        if any(isinstance(task, ExportTask) and task.isRunning() for task in self._tasks):
            self.statusBar().showMessage("视频导出期间不能开始新的翻译任务。", 3000)
            return
        created_segment = self.active_segment is None
        if created_segment:
            self._record_undo()
        segment = self._ensure_active_segment()
        repair_configuration = self._selected_repair_configuration()
        preview_image = self.current_image.copy()
        min_ocr_contrast, min_ocr_confidence, min_ocr_text_height = (
            self._removal_ocr_thresholds()
        )
        (
            exclude_ocr_digits,
            exclude_ocr_single_character,
            excluded_ocr_strings,
        ) = self._removal_ocr_exclusions()
        provider = str(self.settings.value("provider", "baidu"))
        credentials = {} if provider == "manual" else self._credentials()
        task = OCRTranslateTask(
            preview_image,
            self.project.exclusions,
            provider,
            credentials,
            self,
            baidu_interval=self._baidu_interval(),
            hardware_acceleration=self.hardware_acceleration.isChecked(),
            recognition_model_path=str(
                self.settings.value("ocr_recognition_model_path", "")
            ),
            min_ocr_contrast=min_ocr_contrast,
            min_ocr_confidence_percent=min_ocr_confidence,
            min_ocr_text_height_px=min_ocr_text_height,
            exclude_arabic_digits=exclude_ocr_digits,
            exclude_single_character=exclude_ocr_single_character,
            excluded_strings=excluded_ocr_strings,
        )
        self._set_translation_busy(True)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self.statusBar().showMessage("正在准备识别任务…")
        self.progress.show()
        task.progress.connect(self.statusBar().showMessage)
        task.progress_detail.connect(self._translation_progress)
        task.succeeded.connect(
            lambda overlays: self._ocr_finished(
                segment,
                overlays,
                provider,
                created_segment,
                repair_configuration,
                preview_image,
            )
        )
        task.failed.connect(self._task_failed)
        task.finished.connect(lambda: self._forget_task(task))
        self._tasks.append(task)
        self.action_buttons["start_translation"].setEnabled(False)
        self._ocr_task_pending_result = True
        try:
            task.start()
        except RuntimeError as exc:
            self._ocr_task_pending_result = False
            self.statusBar().showMessage(
                f"无法启动识别任务：{exc}",
                6000,
            )
            self._forget_task(task)
            return
        self._update_translation_controls()

    def _ocr_finished(
        self,
        segment: TranslationSegment,
        overlays: list[OverlayBox],
        provider: str,
        created_segment: bool = False,
        repair_configuration: tuple[str, str, str] | None = None,
        preview_image: QImage | None = None,
    ) -> None:
        self._ocr_result_processing = True
        self._update_translation_controls()
        try:
            self._apply_ocr_result(
                segment,
                overlays,
                provider,
                created_segment,
                repair_configuration,
                preview_image,
            )
        finally:
            self._ocr_result_processing = False
            self._ocr_task_pending_result = False
            self._sync_manual_pipeline_busy()

    def _apply_ocr_result(
        self,
        segment: TranslationSegment,
        overlays: list[OverlayBox],
        provider: str,
        created_segment: bool = False,
        repair_configuration: tuple[str, str, str] | None = None,
        preview_image: QImage | None = None,
    ) -> None:
        if provider == "manual":
            translated_overlays = []
            total = len(overlays)
            for index, overlay in enumerate(overlays, 1):
                self._translation_progress(
                    70 + round(index / max(1, total) * 30),
                    f"请录入第 {index}/{total} 条译文…",
                )
                dialog = OverlayDialog(
                    overlay.source_text,
                    "",
                    overlay.fill,
                    self,
                    global_font_family=str(
                        self.settings.value("font_family", "Microsoft YaHei UI")
                    ),
                )
                dialog.setWindowTitle("手动输入中文译文")
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    continue
                source = dialog.source.text().strip()
                translated = dialog.translated.text().strip()
                overlay.source_text = source
                overlay.translated_text = translated
                overlay.fill = (
                    dialog.fill.red(),
                    dialog.fill.green(),
                    dialog.fill.blue(),
                )
                overlay.font_family = dialog.selected_font_family
                if source and translated:
                    self.store.add_term(source, translated)
                translated_overlays.append(overlay)
            overlays = translated_overlays
            self._translation_progress(100, "手动译文录入完成。")
        selected_configuration = (
            repair_configuration or self._selected_repair_configuration()
        )
        for overlay in overlays:
            (
                overlay.text_processing_mode,
                overlay.repair_mode,
                overlay.removal_mask_mode,
            ) = selected_configuration
        if overlays:
            if not created_segment:
                self._record_undo()
            segment.overlays.extend(overlays)
            source_image = (
                preview_image
                if preview_image is not None
                else self.current_image
            )
            if source_image is not None and not source_image.isNull():
                captured_frame = source_image.copy()
                for overlay in overlays:
                    self._overlay_preview_frames[overlay.overlay_id] = captured_frame
            if segment.end is not None:
                self._replace_overlapping_segments(segment)
            self._queue_translation_reference_search(segment, overlays)
        self._refresh_views()
        if overlays:
            message = (
                "已完成手动译文录入"
                if provider == "manual"
                else "完成：识别并翻译"
            )
            self.statusBar().showMessage(
                f"{message} {len(overlays)} 个文本框。", 5000
            )
        else:
            self.statusBar().showMessage("当前帧未识别到可翻译的英文；可使用“手动覆盖”。", 6000)

    def _task_failed(self, message: str) -> None:
        self._ocr_result_processing = True
        self._update_translation_controls()
        try:
            self.statusBar().showMessage("识别/翻译失败，任务已中止。")
            QMessageBox.critical(
                self,
                "识别/翻译失败",
                message.split("Traceback")[0].strip(),
            )
        finally:
            self._ocr_result_processing = False
            self._ocr_task_pending_result = False
            self._sync_manual_pipeline_busy()

    def _forget_task(self, task) -> None:
        if task in self._tasks:
            self._tasks.remove(task)
        if getattr(self, "_merge_font_discovery_task", None) is task:
            self._merge_font_discovery_task = None
        self._update_translation_controls()
        if isinstance(
            task,
            (OCRTranslateTask, NeighborReferenceTask),
        ):
            self._sync_manual_pipeline_busy()

    def _set_canvas_mode(self, mode: str) -> None:
        if mode != "mouse" and (self.current_image is None or self.current_image.isNull()):
            QMessageBox.information(self, "尚无画面", "请先打开视频。")
            return
        self.source_canvas.set_mode(mode)
        labels = {
            "mouse": "鼠标已恢复普通模式。",
            "manual": "手动覆盖：在左侧画面按住鼠标左键拖出文本框。",
            "exclude": "忽略区域选择：拖出不参与 OCR 的画面区域。",
            "clear_region": "清除忽略选择：拖过需要取消排除的区域。",
        }
        self.statusBar().showMessage(labels[mode], 5000)

    def _box_created(self, mode: str, rect: tuple, fill: tuple) -> None:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage(
                "请等待当前翻译和参考帧搜索完成后再编辑画面。",
                4000,
            )
            return
        frame_bgr = _qimage_to_bgr(self.current_image)
        x0 = round(rect[0] * self.video_width)
        y0 = round(rect[1] * self.video_height)
        x1 = round((rect[0] + rect[2]) * self.video_width)
        y1 = round((rect[1] + rect[3]) * self.video_height)
        text_color, font_size = estimate_text_style(
            frame_bgr,
            x0,
            y0,
            x1,
            y1,
        )
        dialog = OverlayDialog(
            "",
            "",
            fill,
            self,
            global_font_family=str(
                self.settings.value("font_family", "Microsoft YaHei UI")
            ),
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        translated = dialog.translated.text().strip()
        source = dialog.source.text().strip()
        if source and translated:
            added = self.store.add_term(source, translated)
            self.statusBar().showMessage(
                "已将手动填写的原文和译文加入关键术语表。"
                if added
                else "该原文已存在于关键术语表，未重复添加。",
                5000,
            )
        self._record_undo()
        segment = self._ensure_active_segment()
        overlay = OverlayBox(
            x=rect[0],
            y=rect[1],
            width=rect[2],
            height=rect[3],
            source_text=source,
            translated_text=translated,
            fill=(dialog.fill.red(), dialog.fill.green(), dialog.fill.blue()),
            font_size=font_size,
            font_family=dialog.selected_font_family,
            text_color=text_color,
            manual_overlay=True,
        )
        (
            overlay.text_processing_mode,
            overlay.repair_mode,
            overlay.removal_mask_mode,
        ) = self._selected_repair_configuration()
        segment.overlays.append(overlay)
        self._overlay_preview_frames[overlay.overlay_id] = self.current_image.copy()
        self.project.exclusions.append(
            {
                "x": rect[0],
                "y": rect[1],
                "width": rect[2],
                "height": rect[3],
                "overlay_id": overlay.overlay_id,
            }
        )
        self._queue_translation_reference_search(segment, [overlay])
        self._set_canvas_mode("mouse")
        self._refresh_views()

    def _edit_overlay(self, overlay: OverlayBox) -> None:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage(
                "请等待当前翻译和参考帧搜索完成后再编辑文本框。",
                4000,
            )
            return
        dialog = OverlayDialog(
            overlay.source_text,
            overlay.translated_text,
            overlay.fill,
            self,
            font_family=overlay.font_family,
            global_font_family=str(
                self.settings.value("font_family", "Microsoft YaHei UI")
            ),
            allow_delete=True,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if dialog.deleted:
            self._record_undo()
            self._overlay_preview_frames.pop(overlay.overlay_id, None)
            self.project.exclusions = [
                item
                for item in self.project.exclusions
                if item.get("overlay_id") != overlay.overlay_id
            ]
            for segment in self.project.segments:
                segment.overlays = [
                    item
                    for item in segment.overlays
                    if item.overlay_id != overlay.overlay_id
                ]
            self._refresh_views()
            message = (
                "已删除手动覆盖框，并恢复该区域的 OCR 识别。"
                if overlay.manual_overlay
                else "已删除文本框；可使用撤销恢复。"
            )
            self.statusBar().showMessage(message, 4000)
            return
        source = dialog.source.text().strip()
        translated = dialog.translated.text().strip()
        previous = (
            overlay.source_text,
            overlay.translated_text,
            overlay.fill,
            overlay.font_family,
        )
        updated_fill = (dialog.fill.red(), dialog.fill.green(), dialog.fill.blue())
        updated_font_family = dialog.selected_font_family
        if previous != (source, translated, updated_fill, updated_font_family):
            self._record_undo()
        changed_translation = translated != overlay.translated_text
        if source and translated and changed_translation:
            added = self.store.add_term(source, translated)
            self.statusBar().showMessage(
                "已将本次修正加入关键术语表。"
                if added
                else "术语原文已存在，按要求未重复添加。",
                5000,
            )
        overlay.source_text = source
        overlay.translated_text = translated
        overlay.fill = updated_fill
        overlay.font_family = updated_font_family
        self._refresh_views()

    def _overlay_move_finished(
        self,
        overlay: OverlayBox,
        original_position: tuple[float, float],
    ) -> None:
        for segment in self.project.segments:
            for item in segment.overlays:
                if item.overlay_id == overlay.overlay_id:
                    item.x, item.y = overlay.x, overlay.y
        pending = self._pending_overlay_move
        self._pending_overlay_move = None
        before_position = (
            pending.before_position
            if pending is not None and pending.overlay_id == overlay.overlay_id
            else original_position
        )
        after_position = (overlay.x, overlay.y)
        if before_position != after_position:
            self._commit_undo_entry(
                _OverlayMoveHistorySnapshot(
                    overlay.overlay_id,
                    before_position,
                    after_position,
                )
            )
        self._refresh_views()
        self.statusBar().showMessage("文本框位置已更新。", 2500)

    def _overlay_move_started(self, overlay: OverlayBox) -> None:
        self._pending_overlay_move = _OverlayMoveHistorySnapshot(
            overlay.overlay_id,
            (overlay.x, overlay.y),
            (overlay.x, overlay.y),
        )

    def clear_all_exclusions(self) -> None:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            self.statusBar().showMessage(
                "请等待当前翻译和参考帧搜索完成后再修改忽略区域。",
                4000,
            )
            return
        user_exclusions = [
            item for item in self.project.exclusions if not item.get("overlay_id")
        ]
        if not user_exclusions:
            self.statusBar().showMessage("当前没有可清除的手动忽略区域。", 2500)
            return
        self._record_undo()
        self.project.exclusions = [
            item for item in self.project.exclusions if item.get("overlay_id")
        ]
        self._refresh_views()
        self.statusBar().showMessage(
            "已清除手动忽略区域；手动覆盖关联区域仍保持忽略。",
            4000,
        )

    def _exclusions_updated(self, exclusions: list[dict]) -> None:
        if self._translation_busy or self._manual_pipeline_has_pending_work():
            return
        if exclusions == self.project.exclusions:
            return
        self._record_undo()
        self.project.exclusions = list(exclusions)
        self._refresh_views()

    def open_glossary(self) -> None:
        GlossaryDialog(self.store, self).exec()

    def open_settings(self) -> None:
        previous_ffmpeg = (
            str(self.settings.value("ffmpeg_path", "")).strip()
            or find_ffmpeg()
        )
        previous_reference_candidate_counts = (
            self._reference_candidate_counts()
        )
        previous_similarity_settings = self._image_similarity_settings()
        dialog = SettingsDialog(
            self.settings,
            self,
            self.ACTION_LABELS,
            self.DEFAULT_SHORTCUTS,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.settings.sync()
            current_ffmpeg = (
                str(self.settings.value("ffmpeg_path", "")).strip()
                or find_ffmpeg()
            )
            if current_ffmpeg != previous_ffmpeg:
                self.subtitle_page.set_verified_fonts([])
                self._start_merge_font_discovery()
            if (
                self._reference_candidate_counts()
                != previous_reference_candidate_counts
                or self._image_similarity_settings()
                != previous_similarity_settings
            ):
                self._repair_reference_cache.clear()
                self._completed_neighbor_reference_searches.clear()
                self._overlay_preview_frames.clear()
                self._removal_reference_cache.clear()
            self._draft_autosave_timer.setInterval(
                self._auto_save_interval_ms()
            )
            self._install_shortcuts()
            fill_index = self.fill_algorithm_combo.findData(
                self.settings.value(
                    "background_repair_mode",
                    SCENE_FRAME_REPAIR,
                )
            )
            self.fill_algorithm_combo.blockSignals(True)
            self.fill_algorithm_combo.setCurrentIndex(max(0, fill_index))
            self.fill_algorithm_combo.blockSignals(False)
            self._sync_fill_algorithm_visibility()
            self._apply_workspace_colors()
            self._refresh_views()
            for segment in self.project.segments:
                self._queue_translation_reference_search(
                    segment,
                    segment.overlays,
                )
            self.statusBar().showMessage("设置已保存。", 3000)

    def _load_shortcuts(self) -> dict[str, str]:
        return {
            action: str(
                self.settings.value(
                    f"shortcuts/{action}", self.DEFAULT_SHORTCUTS.get(action, "")
                )
            )
            for action in self.ACTION_LABELS
        }

    def _install_shortcuts(self) -> None:
        for shortcut in self._shortcuts:
            shortcut.setParent(None)
        self._shortcuts.clear()
        for action, sequence in self._load_shortcuts().items():
            tooltip = (
                f"快捷键：{sequence}"
                if sequence
                else "可在“设置”中配置快捷键"
            )
            buttons = [self.action_buttons[action]]
            removal_button = self.removal_action_buttons.get(action)
            if removal_button is not None:
                buttons.append(removal_button)
            for button in buttons:
                button.setToolTip(tooltip)
            if not sequence:
                continue
            try:
                shortcut = QShortcut(QKeySequence(sequence), self)
                shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
                shortcut.activated.connect(
                    lambda action=action: self._activate_workspace_action(
                        action
                    )
                )
                self._shortcuts.append(shortcut)
            except Exception:
                continue

    def _activate_workspace_action(self, action: str) -> None:
        if self.current_workspace == "removal":
            button = self.removal_action_buttons.get(action)
            if button is not None:
                button.click()
            return
        if self.current_workspace == "merge" and action == "manual_overlay":
            self.subtitle_page.manual_overlay_button.click()
            return
        button = self.action_buttons.get(action)
        if button is not None:
            button.click()

    def export_video(self) -> None:
        if not self.project.video_path:
            QMessageBox.information(self, "尚未打开视频", "请先打开视频。")
            return
        if (
            self._translation_busy
            or self._manual_pipeline_has_pending_work()
            or self._pending_neighbor_reference_keys
            or self._neighbor_reference_requests
        ):
            QMessageBox.information(
                self,
                "翻译尚未完成",
                "请等待识别和参考帧搜索完成后再导出。",
            )
            return
        if self.duration_seconds <= 0 or self.current_image is None:
            QMessageBox.information(self, "视频尚未准备好", "请等待视频信息和画面加载。")
            return
        saved_format = str(self.settings.value("export_format", "mp4")).lower()
        initial_filter = next(
            (
                label
                for label, extension in EXPORT_FORMAT_FILTERS.items()
                if extension.lstrip(".") == saved_format
            ),
            next(iter(EXPORT_FORMAT_FILTERS)),
        )
        initial_dir = self._dialog_start_directory(
            "export", self.project.video_path
        )
        initial_name = (
            Path(self.project.video_path).stem
            + "_translated"
            + EXPORT_FORMAT_FILTERS[initial_filter]
        )
        output, selected_filter = QFileDialog.getSaveFileName(
            self,
            "导出处理后的视频",
            str(Path(initial_dir) / initial_name),
            ";;".join(EXPORT_FORMAT_FILTERS),
            initial_filter,
            QFileDialog.Option.DontConfirmOverwrite,
        )
        if not output:
            return
        output, extension = _normalize_export_path(output, selected_filter)
        if Path(output).resolve() == Path(self.project.video_path).resolve():
            QMessageBox.warning(
                self,
                "导出位置无效",
                "导出文件不能覆盖原视频，请选择另一个文件名。",
            )
            return
        if not _confirm_export_overwrite(self, [output]):
            return

        self.settings.setValue("export_format", extension.lstrip("."))
        self._remember_dialog_directory("export", output)
        ffmpeg = str(self.settings.value("ffmpeg_path", "")).strip() or find_ffmpeg()
        export_repair_mode, export_mask_mode = resolve_repair_options(
            str(
                self.settings.value(
                    "text_processing_mode",
                    WORD_BLOCK_MODE,
                )
            ),
            str(
                self.settings.value(
                    "background_repair_mode",
                    SCENE_FRAME_REPAIR,
                )
            ),
            str(self.settings.value("removal_mask_mode", RECTANGLE_MASK)),
            SCENE_FRAME_REPAIR,
        )
        precomputed_references = {}
        if export_repair_mode == SCENE_FRAME_REPAIR:
            for segment in self.project.segments:
                for box in segment.overlays:
                    reference_key = self._neighbor_reference_key(
                        segment,
                        box,
                    )
                    if reference_key in self._repair_reference_cache:
                        precomputed_references[box.overlay_id] = list(
                            self._repair_reference_cache[reference_key]
                        )
        task = ExportTask(
            ffmpeg,
            self.project.video_path,
            output,
            self.video_width,
            self.video_height,
            self.duration_seconds,
            self.project.segments,
            self,
            str(self.settings.value("font_family", "Microsoft YaHei UI")),
            self.hardware_acceleration.isChecked(),
            export_repair_mode,
            export_mask_mode,
            self._repair_expansion_pixels(),
            precomputed_references=precomputed_references,
            before_candidate_count=self._reference_candidate_counts()[0],
            after_candidate_count=self._reference_candidate_counts()[1],
            similarity_settings=self._image_similarity_settings(),
        )
        task.progress.connect(self.progress.setValue)
        task.status.connect(self.statusBar().showMessage)
        task.succeeded.connect(self._export_finished)
        task.failed.connect(self._export_failed)
        task.finished.connect(lambda: self._forget_task(task))
        self._tasks.append(task)
        self.progress.setValue(0)
        self.statusBar().showMessage("正在导出视频…")
        self.progress.show()
        self.hardware_acceleration.setEnabled(False)
        self.action_buttons["export"].setEnabled(False)
        task.finished.connect(self._sync_export_button)
        task.start()
        self._update_translation_controls()

    def _export_finished(self, path: str) -> None:
        self.statusBar().showMessage(f"视频导出完成：{path}", 8000)
        QMessageBox.information(self, "导出完成", f"新视频已保存：\n{path}")

    def _export_failed(self, message: str) -> None:
        self.statusBar().showMessage("视频导出失败。", 5000)
        QMessageBox.critical(self, "视频导出失败", message)

    def _sync_export_button(self) -> None:
        self._update_workspace_toolbar()
        exporting = any(
            isinstance(task, ExportTask) and task.isRunning()
            for task in self._tasks
        )
        self.hardware_acceleration.setEnabled(not exporting)

    def _sync_playback_speed(self, source, index: int) -> None:
        for combo in getattr(self, "_speed_combos", []):
            if combo is source:
                continue
            combo.blockSignals(True)
            combo.setCurrentIndex(index)
            combo.blockSignals(False)
        try:
            rate = float(source.itemText(index).replace("×", "").strip())
        except ValueError:
            return
        self.settings.setValue("playback_speed_index", index)
        self.player.setPlaybackRate(rate)

    def _sync_zoom_slider(self, value: int) -> None:
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(value)
        self.zoom_slider.blockSignals(False)

    def _save_draft_before_close(self) -> None:
        target = (
            Path(self.project_file)
            if self.project_file
            else self._auto_draft_path()
        )
        save_project(str(target), self.project)
        self._project_dirty = False
        self._saved_project_fingerprint = self._project_fingerprint(
            self.project
        )
        if self.project_file:
            self._remove_auto_draft(str(target))

    def closeEvent(self, event) -> None:
        running = [task for task in self._tasks if task.isRunning()]
        if (
            self._translation_busy
            or running
            or self._pending_neighbor_reference_keys
            or self._neighbor_reference_requests
        ):
            QMessageBox.information(
                self,
                "任务仍在运行",
                "后台任务尚未完成，草稿暂未保存。请等待处理结束后再关闭软件。",
            )
            event.ignore()
            return
        if not self.project.video_path:
            event.accept()
            return
        if not self._has_unsaved_project_changes():
            self._project_dirty = False
            event.accept()
            return

        prompt = QMessageBox(self)
        prompt.setWindowTitle("保存草稿")
        prompt.setText("草稿有未保存的更改。关闭前要保存本地草稿吗？")
        save_button = prompt.addButton(
            "保存草稿并关闭",
            QMessageBox.ButtonRole.AcceptRole,
        )
        discard_button = prompt.addButton(
            "不保存并关闭",
            QMessageBox.ButtonRole.DestructiveRole,
        )
        cancel_button = prompt.addButton(
            "取消",
            QMessageBox.ButtonRole.RejectRole,
        )
        prompt.setDefaultButton(cancel_button)
        prompt.exec()
        clicked = prompt.clickedButton()
        if clicked is save_button:
            try:
                self._save_draft_before_close()
                event.accept()
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    "保存草稿失败",
                    f"草稿未能完整保存，软件将保持打开状态。\n{exc}",
                )
                event.ignore()
        elif clicked is discard_button:
            event.accept()
        else:
            event.ignore()
