import math
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import (
    QCoreApplication,
    QObject,
    QPointF,
    QRunnable,
    QRectF,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .models import TranslationSegment


class _ThumbnailSignals(QObject):
    finished = Signal(int, int, object)


_thumbnail_signal_bus: _ThumbnailSignals | None = None


def _get_thumbnail_signal_bus() -> _ThumbnailSignals:
    global _thumbnail_signal_bus
    if _thumbnail_signal_bus is None:
        _thumbnail_signal_bus = _ThumbnailSignals(QCoreApplication.instance())
    return _thumbnail_signal_bus


class _ThumbnailTask(QRunnable):
    def __init__(self, video_path: str, generation: int, keys: tuple[int, ...]):
        super().__init__()
        self.video_path = video_path
        self.generation = generation
        self.keys = keys
        self.task_id = id(self)
        self.signals = _get_thumbnail_signal_bus()

    def run(self) -> None:
        thumbnails: dict[int, QImage] = {}
        capture = None
        try:
            capture = cv2.VideoCapture(self.video_path)
            if capture.isOpened():
                for timestamp_ms in self.keys:
                    capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
                    success, frame = capture.read()
                    if not success or frame is None:
                        continue

                    height, width = frame.shape[:2]
                    scale = min(96 / max(1, width), 54 / max(1, height))
                    resized = cv2.resize(
                        frame,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                    thumb = np.full((54, 96, 3), (20, 26, 35), dtype=np.uint8)
                    x = (96 - resized.shape[1]) // 2
                    y = (54 - resized.shape[0]) // 2
                    thumb[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
                    rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
                    thumbnails[timestamp_ms] = QImage(
                        rgb.data,
                        96,
                        54,
                        rgb.strides[0],
                        QImage.Format.Format_RGB888,
                    ).copy()
        except Exception:
            thumbnails.clear()
        finally:
            if capture is not None:
                capture.release()

        self.signals.finished.emit(
            self.generation,
            self.task_id,
            thumbnails,
        )


class TimelineWidget(QWidget):
    seek_requested = Signal(float)
    seek_finished = Signal(float)
    zoom_changed = Signal(int)
    time_ranges_selected = Signal(object)
    time_range_preview = Signal(object, float, float)
    time_range_changed = Signal(object, float, float)

    LEFT_MARGIN = 6.0
    RIGHT_MARGIN = 14.0
    SEGMENT_BAR_TOP = 78.0
    SEGMENT_BAR_HEIGHT = 8.0
    TIME_RANGE_HANDLE_RADIUS = 4.0
    TIME_RANGE_HANDLE_SNAP_DISTANCE = 7.0

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(90)
        self.setMouseTracking(True)
        self.duration = 0.0
        self.position = 0.0
        self.zoom = 1
        self.view_start = 0.0
        self.segments: list[TranslationSegment] = []
        self.time_ranges: list[dict] = []
        self.selected_time_range_ids: set[str] = set()
        self._video_path = ""
        self._thumbnail_generation = 0
        self._thumbnail_cache: OrderedDict[int, QImage] = OrderedDict()
        self._pending_thumbnail_keys: set[int] = set()
        self._thumbnail_tasks: dict[int, _ThumbnailTask] = {}
        self._thumbnail_signals = _get_thumbnail_signal_bus()
        self._last_thumbnail_signature: tuple[int, ...] | None = None
        self._thumbnail_signals.finished.connect(self._thumbnails_loaded)
        self._thumbnail_timer = QTimer(self)
        self._thumbnail_timer.setSingleShot(True)
        self._thumbnail_timer.setInterval(120)
        self._thumbnail_timer.timeout.connect(self._load_visible_thumbnails)
        self._pan_x: float | None = None
        self._pan_start = 0.0
        self._scrubbing = False
        self._range_drag_ids: tuple[str, ...] = ()
        self._range_drag_anchor: float | None = None
        self._range_drag_end: float | None = None
        self._range_drag_changed = False
        self._range_drag_edge: str | None = None
        self._range_drag_start: float | None = None
        self._range_drag_base_end: float | None = None
        self._range_drag_fixed: float | None = None
        self._range_drag_playhead: float | None = None
        self._range_drag_playhead_side = 0
        self._hovered_range_handle: tuple[str, str] | None = None

    def set_time_ranges(
        self,
        ranges: list[dict],
        selected_ids: set[str] | list[str] | tuple[str, ...] = (),
    ) -> None:
        self.time_ranges = [
            {
                **item,
                "id": str(item.get("id", "")),
                "start": max(0.0, float(item.get("start", 0.0))),
                "end": max(0.0, float(item.get("end", 0.0))),
            }
            for item in ranges
            if item.get("id")
        ]
        available_ids = {item["id"] for item in self.time_ranges}
        self.selected_time_range_ids = (
            set(selected_ids) & available_ids
        )
        self.update()

    def _time_range_layout(self) -> list[tuple[dict, QRectF]]:
        if self.duration <= 0 or not self.time_ranges:
            return []
        span = self._span()
        width = self._track_width()
        layout: list[tuple[dict, QRectF]] = []
        for item in sorted(
            self.time_ranges,
            key=lambda value: (
                value["start"],
                value["end"],
                value["id"],
            ),
        ):
            start = item["start"]
            end = max(start, item["end"])
            x1 = self.LEFT_MARGIN + (
                (start - self.view_start) / span
            ) * width
            x2 = self.LEFT_MARGIN + (
                (end - self.view_start) / span
            ) * width
            if end == start:
                x2 = x1 + 3.0
            layout.append(
                (
                    item,
                    QRectF(
                        x1,
                        self.SEGMENT_BAR_TOP,
                        max(3.0, x2 - x1),
                        self.SEGMENT_BAR_HEIGHT,
                    ),
                )
            )
        return layout

    def _time_range_at(self, point: QPointF) -> dict | None:
        for item, rect in reversed(self._time_range_layout()):
            if rect.adjusted(0, -3, 0, 3).contains(point):
                return item
        return None

    def _time_range_handle_at(
        self,
        point: QPointF,
    ) -> tuple[dict, str] | None:
        if not (
            self.SEGMENT_BAR_TOP - self.TIME_RANGE_HANDLE_RADIUS
            <= point.y()
            <= self.SEGMENT_BAR_TOP
            + self.SEGMENT_BAR_HEIGHT
            + self.TIME_RANGE_HANDLE_RADIUS
        ):
            return None
        layout = self._time_range_layout()
        ordered = sorted(
            layout,
            key=lambda entry: (
                entry[0]["id"] not in self.selected_time_range_ids,
                entry[0]["id"],
            ),
        )
        candidates: list[tuple[float, dict, str]] = []
        for item, rect in ordered:
            endpoints = (
                (rect.left(), "start"),
                (rect.right(), "end"),
            )
            for x, edge in endpoints:
                distance = abs(point.x() - x)
                if distance <= self.TIME_RANGE_HANDLE_SNAP_DISTANCE:
                    candidates.append((distance, item, edge))
        if not candidates:
            return None
        _distance, item, edge = min(
            candidates,
            key=lambda candidate: (
                candidate[0],
                candidate[1]["id"] not in self.selected_time_range_ids,
                candidate[1]["id"],
            ),
        )
        return item, edge

    def _time_to_x(self, timestamp: float) -> float:
        return self.LEFT_MARGIN + (
            (timestamp - self.view_start) / self._span()
        ) * self._track_width()

    def _time_from_x(self, x: float) -> float:
        return min(self.duration, max(0.0, self._time_at(x)))

    def _clamp_drag_to_playhead(self, timestamp: float) -> float:
        playhead = self._range_drag_playhead
        if playhead is None:
            return timestamp
        tolerance = 0.5 * self._span() / self._track_width()
        if self._range_drag_playhead_side == 0:
            if abs(timestamp - playhead) <= tolerance:
                return playhead
            self._range_drag_playhead_side = (
                1 if timestamp > playhead else -1
            )
        elif (
            self._range_drag_playhead_side < 0
            and timestamp > playhead
        ):
            return playhead
        elif (
            self._range_drag_playhead_side > 0
            and timestamp < playhead
        ):
            return playhead
        return timestamp

    def set_video_path(self, video_path: str) -> None:
        path = str(Path(video_path).resolve()) if video_path else ""
        if path == self._video_path:
            return
        self._video_path = path
        self._thumbnail_generation += 1
        self._thumbnail_cache.clear()
        self._pending_thumbnail_keys.clear()
        self._last_thumbnail_signature = None
        self.update()
        self._schedule_visible_thumbnails()

    def set_state(
        self,
        duration: float,
        position: float,
        segments: list[TranslationSegment],
    ) -> None:
        self.duration = max(0.0, duration)
        if not self._scrubbing:
            self.position = min(max(0.0, position), self.duration or position)
        self.segments = segments
        self._clamp_view()
        self.update()
        self._schedule_visible_thumbnails()

    def set_zoom(self, value: int) -> None:
        value = max(1, min(40, int(value)))
        if value == self.zoom:
            return
        old_span = self._span()
        center = self.position if old_span >= self.duration else self.view_start + old_span / 2
        self.zoom = value
        new_span = self._span()
        self.view_start = center - new_span / 2
        self._clamp_view()
        self.update()
        self._schedule_visible_thumbnails()

    def _span(self) -> float:
        if self.duration <= 0:
            return 1.0
        return max(0.25, self.duration / self.zoom)

    def _clamp_view(self) -> None:
        span = min(self.duration or 1.0, self._span())
        self.view_start = min(max(0.0, self.view_start), max(0.0, self.duration - span))

    def _track_width(self) -> float:
        return max(1.0, self.width() - self.LEFT_MARGIN - self.RIGHT_MARGIN)

    def _visible_thumbnail_layout(self) -> list[tuple[int, QRectF]]:
        if self.duration <= 0:
            return []
        width = self._track_width()
        columns = max(6, min(32, int(width // 68)))
        span = self._span()
        cell_width = width / columns
        layout = []
        for index in range(columns):
            timestamp = self.view_start + (index + 0.5) * span / columns
            timestamp = min(self.duration, max(0.0, timestamp))
            key = int(round(timestamp * 1000))
            rect = QRectF(
                self.LEFT_MARGIN + index * cell_width,
                29,
                cell_width,
                46,
            )
            layout.append((key, rect))
        return layout

    def _schedule_visible_thumbnails(self) -> None:
        if not self._video_path or self.duration <= 0:
            return
        keys = tuple(dict.fromkeys(key for key, _ in self._visible_thumbnail_layout()))
        if not keys or keys == self._last_thumbnail_signature:
            return
        self._last_thumbnail_signature = keys
        self._thumbnail_timer.start()

    def _load_visible_thumbnails(self) -> None:
        if not self._video_path or self.duration <= 0:
            return
        keys = tuple(dict.fromkeys(key for key, _ in self._visible_thumbnail_layout()))
        missing = tuple(
            key
            for key in keys
            if key not in self._thumbnail_cache
            and key not in self._pending_thumbnail_keys
        )
        if not missing:
            return

        self._pending_thumbnail_keys.update(missing)
        task = _ThumbnailTask(
            self._video_path,
            self._thumbnail_generation,
            missing,
        )
        self._thumbnail_tasks[task.task_id] = task
        QThreadPool.globalInstance().start(task)

    def _thumbnails_loaded(
        self,
        generation: int,
        task_id: int,
        thumbnails: dict[int, QImage],
    ) -> None:
        task = self._thumbnail_tasks.pop(task_id, None)
        if task is None:
            return
        self._pending_thumbnail_keys.difference_update(task.keys)
        if generation != self._thumbnail_generation:
            return

        for key, image in thumbnails.items():
            self._thumbnail_cache[key] = image
            self._thumbnail_cache.move_to_end(key)
        while len(self._thumbnail_cache) > 360:
            self._thumbnail_cache.popitem(last=False)
        self.update()

    def _time_at(self, x: float) -> float:
        left = self.LEFT_MARGIN
        right = max(left + 1.0, self.width() - self.RIGHT_MARGIN)
        return self.view_start + ((x - left) / (right - left)) * self._span()

    @staticmethod
    def _format_time(seconds: float) -> str:
        total = max(0, int(seconds))
        hours, remainder = divmod(total, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#141a23"))
        width = self._track_width()
        left = self.LEFT_MARGIN
        top = 24.0
        span = self._span()
        end_time = self.view_start + span

        painter.setFont(QFont("Segoe UI", 8))
        raw_step = span / max(1, width / 100)
        power = 10 ** math.floor(math.log10(raw_step)) if raw_step > 0 else 1
        step = min(
            (1, 2, 5, 10),
            key=lambda candidate: abs(candidate * power - raw_step),
        ) * power
        tick = math.floor(self.view_start / step) * step
        while tick <= end_time:
            x = left + ((tick - self.view_start) / span) * width
            if left <= x <= left + width:
                painter.fillRect(
                    QRectF(int(x), top, 1, 5),
                    QColor("#5b6b80"),
                )
                painter.setPen(QColor("#93a0b4"))
                painter.drawText(
                    QRectF(x + 3, 5, 58, 18),
                    Qt.AlignmentFlag.AlignLeft,
                    self._format_time(tick),
                )
            tick += step

        track = QRectF(left, 29, width, 46)
        painter.fillRect(track, QColor("#202937"))
        painter.save()
        painter.setClipRect(track)
        for key, rect in self._visible_thumbnail_layout():
            image = self._thumbnail_cache.get(key)
            if image is None:
                painter.fillRect(rect, QColor("#202937"))
            else:
                painter.drawImage(rect, image)
            painter.fillRect(
                QRectF(rect.right() - 1, rect.top(), 1, rect.height()),
                QColor("#141a23"),
            )
        painter.setPen(QPen(QColor("#334154"), 1))
        painter.drawRect(track)
        painter.restore()

        range_track = QRectF(
            left,
            self.SEGMENT_BAR_TOP,
            width,
            self.SEGMENT_BAR_HEIGHT,
        )
        painter.fillRect(range_track, QColor("#000000"))
        painter.save()
        painter.setClipRect(range_track)
        range_layout = self._time_range_layout()
        drag_ids = set(self._range_drag_ids)
        for item, rect in range_layout:
            if (
                item["id"] in self.selected_time_range_ids
                or item["id"] in drag_ids
            ):
                continue
            painter.fillRect(rect, QColor("#35b779"))
        for item, rect in range_layout:
            if (
                item["id"] not in self.selected_time_range_ids
                or item["id"] in drag_ids
            ):
                continue
            painter.fillRect(rect, QColor("#f4b85a"))
            painter.setPen(QPen(QColor("#d1fae5"), 1))
            painter.drawLine(
                QPointF(rect.left(), rect.top() - 2),
                QPointF(rect.left(), rect.bottom() + 2),
            )
            painter.drawLine(
                QPointF(rect.right(), rect.top() - 2),
                QPointF(rect.right(), rect.bottom() + 2),
            )
        if (
            self._range_drag_start is not None
            and self._range_drag_end is not None
        ):
            x1 = self._time_to_x(self._range_drag_start)
            x2 = self._time_to_x(self._range_drag_end)
            painter.fillRect(
                QRectF(
                    min(x1, x2),
                    range_track.top(),
                    max(3.0, abs(x2 - x1)),
                    range_track.height(),
                ),
                QColor("#f4b85a"),
            )
        hovered = self._hovered_range_handle
        handle_items = {
            item["id"]: (item, rect)
            for item, rect in range_layout
            if (
                item["id"] in self.selected_time_range_ids
                and item["id"] not in drag_ids
            )
        }
        if (
            self._range_drag_start is not None
            and self._range_drag_end is not None
        ):
            x1 = self._time_to_x(self._range_drag_start)
            x2 = self._time_to_x(self._range_drag_end)
            rect = QRectF(
                min(x1, x2),
                self.SEGMENT_BAR_TOP,
                max(3.0, abs(x2 - x1)),
                self.SEGMENT_BAR_HEIGHT,
            )
            for range_id in self._range_drag_ids:
                handle_items[range_id] = ({"id": range_id}, rect)
        if hovered is not None:
            for item, rect in range_layout:
                if (
                    item["id"] == hovered[0]
                    and item["id"] not in drag_ids
                ):
                    handle_items[item["id"]] = (item, rect)
                    break
        center_y = self.SEGMENT_BAR_TOP + self.SEGMENT_BAR_HEIGHT / 2
        for item, rect in handle_items.values():
            for edge, x in (("start", rect.left()), ("end", rect.right())):
                is_hovered = hovered == (item["id"], edge)
                painter.setPen(
                    QPen(
                        QColor("#fff3c4" if is_hovered else "#d1fae5"),
                        1.5 if is_hovered else 1.0,
                    )
                )
                painter.setBrush(
                    QColor("#fff3c4" if is_hovered else "#f4b85a")
                )
                painter.drawEllipse(
                    QPointF(x, center_y),
                    self.TIME_RANGE_HANDLE_RADIUS
                    if is_hovered
                    else 2.5,
                    self.TIME_RANGE_HANDLE_RADIUS
                    if is_hovered
                    else 2.5,
                )
        painter.restore()

        if (
            self._range_drag_start is not None
            and self._range_drag_end is not None
        ):
            ruler_times = (
                self._range_drag_start,
                self._range_drag_end,
            )
        else:
            ruler_times = tuple(
                timestamp
                for item in self.time_ranges
                if item["id"] in self.selected_time_range_ids
                for timestamp in (item["start"], item["end"])
            )
        painter.setPen(QPen(QColor("#ffffff"), 1))
        for timestamp in ruler_times:
            x = round(self._time_to_x(timestamp)) + 0.5
            painter.drawLine(
                QPointF(x, 2),
                QPointF(x, self.height() - 6),
            )

        marker_x = left + ((self.position - self.view_start) / span) * width
        painter.setPen(QPen(QColor("#f4b85a"), 2))
        painter.drawLine(int(marker_x), 2, int(marker_x), self.height() - 6)
        painter.setBrush(QColor("#f4b85a"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(marker_x, 2), 5, 5)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_x = event.position().x()
            self._pan_start = self.view_start
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            in_range_track = (
                self.SEGMENT_BAR_TOP - self.TIME_RANGE_HANDLE_RADIUS
                <= event.position().y()
                <= self.SEGMENT_BAR_TOP
                + self.SEGMENT_BAR_HEIGHT
                + self.TIME_RANGE_HANDLE_RADIUS
            )
            if in_range_track:
                handle = self._time_range_handle_at(event.position())
                item = (
                    handle[0]
                    if handle is not None
                    else self._time_range_at(event.position())
                )
                selected = set(self.selected_time_range_ids)
                modifiers = event.modifiers()
                if item is None:
                    if selected:
                        self.selected_time_range_ids.clear()
                        self.time_ranges_selected.emit(())
                        self.update()
                    return

                range_id = item["id"]
                if modifiers & Qt.KeyboardModifier.ControlModifier:
                    if range_id in selected:
                        selected.remove(range_id)
                    else:
                        selected.add(range_id)
                    self.selected_time_range_ids = selected
                    self.time_ranges_selected.emit(tuple(sorted(selected)))
                    self.update()
                    return
                if range_id not in selected:
                    selected = {range_id}
                    self.selected_time_range_ids = selected
                    self.time_ranges_selected.emit((range_id,))

                if handle is not None and selected:
                    self._range_drag_ids = tuple(sorted(selected))
                    self._range_drag_edge = handle[1]
                    self._range_drag_start = float(item["start"])
                    self._range_drag_base_end = float(item["end"])
                    self._range_drag_anchor = self._range_drag_start
                    self._range_drag_end = self._range_drag_base_end
                    self._range_drag_fixed = (
                        self._range_drag_start
                        if handle[1] == "end"
                        else self._range_drag_base_end
                    )
                    moving_time = (
                        self._range_drag_start
                        if handle[1] == "start"
                        else self._range_drag_base_end
                    )
                    self._range_drag_playhead = self.position
                    playhead_tolerance = (
                        0.5 * self._span() / self._track_width()
                    )
                    if (
                        abs(moving_time - self._range_drag_playhead)
                        <= playhead_tolerance
                    ):
                        self._range_drag_playhead_side = 0
                    else:
                        self._range_drag_playhead_side = (
                            1
                            if moving_time > self._range_drag_playhead
                            else -1
                        )
                    self._range_drag_changed = False
                    self._hovered_range_handle = (
                        item["id"],
                        handle[1],
                    )
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                else:
                    self.setCursor(Qt.CursorShape.PointingHandCursor)
                self.update()
                return
            self._scrubbing = True
            self.position = min(
                self.duration, max(0, self._time_at(event.position().x()))
            )
            self.seek_requested.emit(self.position)
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._pan_x is not None:
            pixels = self._track_width()
            seconds_per_pixel = self._span() / pixels
            self.view_start = self._pan_start - (event.position().x() - self._pan_x) * seconds_per_pixel
            self._clamp_view()
            self.update()
            self._schedule_visible_thumbnails()
        elif (
            self._range_drag_ids
            and self._range_drag_anchor is not None
            and self._range_drag_edge is not None
            and self._range_drag_base_end is not None
            and self._range_drag_fixed is not None
        ):
            current = self._clamp_drag_to_playhead(
                self._time_from_x(event.position().x())
            )
            start = min(self._range_drag_fixed, current)
            end = max(self._range_drag_fixed, current)
            self._range_drag_start = start
            self._range_drag_end = end
            self._range_drag_changed = (
                abs(start - float(self._range_drag_anchor)) > 1e-6
                or abs(end - float(self._range_drag_base_end)) > 1e-6
            )
            self.time_range_preview.emit(
                self._range_drag_ids,
                start,
                end,
            )
            self.update()
        elif self._scrubbing:
            self.position = min(
                self.duration, max(0, self._time_at(event.position().x()))
            )
            self.seek_requested.emit(self.position)
            self.update()
        else:
            handle = self._time_range_handle_at(event.position())
            hovered = (
                (handle[0]["id"], handle[1])
                if handle is not None
                else None
            )
            if hovered != self._hovered_range_handle:
                self._hovered_range_handle = hovered
                self.update()
            if handle is not None:
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            elif self._time_range_at(event.position()) is not None:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_x = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
        elif event.button() == Qt.MouseButton.LeftButton:
            if self._range_drag_ids:
                if (
                    self._range_drag_changed
                    and self._range_drag_start is not None
                    and self._range_drag_end is not None
                ):
                    self.time_range_changed.emit(
                        self._range_drag_ids,
                        self._range_drag_start,
                        self._range_drag_end,
                    )
                self._range_drag_ids = ()
                self._range_drag_anchor = None
                self._range_drag_end = None
                self._range_drag_changed = False
                self._range_drag_edge = None
                self._range_drag_start = None
                self._range_drag_base_end = None
                self._range_drag_fixed = None
                self._range_drag_playhead = None
                self._range_drag_playhead_side = 0
                self.update()
                return
            if not self._scrubbing:
                return
            self._scrubbing = False
            self.position = min(
                self.duration, max(0, self._time_at(event.position().x()))
            )
            self.seek_finished.emit(self.position)
            self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            anchor = self._time_at(event.position().x())
            new_zoom = max(1, min(40, self.zoom + (1 if delta > 0 else -1)))
            if new_zoom != self.zoom:
                old_span = self._span()
                self.zoom = new_zoom
                new_span = self._span()
                ratio = (anchor - self.view_start) / old_span
                self.view_start = anchor - ratio * new_span
                self._clamp_view()
                self.zoom_changed.emit(self.zoom)
                self.update()
                self._schedule_visible_thumbnails()
        else:
            self.view_start += (-delta / 120) * self._span() * 0.12
            self._clamp_view()
            self.update()
            self._schedule_visible_thumbnails()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._last_thumbnail_signature = None
        self._schedule_visible_thumbnails()
