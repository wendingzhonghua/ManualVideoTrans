from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
import os
import shutil
import subprocess
import tempfile
import threading
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import QThread, Signal

from .background_repair import (
    DEFAULT_AFTER_REFERENCE_CANDIDATES,
    DEFAULT_BEFORE_REFERENCE_CANDIDATES,
    DEFAULT_REPAIR_EXPANSION_PIXELS,
    DEFAULT_REFERENCE_AGREEMENT_PERCENT,
    DEFAULT_REFERENCE_PIXEL_DELTA,
    LOCAL_REPAIR,
    RECTANGLE_MASK,
    SCENE_FRAME_REPAIR,
    TEXTBOX_FILL,
    estimate_text_style,
    find_neighbor_references,
    normalize_repair_expansion_pixels,
    normalize_reference_candidate_count,
    resolve_overlay_repair_options,
    repair_frame,
    select_suitable_reference,
)
from .image_similarity import (
    ImageSimilaritySettings,
    settings_from_legacy_thresholds,
)
from .models import OverlayBox, TranslationSegment


_FRAME_MEMORY_BUDGET_BYTES = 256 * 1024 * 1024


def _export_parallel_limits(width: int, height: int, cpu_count: int | None):
    frame_bytes = max(1, width * height * 3)
    max_workers = max(1, min(4, cpu_count or 1))
    # Allow two repair copies per worker as well as in-flight frames and a write buffer.
    frame_slots = max(3, _FRAME_MEMORY_BUDGET_BYTES // frame_bytes)
    workers = min(max_workers, max(1, (frame_slots - 1) // 3))
    pending = max(1, min(workers * 2, frame_slots - 2 * workers - 1))
    return workers, pending


def _ordered_parallel_map(
    items,
    worker,
    max_workers: int,
    max_pending: int,
    cancel_check=None,
):
    executor = ThreadPoolExecutor(max_workers=max_workers)
    pending: deque[Future] = deque()
    iterator = iter(items)
    exhausted = False
    try:
        while pending or not exhausted:
            while not exhausted and len(pending) < max_pending:
                if cancel_check is not None and cancel_check():
                    return
                try:
                    item = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                pending.append(executor.submit(worker, item))
            if pending:
                future = pending.popleft()
                while True:
                    if cancel_check is not None and cancel_check():
                        return
                    completed, _ = wait((future,), timeout=0.1)
                    if completed:
                        break
                result = future.result()
                if cancel_check is not None and cancel_check():
                    return
                yield result
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


def find_ffmpeg() -> str:
    candidates = [
        Path(__file__).resolve().parent.parent / "vendor" / "ffmpeg" / "ffmpeg.exe",
    ]
    found = shutil.which("ffmpeg")
    if found:
        candidates.append(Path(found))
    candidates.extend([
        Path(r"D:\videos\yt-dlp\ffmpeg.exe"),
        Path(r"D:\win-pyvideotrans-v4.19\ffmpeg\ffmpeg.exe"),
        Path(r"D:\ffmpeg\bin\ffmpeg.exe"),
    ])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return ""


@lru_cache(maxsize=64)
def _font_path(family: str) -> str | None:
    paths: list[Path] = []
    try:
        import winreg

        key_path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"
        for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(root, key_path) as key:
                    for index in range(winreg.QueryInfoKey(key)[1]):
                        name, filename, _ = winreg.EnumValue(key, index)
                        if family.casefold() not in name.casefold():
                            continue
                        font_path = Path(filename)
                        if not font_path.is_absolute():
                            font_path = Path(r"C:\Windows\Fonts") / font_path
                        paths.append(font_path)
            except OSError:
                continue
    except (ImportError, OSError):
        pass

    for path in dict.fromkeys(paths):
        if path.is_file():
            return str(path)
    return None


@lru_cache(maxsize=512)
def _font(
    size: int,
    family: str,
    prefer_cjk: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    selected = _font_path(family)
    cjk_family = any(
        marker in family.casefold()
        for marker in ("yahei", "hei", "simsun", "song", "noto", "cjk")
    )
    chinese_fonts = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    if prefer_cjk and not cjk_family:
        candidates = chinese_fonts + ([Path(selected)] if selected else [])
    else:
        candidates = ([Path(selected)] if selected else []) + chinese_fonts
    candidates.append(Path(r"C:\Windows\Fonts\arial.ttf"))
    for path in dict.fromkeys(candidates):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _single_line_text(text: str) -> str:
    return " ".join(text.split())


def _create_overlay_png(
    box,
    video_width: int,
    video_height: int,
    path: Path,
    global_font_family: str = "Microsoft YaHei UI",
    background_color: tuple[int, int, int] | None = None,
) -> tuple[int, int]:
    x = max(0, min(video_width - 1, round(box.x * video_width)))
    y = max(0, min(video_height - 1, round(box.y * video_height)))
    width = max(1, min(video_width - x, round(box.width * video_width)))
    height = max(1, min(video_height - y, round(box.height * video_height)))

    text = _single_line_text(box.translated_text)
    pad_x = min(4, max(0, (width - 1) // 2))
    inner_width = max(1, width - 2 * pad_x)
    inner_height = max(1, height)
    image = Image.new("RGBA", (1, 1))
    measure = ImageDraw.Draw(image)
    contains_cjk = any(
        "\u2e80" <= char <= "\u9fff"
        or "\uf900" <= char <= "\ufaff"
        for char in text
    )
    font = _font(
        box.translated_font_size,
        box.font_family or global_font_family,
        contains_cjk,
    )
    text_bbox = measure.textbbox((0, 0), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    text_left = pad_x + (inner_width - text_width) // 2
    text_top = (inner_height - text_height) // 2
    glyph_left = text_left + text_bbox[0]
    glyph_top = text_top + text_bbox[1]
    glyph_right = text_left + text_bbox[2]
    glyph_bottom = text_top + text_bbox[3]
    overflow_left = max(0, -glyph_left)
    overflow_top = max(0, -glyph_top)
    overflow_right = max(0, glyph_right - width)
    overflow_bottom = max(0, glyph_bottom - height)

    image = Image.new(
        "RGBA",
        (width + overflow_left + overflow_right, height + overflow_top + overflow_bottom),
        (0, 0, 0, 0),
    )
    draw = ImageDraw.Draw(image)
    if background_color is not None:
        draw.rectangle(
            (
                overflow_left,
                overflow_top,
                overflow_left + width - 1,
                overflow_top + height - 1,
            ),
            fill=(*background_color, 255),
        )
    text_color = box.text_color or (255, 255, 255)
    draw.text(
        (text_left + overflow_left - text_bbox[0], text_top + overflow_top - text_bbox[1]),
        text,
        font=font,
        fill=(*text_color, 255),
    )
    image.save(path)
    return x - overflow_left, y - overflow_top


_HARDWARE_ENCODERS = (
    (
        "h264_nvenc",
        "NVIDIA NVENC",
        ["-preset", "p5", "-rc", "vbr", "-cq", "18", "-b:v", "0"],
    ),
    ("h264_qsv", "Intel Quick Sync", ["-preset", "medium", "-global_quality", "18"]),
    (
        "h264_amf",
        "AMD AMF",
        ["-quality", "quality", "-rc", "cqp", "-qp_i", "18", "-qp_p", "18"],
    ),
)


@lru_cache(maxsize=8)
def _probe_hardware_encoder(
    ffmpeg: str,
) -> tuple[str, str, tuple[str, ...]] | None:
    try:
        encoder_list = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    available = set()
    for line in encoder_list.stdout.splitlines():
        columns = line.split()
        if len(columns) >= 2:
            available.add(columns[1])

    for encoder, label, options in _HARDWARE_ENCODERS:
        if encoder not in available:
            continue
        probe = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.04",
            "-frames:v",
            "1",
            "-an",
            "-c:v",
            encoder,
            *options,
            "-f",
            "null",
            "-",
        ]
        try:
            result = subprocess.run(
                probe,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return encoder, label, tuple(options)
    return None


class ExportTask(QThread):
    progress = Signal(int)
    status = Signal(str)
    succeeded = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        ffmpeg: str,
        video_path: str,
        output_path: str,
        width: int,
        height: int,
        duration: float,
        segments: list[TranslationSegment],
        parent=None,
        global_font_family: str = "Microsoft YaHei UI",
        hardware_acceleration: bool = False,
        background_repair_mode: str = LOCAL_REPAIR,
        removal_mask_mode: str = RECTANGLE_MASK,
        repair_expansion_pixels: int = DEFAULT_REPAIR_EXPANSION_PIXELS,
        precomputed_references: dict[str, list] | None = None,
        before_candidate_count: int = DEFAULT_BEFORE_REFERENCE_CANDIDATES,
        after_candidate_count: int = DEFAULT_AFTER_REFERENCE_CANDIDATES,
        reference_agreement_percent: float = DEFAULT_REFERENCE_AGREEMENT_PERCENT,
        reference_pixel_delta: int = DEFAULT_REFERENCE_PIXEL_DELTA,
        similarity_settings: ImageSimilaritySettings | None = None,
    ) -> None:
        super().__init__(parent)
        self.ffmpeg = ffmpeg
        self.video_path = video_path
        self.output_path = output_path
        self.width = width
        self.height = height
        self.duration = max(0.1, duration)
        self.segments = deepcopy(segments)
        self.global_font_family = global_font_family or "Microsoft YaHei UI"
        self.hardware_acceleration = hardware_acceleration
        self.background_repair_mode = background_repair_mode
        self.removal_mask_mode = removal_mask_mode
        self.repair_expansion_pixels = normalize_repair_expansion_pixels(
            repair_expansion_pixels
        )
        self.precomputed_references = {
            overlay_id: list(found)
            for overlay_id, found in (precomputed_references or {}).items()
        }
        self.before_candidate_count = normalize_reference_candidate_count(
            before_candidate_count,
            DEFAULT_BEFORE_REFERENCE_CANDIDATES,
        )
        self.after_candidate_count = normalize_reference_candidate_count(
            after_candidate_count,
            DEFAULT_AFTER_REFERENCE_CANDIDATES,
        )
        self.similarity_settings = similarity_settings or (
            settings_from_legacy_thresholds(
                reference_agreement_percent,
                reference_pixel_delta,
            )
        )
        self._cancel_event = threading.Event()
        self._process: subprocess.Popen | None = None
        self._progress_start = 0
        self._progress_span = 99

    def _emit_frame_progress(self, percent: float) -> None:
        mapped = self._progress_start + round(
            max(0.0, min(100.0, percent)) * self._progress_span / 100
        )
        self.progress.emit(min(99, mapped))

    def cancel(self) -> None:
        self._cancel_event.set()
        if self._process and self._process.poll() is None:
            self._process.terminate()

    def _run_ffmpeg(self, command: list[str]) -> tuple[int, str]:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            if line.startswith("out_time_ms="):
                try:
                    current = int(line.split("=", 1)[1]) / 1_000_000
                    self._emit_frame_progress(current / self.duration * 100)
                except ValueError:
                    continue
        error_text = process.stderr.read() if process.stderr else ""
        return process.wait(), error_text

    def _run_frame_pipeline(
        self,
        command: list[str],
        valid_segments: list[TranslationSegment],
        references: dict,
        fps: float,
        frame_count: int,
        width: int,
        height: int,
    ) -> tuple[int, str]:
        capture = cv2.VideoCapture(self.video_path)
        if not capture.isOpened():
            return 1, "OpenCV 无法读取源视频。"

        max_workers, max_pending = _export_parallel_limits(
            width, height, os.cpu_count()
        )
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._process = process
        assert process.stdin is not None
        assert process.stderr is not None
        error_lines: list[str] = []

        def read_errors() -> None:
            try:
                for line in process.stderr:
                    error_lines.append(line.decode("utf-8", errors="replace").rstrip())
            finally:
                process.stderr.close()

        error_reader = threading.Thread(target=read_errors, daemon=True)
        error_reader.start()
        written = 0
        last_repair_status: dict[str, str] = {}

        def read_frames():
            for index in range(frame_count):
                if self._cancel_event.is_set():
                    return
                success, frame = capture.read()
                if not success:
                    return
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not np.isfinite(timestamp) or (index > 0 and timestamp <= 0):
                    timestamp = index / fps
                yield index, frame, timestamp

        def repair_export_frame(item):
            index, frame, timestamp = item
            repair_statuses: list[tuple[str, str, str, float]] = []
            frame_last_status: dict[str, str] = {}
            processed = frame
            for segment in valid_segments:
                if self._cancel_event.is_set():
                    break
                segment_end = self.duration if segment.end is None else min(
                    self.duration, segment.end
                )
                if not segment.start <= timestamp < segment_end:
                    continue
                active = [
                    box
                    for box in segment.overlays
                    if max(
                        segment.start,
                        segment.start
                        if box.start_time is None
                        else box.start_time,
                    )
                    <= timestamp
                    < min(
                        segment_end,
                        segment_end
                        if box.end_time is None
                        else box.end_time,
                    )
                ]
                if not active:
                    continue
                groups: list[tuple[tuple[str, str], list]] = []
                for box in active:
                    options = resolve_overlay_repair_options(
                        box,
                        segment,
                        self.background_repair_mode,
                        self.removal_mask_mode,
                    )
                    if groups and groups[-1][0] == options:
                        groups[-1][1].append(box)
                    else:
                        groups.append((options, [box]))
                for (repair_mode, mask_mode), boxes in groups:
                    if self._cancel_event.is_set():
                        break

                    def report_repair_status(
                        box: OverlayBox,
                        message: str,
                        frame_time: float = timestamp,
                    ) -> None:
                        if frame_last_status.get(box.overlay_id) == message:
                            return
                        frame_last_status[box.overlay_id] = message
                        source_text = " ".join(box.source_text.split())[:32]
                        repair_statuses.append(
                            (
                                box.overlay_id,
                                source_text,
                                message,
                                frame_time,
                            )
                        )

                    processed = repair_frame(
                        processed,
                        boxes,
                        repair_mode,
                        references,
                        mask_mode,
                        self.repair_expansion_pixels,
                        context_overlays=active,
                        similarity_settings=self.similarity_settings,
                        status_callback=report_repair_status,
                        cancel_check=self._cancel_event.is_set,
                    )
            return index, processed, repair_statuses

        ordered_frames = _ordered_parallel_map(
            read_frames(),
            repair_export_frame,
            max_workers=max_workers,
            max_pending=max_pending,
            cancel_check=self._cancel_event.is_set,
        )
        try:
            for index, processed, repair_statuses in ordered_frames:
                if self._cancel_event.is_set():
                    process.terminate()
                    break
                for overlay_id, source_text, message, timestamp in repair_statuses:
                    if last_repair_status.get(overlay_id) == message:
                        continue
                    last_repair_status[overlay_id] = message
                    self.status.emit(
                        f"导出 {timestamp:.2f}s："
                        f"“{source_text}”{message}"
                    )
                process.stdin.write(np.ascontiguousarray(processed).tobytes())
                written += 1
                if index % max(1, round(fps / 2)) == 0:
                    self._emit_frame_progress(
                        index / max(1, frame_count) * 100
                    )
        except (BrokenPipeError, OSError) as exc:
            error_lines.append(f"FFmpeg 输入管道中断：{exc}")
        except Exception:
            process.terminate()
            raise
        finally:
            ordered_frames.close()
            capture.release()
            try:
                process.stdin.close()
            except OSError:
                pass

        code = process.wait()
        self._process = None
        error_reader.join(timeout=2)
        if self._cancel_event.is_set():
            return 130, "导出已取消。"
        if written == 0 and code == 0:
            return 1, "视频中没有可处理的视频帧。"
        return code, "\n".join(error_lines)

    def run(self) -> None:
        if not self.ffmpeg or not Path(self.ffmpeg).is_file():
            self.failed.emit("找不到 FFmpeg。请在设置中指定 ffmpeg.exe 的路径。")
            return
        extension = Path(self.output_path).suffix.lower()
        if extension not in {".mp4", ".mkv", ".mov"}:
            self.failed.emit("不支持的导出格式，请选择 MP4、MKV 或 MOV。")
            return

        overlays = [
            (segment, box)
            for segment in self.segments
            for box in segment.overlays
        ]
        if not overlays:
            self.failed.emit("当前项目没有可导出的覆盖框。")
            return

        video_encoder = "libx264"
        video_encoder_options = ["-preset", "medium", "-crf", "18"]
        hardware_encoder = None
        if self.hardware_acceleration:
            self.status.emit("正在检测可用硬件编码器…")
            hardware_encoder = _probe_hardware_encoder(self.ffmpeg)
            if hardware_encoder:
                video_encoder, label, options = hardware_encoder
                video_encoder_options = list(options)
                self.status.emit(f"已启用硬件加速：{label}")
            else:
                self.status.emit("未检测到可用硬件编码器，改用 CPU 编码。")

        try:
            with tempfile.TemporaryDirectory(prefix="mvt_export_") as folder:
                temp = Path(folder)
                capture = cv2.VideoCapture(self.video_path)
                if not capture.isOpened():
                    self.failed.emit("无法读取源视频，请检查视频文件是否完整。")
                    return
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                capture.release()
                if not np.isfinite(fps) or fps <= 0:
                    fps = 25.0
                if width <= 0 or height <= 0:
                    width, height = self.width, self.height
                frame_count = max(1, round(self.duration * fps))
                if source_frames > 0:
                    frame_count = min(frame_count, source_frames)

                valid_segments = []
                for segment in self.segments:
                    end = self.duration if segment.end is None else min(
                        self.duration, segment.end
                    )
                    if segment.overlays and end > max(0.0, segment.start):
                        valid_segments.append(segment)
                if not valid_segments:
                    self.failed.emit("没有有效时间段可以导出。")
                    return

                if any(
                    box.text_color is None
                    for segment in valid_segments
                    for box in segment.overlays
                ):
                    style_capture = cv2.VideoCapture(self.video_path)
                    for segment in valid_segments:
                        style_capture.set(
                            cv2.CAP_PROP_POS_MSEC,
                            max(0.0, segment.start) * 1000,
                        )
                        success, style_frame = style_capture.read()
                        if not success:
                            continue
                        if (
                            style_frame.shape[1] != width
                            or style_frame.shape[0] != height
                        ):
                            style_frame = cv2.resize(style_frame, (width, height))
                        for box in segment.overlays:
                            if box.text_color is not None:
                                continue
                            source_x, source_y, source_width, source_height = (
                                box.source_rect
                            )
                            x0 = max(0, round(source_x * width))
                            y0 = max(0, round(source_y * height))
                            x1 = min(
                                width,
                                round((source_x + source_width) * width),
                            )
                            y1 = min(
                                height,
                                round((source_y + source_height) * height),
                            )
                            box.text_color, _ = estimate_text_style(
                                style_frame,
                                x0,
                                y0,
                                x1,
                                y1,
                            )
                    style_capture.release()

                references = {}
                scene_boxes = [
                    (segment, box)
                    for segment in valid_segments
                    for box in segment.overlays
                    if resolve_overlay_repair_options(
                        box,
                        segment,
                        self.background_repair_mode,
                        self.removal_mask_mode,
                    )[0]
                    == SCENE_FRAME_REPAIR
                ]
                if scene_boxes:
                    self._progress_start = 20
                    self._progress_span = 79
                    self.status.emit("正在查找附近可复用的干净画面…")
                    completed_boxes = 0
                    total_boxes = len(scene_boxes)
                    self.progress.emit(0)
                    for segment, box in scene_boxes:
                        if self._cancel_event.is_set():
                            self.cancelled.emit()
                            return
                        if box.overlay_id in self.precomputed_references:
                            references[box.overlay_id] = (
                                self.precomputed_references[box.overlay_id]
                            )
                            completed_boxes += 1
                            self.progress.emit(
                                round(completed_boxes / total_boxes * 20)
                            )
                            continue
                        _, mask_mode = resolve_overlay_repair_options(
                            box,
                            segment,
                            self.background_repair_mode,
                            self.removal_mask_mode,
                        )
                        self.status.emit(
                            f"正在优先检查文字出现前的干净帧 "
                            f"({completed_boxes + 1}/{total_boxes})…"
                        )
                        box_progress_base = completed_boxes

                        def update_reference_progress(
                            current: int,
                            total: int,
                            base: int = box_progress_base,
                        ) -> None:
                            fraction = base + current / max(1, total)
                            self.progress.emit(
                                min(20, round(fraction / total_boxes * 20))
                            )

                        before_references = find_neighbor_references(
                            self.video_path,
                            segment,
                            box,
                            width,
                            height,
                            self.duration,
                            initialize_ocr=True,
                            progress_callback=update_reference_progress,
                            mask_mode=mask_mode,
                            expansion_pixels=self.repair_expansion_pixels,
                            include_before=True,
                            include_after=False,
                            before_candidate_count=self.before_candidate_count,
                            after_candidate_count=self.after_candidate_count,
                            cancel_check=self._cancel_event.is_set,
                        )
                        if self._cancel_event.is_set():
                            self.cancelled.emit()
                            return
                        box_start = max(
                            segment.start,
                            segment.start
                            if box.start_time is None
                            else box.start_time,
                        )
                        current_capture = cv2.VideoCapture(self.video_path)
                        current_frame = None
                        if current_capture.isOpened():
                            current_capture.set(
                                cv2.CAP_PROP_POS_MSEC,
                                box_start * 1000,
                            )
                            success, sampled_frame = current_capture.read()
                            if success:
                                current_frame = sampled_frame
                        current_capture.release()
                        if current_frame is not None and (
                            current_frame.shape[1] != width
                            or current_frame.shape[0] != height
                        ):
                            current_frame = cv2.resize(
                                current_frame,
                                (width, height),
                            )
                        active_overlays = [
                            candidate
                            for candidate in segment.overlays
                            if (
                                candidate.start_time is None
                                or candidate.start_time <= box_start
                            )
                            and (
                                candidate.end_time is None
                                or box_start < candidate.end_time
                            )
                        ]
                        before_is_suitable = (
                            current_frame is not None
                            and select_suitable_reference(
                                current_frame,
                                box,
                                before_references,
                                active_overlays,
                                mask_mode,
                                self.repair_expansion_pixels,
                                similarity_settings=self.similarity_settings,
                            )
                            is not None
                        )
                        if before_is_suitable:
                            references[box.overlay_id] = before_references
                            self.status.emit(
                                f"{box_start:.2f}s：前帧参考适合文字出现时的背景；"
                                "导出时仍逐帧复核，不匹配会回退邻近修复。"
                            )
                        else:
                            self.status.emit(
                                f"{box_start:.2f}s：前帧参考不适合文字出现时的背景，"
                                "正在查找文字结束后的后帧…"
                            )
                            references[box.overlay_id] = (
                                find_neighbor_references(
                                    self.video_path,
                                    segment,
                                    box,
                                    width,
                                    height,
                                    self.duration,
                                    initialize_ocr=True,
                                    progress_callback=update_reference_progress,
                                    mask_mode=mask_mode,
                                    expansion_pixels=self.repair_expansion_pixels,
                                    include_before=False,
                                    include_after=True,
                                    before_candidate_count=self.before_candidate_count,
                                    after_candidate_count=self.after_candidate_count,
                                    cancel_check=self._cancel_event.is_set,
                                )
                            )
                            if self._cancel_event.is_set():
                                self.cancelled.emit()
                                return
                            self.status.emit(
                                f"后帧搜索完成：找到 "
                                f"{len(references[box.overlay_id])} 个候选；"
                                "导出时逐帧复核，不匹配会回退邻近修复。"
                            )
                        completed_boxes += 1
                        self.progress.emit(
                            round(completed_boxes / total_boxes * 20)
                        )
                else:
                    self._progress_start = 0
                    self._progress_span = 99
                command = [
                    self.ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    self.video_path,
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-video_size",
                    f"{width}x{height}",
                    "-framerate",
                    f"{fps:.8f}",
                    "-i",
                    "pipe:0",
                ]
                filter_parts: list[str] = []
                previous = "[1:v:0]"
                input_index = 2
                text_index = 0
                for segment in valid_segments:
                    start = max(0.0, segment.start)
                    end = self.duration if segment.end is None else min(
                        self.duration, segment.end
                    )
                    for box in segment.overlays:
                        repair_mode, _ = resolve_overlay_repair_options(
                            box,
                            segment,
                            self.background_repair_mode,
                            self.removal_mask_mode,
                        )
                        if (
                            not _single_line_text(box.translated_text)
                            and repair_mode != TEXTBOX_FILL
                        ):
                            continue
                        overlay_start = max(
                            start,
                            start
                            if box.start_time is None
                            else box.start_time,
                        )
                        overlay_end = min(
                            end,
                            end if box.end_time is None else box.end_time,
                        )
                        if overlay_end <= overlay_start:
                            continue
                        text_index += 1
                        image_path = temp / f"overlay_{text_index:04}.png"
                        x, y = _create_overlay_png(
                            box,
                            width,
                            height,
                            image_path,
                            self.global_font_family,
                            None,
                        )
                        command.extend(
                            [
                                "-loop",
                                "1",
                                "-framerate",
                                f"{fps:.8f}",
                                "-i",
                                str(image_path),
                            ]
                        )
                        output_label = f"[v{text_index}]"
                        enable = (
                            f"gte(t,{overlay_start:.3f})"
                            f"*lt(t,{overlay_end:.3f})"
                        )
                        filter_parts.append(
                            f"{previous}[{input_index}:v:0]"
                            f"overlay={x}:{y}:enable='{enable}'{output_label}"
                        )
                        previous = output_label
                        input_index += 1

                if filter_parts:
                    command.extend(
                        [
                            "-filter_complex",
                            ";".join(filter_parts),
                            "-map",
                            previous,
                        ]
                    )
                else:
                    command.extend(["-map", "1:v:0"])
                command.extend(["-map", "0:a?"])
                video_options_start = len(command)
                command.extend(["-c:v", video_encoder, *video_encoder_options])
                command.extend(
                    [
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-t",
                        f"{self.duration:.3f}",
                    ]
                )
                if extension in {".mp4", ".mov"}:
                    command.extend(["-movflags", "+faststart"])
                command.append(self.output_path)

                if self._cancel_event.is_set():
                    self.cancelled.emit()
                    return
                code, error_text = self._run_frame_pipeline(
                    command,
                    valid_segments,
                    references,
                    fps,
                    frame_count,
                    width,
                    height,
                )
                if self._cancel_event.is_set():
                    Path(self.output_path).unlink(missing_ok=True)
                    self.cancelled.emit()
                    return
                if code != 0 and hardware_encoder:
                    self.status.emit("硬件编码失败，正在切换 CPU 重试…")
                    self.progress.emit(self._progress_start)
                    fallback_command = command.copy()
                    audio_options_start = fallback_command.index(
                        "-c:a", video_options_start
                    )
                    fallback_command[video_options_start:audio_options_start] = [
                        "-c:v",
                        "libx264",
                        "-preset",
                        "medium",
                        "-crf",
                        "18",
                    ]
                    code, error_text = self._run_frame_pipeline(
                        fallback_command,
                        valid_segments,
                        references,
                        fps,
                        frame_count,
                        width,
                        height,
                    )
                if self._cancel_event.is_set():
                    Path(self.output_path).unlink(missing_ok=True)
                    self.cancelled.emit()
                    return
                if code != 0:
                    detail = error_text.strip().splitlines()
                    self.failed.emit(
                        "FFmpeg 导出失败。\n"
                        + ("\n".join(detail[-8:]) if detail else f"退出代码：{code}")
                    )
                    return
                self.progress.emit(100)
                self.succeeded.emit(self.output_path)
        except Exception as exc:
            self.failed.emit(f"导出失败：{exc}")
