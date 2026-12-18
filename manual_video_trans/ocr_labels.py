import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter

LABEL_SEPARATOR = "|"
OcrLabel = tuple[
    QRectF,
    str,
    tuple[tuple[str, bool], ...],
    tuple[int, int, int] | None,
]


def format_ocr_metrics(
    contrast: float | None,
    confidence_percent: float,
    text_height_px: float,
    contrast_passed: bool,
    confidence_passed: bool,
    height_passed: bool,
    heartbeat: int | None = None,
) -> tuple[tuple[str, bool], ...]:
    metrics = (
        (
            "未测" if contrast is None else str(math.floor(contrast + 0.5)),
            contrast_passed if contrast is not None else False,
        ),
        (f"{math.floor(confidence_percent + 0.5)}%", confidence_passed),
        (str(math.floor(text_height_px + 0.5)), height_passed),
    )
    if heartbeat is None:
        return metrics
    return metrics + ((str(max(1, min(255, int(heartbeat)))), True),)


def deduplicate_ocr_labels(labels: list[OcrLabel]) -> list[OcrLabel]:
    unique: list[OcrLabel] = []
    for label in labels:
        rect, source_text = label[:2]
        text_key = "".join(source_text.casefold().split())
        if not text_key:
            unique.append(label)
            continue

        duplicate = False
        for existing_label in unique:
            existing_rect, existing_text = existing_label[:2]
            if "".join(existing_text.casefold().split()) != text_key:
                continue
            intersection = rect.intersected(existing_rect)
            if intersection.isEmpty():
                continue
            intersection_area = intersection.width() * intersection.height()
            union_area = (
                rect.width() * rect.height()
                + existing_rect.width() * existing_rect.height()
                - intersection_area
            )
            if union_area > 0 and intersection_area / union_area >= 0.65:
                duplicate = True
                break
        if not duplicate:
            unique.append(label)
    return unique


def resolve_ocr_label_placements(
    target: QRectF,
    rects: list[QRectF],
) -> list[str]:
    font = QFont("Microsoft YaHei UI")
    font.setPixelSize(11)
    label_height = QFontMetrics(font).height() + 4
    placements = ["auto"] * len(rects)
    ordered = sorted(range(len(rects)), key=lambda index: rects[index].top())

    for upper_index, lower_index in zip(ordered, ordered[1:]):
        upper = rects[upper_index]
        lower = rects[lower_index]
        overlaps_horizontally = (
            upper.left() < lower.right()
            and lower.left() < upper.right()
        )
        upper_label_top = max(
            target.top(),
            upper.top() - label_height - 2,
        )
        lower_label_top = max(
            target.top(),
            lower.top() - label_height - 2,
        )
        labels_overlap = lower_label_top < upper_label_top + label_height
        if (
            lower.top() > upper.top()
            and overlaps_horizontally
            and labels_overlap
        ):
            if placements[upper_index] == "below":
                placements[lower_index] = "above"
            else:
                placements[upper_index] = "above"
                placements[lower_index] = "below"

    return placements


def paint_ocr_label(
    painter: QPainter,
    target: QRectF,
    rect: QRectF,
    source_text: str,
    values: tuple[tuple[str, bool], ...] = (),
    placement: str = "auto",
    source_color: tuple[int, int, int] | None = None,
) -> None:
    if target.isEmpty():
        return

    source_text = " ".join(source_text.split())
    font = QFont("Microsoft YaHei UI")
    font.setPixelSize(11)
    while font.pixelSize() > 8:
        metrics = QFontMetrics(font)
        suffix_width = sum(
            metrics.horizontalAdvance(value) for value, _passed in values
        )
        suffix_width += metrics.horizontalAdvance(LABEL_SEPARATOR) * len(values)
        if suffix_width + 2 <= target.width():
            break
        font.setPixelSize(font.pixelSize() - 1)

    metrics = QFontMetrics(font)
    padding = 1
    available_width = max(0, int(target.width()) - padding * 2)
    suffix_width = sum(
        metrics.horizontalAdvance(value) for value, _passed in values
    )
    suffix_width += metrics.horizontalAdvance(LABEL_SEPARATOR) * len(values)
    visible_source = metrics.elidedText(
        source_text,
        Qt.TextElideMode.ElideRight,
        max(0, available_width - suffix_width),
    )
    color = (
        QColor(*(max(0, min(255, int(channel))) for channel in source_color))
        if source_color is not None
        else QColor("#ffffff")
    )
    parts = [(visible_source, color)]
    for value, passed in values:
        parts.append((LABEL_SEPARATOR, QColor("#c5ccd5")))
        parts.append((value, QColor("#4ade80" if passed else "#ff6b72")))

    label_width = min(
        target.width(),
        sum(metrics.horizontalAdvance(text) for text, _color in parts)
        + padding * 2,
    )
    label_height = metrics.height() + 4
    label_x = min(
        max(target.left(), rect.left()),
        max(target.left(), target.right() - label_width),
    )
    label_y = rect.top() - label_height - 2
    if placement == "above":
        label_y = max(target.top(), label_y)
    elif placement == "below":
        label_y = min(target.bottom() - label_height, rect.bottom() + 2)
    else:
        if label_y < target.top():
            label_y = rect.bottom() + 2
        if label_y + label_height > target.bottom():
            label_y = max(target.top(), target.bottom() - label_height)

    painter.fillRect(
        QRectF(label_x, label_y, label_width, label_height),
        QColor(70, 80, 96, 150),
    )
    painter.setFont(font)
    cursor_x = label_x + padding
    for text, color in parts:
        text_width = metrics.horizontalAdvance(text)
        painter.setPen(color)
        painter.drawText(
            QRectF(
                cursor_x,
                label_y + 2,
                text_width + 1,
                metrics.height(),
            ),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            text,
        )
        cursor_x += text_width
