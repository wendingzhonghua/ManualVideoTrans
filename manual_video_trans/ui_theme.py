from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


DIALOG_STYLESHEET = """
QDialog, QMessageBox, QFileDialog, QColorDialog, QProgressDialog {
    background-color: #151b24;
    color: #e7edf5;
}
QDialog QLabel, QMessageBox QLabel, QFileDialog QLabel, QColorDialog QLabel,
QProgressDialog QLabel {
    background: transparent;
    color: #e7edf5;
}
QMessageBox QTextEdit, QPlainTextEdit, QLineEdit, QComboBox, QSpinBox,
QDoubleSpinBox, QKeySequenceEdit, QFontComboBox {
    background-color: #0f151d;
    color: #e7edf5;
    border: 1px solid #354154;
    border-radius: 5px;
    padding: 5px;
}
QFileDialog QTreeView, QFileDialog QListView, QFileDialog QTableView {
    background-color: #0f151d;
    alternate-background-color: #151b24;
    color: #e7edf5;
    selection-background-color: #238f83;
    selection-color: #ffffff;
    outline: none;
}
QFileDialog QTreeView::item:selected,
QFileDialog QListView::item:selected,
QFileDialog QTableView::item:selected {
    background-color: #238f83;
    color: #ffffff;
}
QFileDialog QTreeView::item:selected:!active,
QFileDialog QListView::item:selected:!active,
QFileDialog QTableView::item:selected:!active {
    background-color: #246b68;
    color: #ffffff;
}
QFileDialog QHeaderView::section {
    background-color: #1b2431;
    color: #c8d3e0;
    border: 1px solid #354154;
    padding: 5px;
}
QAbstractItemView {
    background-color: #0f151d;
    color: #e7edf5;
    selection-background-color: #238f83;
    selection-color: #ffffff;
    outline: none;
}
QAbstractItemView::item:selected {
    background-color: #238f83;
    color: #ffffff;
}
QAbstractItemView::item:selected:!active {
    background-color: #246b68;
    color: #ffffff;
}
QDialogButtonBox QPushButton, QMessageBox QPushButton, QFileDialog QPushButton,
QColorDialog QPushButton, QProgressDialog QPushButton {
    background-color: #202936;
    color: #e5edf7;
    border: 1px solid #526174;
    border-radius: 6px;
    padding: 6px 14px;
    min-width: 64px;
}
QDialogButtonBox QPushButton:hover, QMessageBox QPushButton:hover,
QFileDialog QPushButton:hover, QColorDialog QPushButton:hover,
QProgressDialog QPushButton:hover {
    background-color: #2a3544;
    border-color: #45c9b6;
}
QProgressBar {
    background-color: #0f151d;
    color: #e7edf5;
    border: 1px solid #354154;
    border-radius: 4px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #238f83;
    border-radius: 3px;
}
"""


def apply_dark_dialog_theme(app: QApplication) -> None:
    palette = app.palette()
    for role, color in (
        (QPalette.ColorRole.Window, "#151b24"),
        (QPalette.ColorRole.WindowText, "#e7edf5"),
        (QPalette.ColorRole.Base, "#0f151d"),
        (QPalette.ColorRole.AlternateBase, "#151b24"),
        (QPalette.ColorRole.Text, "#e7edf5"),
        (QPalette.ColorRole.Button, "#202936"),
        (QPalette.ColorRole.ButtonText, "#e5edf7"),
        (QPalette.ColorRole.Highlight, "#238f83"),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.ToolTipBase, "#151b24"),
        (QPalette.ColorRole.ToolTipText, "#e7edf5"),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(DIALOG_STYLESHEET)
