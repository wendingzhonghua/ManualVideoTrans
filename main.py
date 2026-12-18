import ctypes
import os
import sys


def _show_startup_error(error: Exception) -> None:
    message = (
        "ManualVideoTrans 启动失败。\n\n"
        f"{type(error).__name__}: {error}"
    )
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        if QApplication.instance() is not None:
            QMessageBox.critical(None, "启动失败", message)
            return
    except Exception:
        pass

    if os.name == "nt":
        ctypes.windll.user32.MessageBoxW(None, message, "ManualVideoTrans", 0x10)
    else:
        print(message, file=sys.stderr)


def _run_application() -> int:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from manual_video_trans.app import MainWindow
    from manual_video_trans.ui_theme import apply_dark_dialog_theme

    QApplication.setAttribute(
        Qt.ApplicationAttribute.AA_DontUseNativeDialogs,
        True,
    )
    app = QApplication(sys.argv)
    app.setApplicationName("ManualVideoTrans")
    app.setOrganizationName("ManualVideoTrans")
    apply_dark_dialog_theme(app)
    window = MainWindow()
    window.showMaximized()
    return app.exec()


def main() -> int:
    try:
        return _run_application()
    except Exception as error:
        _show_startup_error(error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
