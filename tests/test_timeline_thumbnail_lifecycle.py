import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from manual_video_trans.timeline import TimelineWidget, _ThumbnailTask


class _ClosedCapture:
    def isOpened(self):
        return False

    def release(self):
        pass


class TimelineThumbnailLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_worker_signal_survives_timeline_destruction(self):
        widget = TimelineWidget()
        destroyed = []
        widget.destroyed.connect(lambda *_: destroyed.append(True))
        task = _ThumbnailTask("", 1, ())
        signal_bus = task.signals
        results = []

        def record_finished(*args):
            results.append(args)

        signal_bus.finished.connect(record_finished)
        self.assertIs(signal_bus.parent(), self.app)

        widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertTrue(destroyed)

        try:
            with patch(
                "manual_video_trans.timeline.cv2.VideoCapture",
                return_value=_ClosedCapture(),
            ):
                task.run()
        finally:
            signal_bus.finished.disconnect(record_finished)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0], (1, task.task_id, {}))


if __name__ == "__main__":
    unittest.main()
