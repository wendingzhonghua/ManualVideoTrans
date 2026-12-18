import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDoubleSpinBox

from manual_video_trans.subtitle import SubtitleCue, SubtitleDocument
from manual_video_trans.workspaces import SubtitleMergePage


class SubtitleDeleteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.page = SubtitleMergePage()
        self.first = SubtitleCue(0, 2, "first")
        self.second = SubtitleCue(2, 4, "second")
        self.page.document = SubtitleDocument(cues=[self.first, self.second])
        self.page._refresh_canvas()
        self.page.show()
        self.app.processEvents()

    def tearDown(self):
        self.page.close()

    def test_delete_key_removes_only_selected_subtitle_and_is_undoable(self):
        self.page.canvas.selected_id = self.first.cue_id
        self.page.canvas.setFocus()

        QTest.keyClick(self.page.canvas, Qt.Key.Key_Delete)

        self.assertEqual(
            [cue.cue_id for cue in self.page.document.cues],
            [self.second.cue_id],
        )
        self.assertTrue(self.page.undo_button.isEnabled())

        self.page.undo()
        self.assertEqual(
            [cue.cue_id for cue in self.page.document.cues],
            [self.first.cue_id, self.second.cue_id],
        )

        self.page.redo()
        self.assertEqual(
            [cue.cue_id for cue in self.page.document.cues],
            [self.second.cue_id],
        )

    def test_delete_key_without_selection_keeps_subtitles(self):
        control = self.page.global_bold_stroke
        self.assertIsInstance(control, QDoubleSpinBox)
        self.assertEqual(
            control.buttonSymbols(),
            QDoubleSpinBox.ButtonSymbols.UpDownArrows,
        )
        self.assertEqual(control.minimum(), 0.0)
        self.assertEqual(control.maximum(), 10.0)
        self.assertEqual(control.singleStep(), 1.0)
        self.assertEqual(control.decimals(), 2)

        self.page.canvas.setFocus()

        QTest.keyClick(self.page.canvas, Qt.Key.Key_Delete)

        self.assertEqual(len(self.page.document.cues), 2)


if __name__ == "__main__":
    unittest.main()
