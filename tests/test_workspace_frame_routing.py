import unittest

from manual_video_trans.workspace_frames import route_frame_to_workspace


class FrameTarget:
    def __init__(self):
        self.frames = []

    def set_frame(self, *args):
        self.frames.append(args)


class WorkspaceFrameRoutingTests(unittest.TestCase):
    def setUp(self):
        self.manual_source = FrameTarget()
        self.manual_preview = FrameTarget()
        self.removal = FrameTarget()
        self.merge = FrameTarget()
        self.image = object()

    def route(self, workspace, removal_scan_active=False):
        route_frame_to_workspace(
            workspace,
            self.image,
            12.5,
            self.manual_source,
            self.manual_preview,
            self.removal,
            self.merge,
            removal_scan_active,
        )

    def test_removal_frames_do_not_update_manual_or_merge_canvases(self):
        self.route("removal")

        self.assertEqual(self.manual_source.frames, [])
        self.assertEqual(self.manual_preview.frames, [])
        self.assertEqual(self.removal.frames, [(self.image, 12.5)])
        self.assertEqual(self.merge.frames, [])

    def test_manual_frames_only_update_manual_canvases(self):
        self.route("manual")

        self.assertEqual(self.manual_source.frames, [(self.image,)])
        self.assertEqual(self.manual_preview.frames, [(self.image,)])
        self.assertEqual(self.removal.frames, [])
        self.assertEqual(self.merge.frames, [])

    def test_merge_frames_only_update_merge_canvas(self):
        self.route("merge")

        self.assertEqual(self.manual_source.frames, [])
        self.assertEqual(self.manual_preview.frames, [])
        self.assertEqual(self.removal.frames, [])
        self.assertEqual(self.merge.frames, [(self.image, 12.5)])

    def test_removal_scan_frames_are_not_sent_to_preview_canvas(self):
        self.route("removal", removal_scan_active=True)

        self.assertEqual(self.manual_source.frames, [])
        self.assertEqual(self.manual_preview.frames, [])
        self.assertEqual(self.removal.frames, [])
        self.assertEqual(self.merge.frames, [])


if __name__ == "__main__":
    unittest.main()
