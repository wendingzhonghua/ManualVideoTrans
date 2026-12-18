import tempfile
import unittest
from pathlib import Path

from manual_video_trans.removal_batch import RemovalBatchQueue


class RemovalBatchQueueTests(unittest.TestCase):
    def test_add_accepts_supported_files_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first.mp4"
            second = Path(folder) / "second.mkv"
            unsupported = Path(folder) / "notes.txt"
            first.touch()
            second.touch()
            unsupported.touch()

            queue = RemovalBatchQueue()
            added, rejected = queue.add(
                [str(first), str(second), str(first), str(unsupported)]
            )

            self.assertEqual(added, [str(first.resolve()), str(second.resolve())])
            self.assertEqual(rejected, [str(first), str(unsupported)])
            self.assertEqual(queue.current_path, str(first.resolve()))

    def test_completion_tracks_export_skip_and_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name in ("one.mp4", "two.mp4", "three.mp4"):
                path = Path(folder) / name
                path.touch()
                paths.append(str(path))

            queue = RemovalBatchQueue()
            queue.add(paths)
            self.assertTrue(queue.start())

            self.assertEqual(queue.complete_current("exported"), paths[0])
            self.assertEqual(queue.complete_current("skipped"), paths[1])
            self.assertEqual(
                queue.complete_current("failed", "scan failed"),
                paths[2],
            )

            self.assertFalse(queue.active)
            self.assertEqual(queue.total_count, 3)
            self.assertEqual(queue.completed_count, 3)
            self.assertEqual(queue.exported_count, 1)
            self.assertEqual(queue.skipped_count, 1)
            self.assertEqual(queue.failures, [(paths[2], "scan failed")])

    def test_paused_queue_can_resume_and_accept_more_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first.mp4"
            second = Path(folder) / "second.mp4"
            third = Path(folder) / "third.mp4"
            for path in (first, second, third):
                path.touch()

            queue = RemovalBatchQueue()
            queue.add([str(first), str(second)])
            queue.start()
            queue.pause()

            added, rejected = queue.add([str(third)])
            self.assertEqual(added, [str(third.resolve())])
            self.assertFalse(rejected)
            self.assertEqual(queue.total_count, 3)
            self.assertTrue(queue.start(resume=True))
            self.assertEqual(queue.current_path, str(first.resolve()))
            self.assertEqual(queue.total_count, 3)

    def test_remove_one_path_keeps_remaining_order_and_updates_current(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name in ("one.mp4", "two.mp4", "three.mp4"):
                path = Path(folder) / name
                path.touch()
                paths.append(str(path.resolve()))

            queue = RemovalBatchQueue()
            queue.add(paths)

            self.assertTrue(queue.remove(paths[1]))
            self.assertEqual(queue.pending_paths, [paths[0], paths[2]])
            self.assertEqual(queue.current_path, paths[0])
            self.assertFalse(queue.remove(str(Path(folder) / "missing.mp4")))

            self.assertTrue(queue.remove(paths[0]))
            self.assertEqual(queue.current_path, paths[2])

    def test_active_queue_rejects_removing_an_item(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name in ("one.mp4", "two.mp4", "three.mp4"):
                path = Path(folder) / name
                path.touch()
                paths.append(str(path.resolve()))
            queue = RemovalBatchQueue()
            queue.add(paths)
            queue.start()

            self.assertFalse(queue.remove(paths[0]))
            self.assertTrue(queue.remove(paths[1]))
            self.assertEqual(queue.pending_paths, [paths[0], paths[2]])
            self.assertEqual(queue.current_path, paths[0])
            self.assertEqual(queue.total_count, 2)

    def test_removing_paused_current_item_keeps_remaining_queue_resumable(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name in ("one.mp4", "two.mp4"):
                path = Path(folder) / name
                path.touch()
                paths.append(str(path.resolve()))
            queue = RemovalBatchQueue()
            queue.add(paths)
            queue.start()
            queue.pause()

            self.assertTrue(queue.remove(paths[0]))
            self.assertTrue(queue.paused)
            self.assertEqual(queue.current_path, paths[1])
            self.assertEqual(queue.total_count, 1)
            self.assertTrue(queue.start(resume=True))
            self.assertEqual(queue.current_path, paths[1])

    def test_cancel_stops_queue_without_advancing_current_item(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first.mp4"
            second = Path(folder) / "second.mp4"
            first.touch()
            second.touch()

            queue = RemovalBatchQueue()
            queue.add([str(first), str(second)])
            queue.start()
            queue.request_cancel()

            self.assertTrue(queue.cancel_requested)
            self.assertEqual(queue.current_path, str(first.resolve()))
            queue.finish_cancel()
            self.assertFalse(queue.active)
            self.assertFalse(queue.paused)
            self.assertEqual(len(queue.pending_paths), 2)


if __name__ == "__main__":
    unittest.main()
