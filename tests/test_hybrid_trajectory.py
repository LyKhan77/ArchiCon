from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from room_reconstruction import hybrid_trajectory


class LadderTests(unittest.TestCase):
    def test_ladder_starts_at_8_and_stops_after_16(self):
        self.assertEqual(hybrid_trajectory.FIRST_INTERVAL, 8)
        self.assertEqual(hybrid_trajectory.next_interval(8), 16)
        self.assertIsNone(hybrid_trajectory.next_interval(16))

    def test_allocator_cap_leaves_room_for_the_cuda_context(self):
        total = 16 * 1024**3
        fraction = hybrid_trajectory.allocator_fraction(14, 600 * 1024**2, total)
        self.assertAlmostEqual(fraction * total + 600 * 1024**2, 14 * 1024**3)
        with self.assertRaises(ValueError):
            hybrid_trajectory.allocator_fraction(14, 14 * 1024**3, total)


class ImageTests(unittest.TestCase):
    def test_images_follow_the_manifest_and_stay_inside_the_audit(self):
        with TemporaryDirectory() as tmp:
            audit = Path(tmp) / 'audit'; (audit / 'frames').mkdir(parents=True)
            for name in ('a.jpg', 'b.jpg'):
                (audit / 'frames' / name).write_bytes(b'jpg')
            manifest = dict(frames=[dict(frame_id='f2', image_path='frames/b.jpg'),
                                    dict(frame_id='f1', image_path='frames/a.jpg')])
            self.assertEqual([p.name for p in hybrid_trajectory.trajectory_images(audit, manifest)], ['b.jpg', 'a.jpg'])
            manifest['frames'][0]['image_path'] = '../x.jpg'
            (Path(tmp) / 'x.jpg').write_bytes(b'jpg')
            with self.assertRaises(ValueError):
                hybrid_trajectory.trajectory_images(audit, manifest)

    def test_missing_or_duplicate_images_are_refused(self):
        with TemporaryDirectory() as tmp:
            audit = Path(tmp); (audit / 'frames').mkdir(); (audit / 'frames' / 'a.jpg').write_bytes(b'jpg')
            for rows in ([dict(frame_id='f1', image_path='frames/missing.jpg')],
                         [dict(frame_id='f1', image_path='frames/a.jpg'), dict(frame_id='f2', image_path='frames/a.jpg')]):
                with self.assertRaises(ValueError):
                    hybrid_trajectory.trajectory_images(audit, dict(frames=rows))

    def test_prediction_names_must_match_audited_images(self):
        images = [Path('a/f1.jpg'), Path('a/f2.jpg')]
        hybrid_trajectory.check_prediction_names(['f1.jpg', 'f2.jpg'], images)
        for names in (['f1.jpg'], ['f1.jpg', 'f1.jpg'], ['f2.jpg', 'f1.jpg']):
            with self.assertRaises(ValueError):
                hybrid_trajectory.check_prediction_names(names, images)


class FrameLoadingTests(unittest.TestCase):
    def test_frames_load_in_small_batches_in_order(self):
        batches = []
        def load(paths):
            batches.append(len(paths))
            return np.stack([np.full((3, 2, 2), float(p), np.float32) for p in paths])
        frames = hybrid_trajectory.load_frames([str(k) for k in range(40)], load, np.empty)
        self.assertEqual(batches, [16, 16, 8])  # the vendor loader holds ~3x its batch in host RAM
        np.testing.assert_array_equal(frames[:, 0, 0, 0], np.arange(40))

    def test_frames_of_different_sizes_are_refused(self):
        sizes = iter([4, 6])
        def load(paths):
            return np.zeros((len(paths), 3, next(sizes), 4))
        with self.assertRaisesRegex(ValueError, 'size'):
            hybrid_trajectory.load_frames([str(k) for k in range(20)], load, np.empty)


if __name__ == '__main__':
    unittest.main()
