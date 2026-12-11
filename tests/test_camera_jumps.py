import unittest
from types import SimpleNamespace

import numpy as np

from room_reconstruction import camera_jumps


def walk(count=40, seed=0):
    """(times, centres) of a steady walk along x: 0.4 s between frames, about 0.1 units per step."""
    rng = np.random.default_rng(seed)
    times = np.cumsum(rng.uniform(.3, .5, count))
    return times, np.c_[np.cumsum(rng.uniform(.08, .12, count)), np.zeros(count), np.zeros(count)]


class MisplacedTests(unittest.TestCase):
    def test_a_steady_walk_has_no_misplaced_frames(self):
        self.assertFalse(camera_jumps.misplaced(*walk()).any())

    def test_a_stretch_at_ten_times_the_scale_is_misplaced(self):
        # lantai2, 56.8-68.9 s: false matches tied 40 frames to the rest at ten times its scale.
        times, centres = walk()
        centres[15:25] = centres[15] * [1, 1, 1] + [0, 3, 0] + 10 * (centres[15:25] - centres[15])
        self.assertEqual(np.flatnonzero(camera_jumps.misplaced(times, centres)).tolist(), list(range(15, 25)))

    def test_a_misplaced_stretch_at_the_end_is_found(self):
        times, centres = walk()
        centres[35:] = centres[35] + [0, 5, 0] + 10 * (centres[35:] - centres[35])
        self.assertEqual(np.flatnonzero(camera_jumps.misplaced(times, centres)).tolist(), list(range(35, 40)))

    def test_a_gap_in_the_recording_is_not_a_jump(self):
        times, centres = walk()
        times[20:] += 30; centres[20:] += [8, 0, 0]
        self.assertFalse(camera_jumps.misplaced(times, centres).any())

    def test_frames_at_the_same_moment_do_not_divide_by_zero(self):
        times, centres = walk(); times[11] = times[10]
        self.assertEqual(len(camera_jumps.misplaced(times, centres)), 40)


class DropTests(unittest.TestCase):
    def test_misplaced_frames_leave_the_model(self):
        times, centres = walk(); centres[10] += [0, 4, 0]
        order = np.random.default_rng(1).permutation(40)  # COLMAP numbers images in any order
        model = SimpleNamespace(images={int(i): SimpleNamespace(name=f'f{k:02}.jpg', frame_id=int(i) + 100,
                                                                projection_center=lambda k=k: centres[k])
                                        for k, i in enumerate(order)})
        registered = set(model.images)
        model.reg_image_ids = lambda: sorted(registered)
        model.deregister_frame = lambda frame: registered.discard(frame - 100)
        dropped = camera_jumps.drop_misplaced(model, {f'f{k:02}.jpg': t for k, t in enumerate(times)})
        self.assertEqual(dropped, ['f10.jpg'])
        self.assertEqual(len(registered), 39)


if __name__ == '__main__':
    unittest.main()
