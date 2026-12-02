import unittest

import numpy as np

from room_reconstruction.freespace import seen_through, visibility_votes

K = np.array([[50., 0, 32], [0, 50., 24], [0, 0, 1]])
SIZE = (48, 64)
MARGIN = .1


def camera_at(x, depth):
    """Camera looking down +z from (x, 0, 0); its depth map sees a wall at z = depth everywhere."""
    w2c = np.eye(4); w2c[0, 3] = -x
    return dict(K=K, w2c=w2c, depth=np.full(SIZE, float(depth)))


class FreeSpaceTests(unittest.TestCase):
    def setUp(self):
        self.cameras = [camera_at(x, 3.0) for x in (-.2, 0, .2)]

    def votes(self, points, frames):
        return visibility_votes(np.asarray(points, float), np.asarray(frames), self.cameras, MARGIN)

    def test_floater_in_front_of_a_seen_wall_is_dropped(self):
        free, support = self.votes([[0, 0, 1.0]], [0])   # from camera 0, but cameras 1 and 2 see the wall behind it
        self.assertEqual((free[0], support[0]), (2, 0))
        self.assertTrue(seen_through(free, support)[0])

    def test_wall_point_is_supported(self):
        free, support = self.votes([[0, 0, 3.0]], [0])
        self.assertEqual((free[0], support[0]), (0, 2))
        self.assertFalse(seen_through(free, support)[0])

    def test_point_behind_the_wall_gets_no_vote(self):
        free, support = self.votes([[0, 0, 4.0]], [0])   # occluded for every other camera
        self.assertEqual((free[0], support[0]), (0, 0))
        self.assertFalse(seen_through(free, support)[0])

    def test_point_outside_every_other_view_is_kept(self):
        free, support = self.votes([[50, 0, 1.0]], [0])
        self.assertEqual((free[0], support[0]), (0, 0))
        self.assertFalse(seen_through(free, support)[0])

    def test_object_seen_by_most_views_survives_one_view_through_it(self):
        cameras = [camera_at(x, 1.0) for x in (-.2, 0, .2)] + [camera_at(.4, 3.0)]
        free, support = visibility_votes(np.array([[0, 0, 1.0]]), np.array([0]), cameras, MARGIN)
        self.assertEqual((free[0], support[0]), (1, 2))
        self.assertFalse(seen_through(free, support)[0])

    def test_far_wall_within_relative_depth_error_is_supported(self):
        cameras = [camera_at(x, 6.4) for x in (-.2, 0, .2)]   # other views see the far wall 0.4 further (6.7%)
        free, support = visibility_votes(np.array([[0, 0, 6.0]]), np.array([0]), cameras, MARGIN, relative=.1)
        self.assertEqual((free[0], support[0]), (0, 2))
        free, _ = visibility_votes(np.array([[0, 0, 6.0]]), np.array([0]), cameras, MARGIN)
        self.assertEqual(free[0], 2)                            # an absolute margin alone calls it a floater

    def test_projection_rounds_to_the_nearest_pixel_centre(self):
        # u = 50 * 0.124 / 1 + 32 = 38.2 -> pixel 38; u = 50 * 0.132 + 32 = 38.6 -> pixel 39 (floor gave 38).
        depth = np.full(SIZE, np.nan); depth[24, 39] = 1.0
        camera = dict(K=K, w2c=np.eye(4), depth=depth)
        _, support = visibility_votes(np.array([[.132, 0, 1.0], [.124, 0, 1.0]]), np.array([-1, -1]), [camera], MARGIN)
        self.assertEqual(list(support), [1, 0])


if __name__ == '__main__':
    unittest.main()
