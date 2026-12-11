import unittest
from types import SimpleNamespace

import numpy as np

from room_reconstruction import sparse_scale


def scene(scale=1., noise=.02, count=200):
    """A 40 x 30 depth map `scale` times too large, its camera, and world points on the surface it shows."""
    rng = np.random.default_rng(0)
    K = np.array([[30., 0, 20], [0, 30., 15], [0, 0, 1]])
    w2c = np.array([[0, 0, 1, .5], [0, 1, 0, -.2], [-1, 0, 0, 2.]])
    true = 2 + np.linspace(0, 1, 40)[None] + np.zeros((30, 1))
    v, u = rng.integers(0, 30, count), rng.integers(0, 40, count)
    z = true[v, u] * np.exp(rng.normal(0, noise, count))
    camera = np.linalg.inv(K) @ np.stack([u, v, np.ones(count)]) * z
    return (true * scale).astype(np.float32), K, w2c, (w2c[:, :3].T @ (camera - w2c[:, 3:])).T


class FrameScaleTests(unittest.TestCase):
    def test_a_depth_map_at_the_wrong_scale_is_measured(self):
        for scale in (.25, 1.2, 30.):
            self.assertAlmostEqual(sparse_scale.frame_scale(*scene(scale)) / scale, 1, delta=.01)

    def test_outlying_points_do_not_change_the_scale(self):
        depth, K, w2c, points = scene(.5)
        points[:60] *= 3  # wrong triangulations
        self.assertAlmostEqual(sparse_scale.frame_scale(depth, K, w2c, points), .5, delta=.02)

    def test_a_difference_within_the_points_own_noise_is_left_alone(self):
        self.assertEqual(sparse_scale.frame_scale(*scene(1.001, noise=.2)), 1.)

    def test_too_few_points_leave_the_depth_alone(self):
        depth, K, w2c, points = scene(.25)
        self.assertEqual(sparse_scale.frame_scale(depth, K, w2c, points[:9]), 1.)
        self.assertEqual(sparse_scale.frame_scale(depth, K, w2c, np.zeros((0, 3))), 1.)

    def test_points_behind_the_camera_or_outside_the_image_do_not_count(self):
        depth, K, w2c, points = scene(.25)
        behind = w2c[:, :3].T @ (np.array([[0, 0, -2.]]).T - w2c[:, 3:])
        outside = w2c[:, :3].T @ (np.array([[50., 0, 2.]]).T - w2c[:, 3:])
        self.assertEqual(sparse_scale.frame_scale(depth, K, w2c, np.r_[np.repeat(behind.T, 50, 0), np.repeat(outside.T, 50, 0)]), 1.)


class PointTests(unittest.TestCase):
    def test_points_are_grouped_by_the_frames_that_see_them(self):
        seen = lambda i: SimpleNamespace(point3D_id=i, has_point3D=lambda: i >= 0)
        model = SimpleNamespace(points3D={4: SimpleNamespace(xyz=np.array([1., 2, 3])), 5: SimpleNamespace(xyz=np.array([4., 5, 6]))},
                                images={1: SimpleNamespace(name='a.jpg', points2D=[seen(4), seen(-1), seen(5)]),
                                        2: SimpleNamespace(name='b.jpg', points2D=[seen(-1)])}, reg_image_ids=lambda: [1, 2])
        points = sparse_scale.frame_points(model, [dict(image_name='a.jpg', frame_id='fa'), dict(image_name='b.jpg', frame_id='fb')])
        np.testing.assert_allclose(points['fa'], [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(points['fb'].shape, (0, 3))


if __name__ == '__main__':
    unittest.main()
