import importlib.util
import unittest

import numpy as np

HAS_OPEN3D = importlib.util.find_spec('open3d') is not None


def corner_scene(offset=np.eye(4)):
    """Points on three orthogonal planes (floor and two walls): ICP is fully constrained."""
    g = np.linspace(0, 2, 40); a, b = np.meshgrid(g, g)
    pts = np.r_[np.c_[a.ravel(), np.zeros(a.size), b.ravel()], np.c_[np.zeros(a.size), a.ravel(), b.ravel()],
                np.c_[a.ravel(), b.ravel(), np.zeros(a.size)]]
    return pts @ offset[:3, :3].T + offset[:3, 3]


def small_transform(deg, shift):
    a = np.radians(deg); T = np.eye(4)
    T[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    T[:3, 3] = shift
    return T


class SelectLoopEdgeTests(unittest.TestCase):
    def test_weak_loop_edge_is_dropped(self):
        from room_reconstruction.dense_refine import select_loop_edges
        odometry = [dict(fitness=.9, inlier_rmse=.01)] * 5
        loops = [dict(fitness=.85, inlier_rmse=.012), dict(fitness=.2, inlier_rmse=.011),
                 dict(fitness=.9, inlier_rmse=.05)]
        self.assertEqual(select_loop_edges(loops, odometry), loops[:1])


@unittest.skipUnless(HAS_OPEN3D, 'Open3D is only installed in the server geometry runtime')
class DenseRefineTests(unittest.TestCase):
    def setUp(self):
        import open3d as o3d
        self.o3d = o3d
        self.device = 'CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0'

    def cloud(self, points):
        o3d = self.o3d
        pcd = o3d.t.geometry.PointCloud(o3d.core.Device(self.device))
        pcd.point.positions = o3d.core.Tensor(np.asarray(points, np.float32), device=o3d.core.Device(self.device))
        pcd.estimate_normals(max_nn=30, radius=.2)
        return pcd

    def test_register_segments_recovers_known_offset(self):
        from room_reconstruction.dense_refine import register_segments
        T = small_transform(2.0, (.03, -.02, .01))
        result = register_segments(self.cloud(corner_scene(T)), self.cloud(corner_scene()), max_distance=.15,
                                   device=self.device)
        np.testing.assert_allclose(result['transform'] @ T, np.eye(4), atol=5e-3)
        self.assertGreater(result['fitness'], .9)

    def test_register_segments_on_a_single_plane_is_a_failed_edge_not_a_crash(self):
        # Point-to-plane ICP on one flat patch leaves the in-plane motion free: Open3D finds the 6x6 system singular.
        from room_reconstruction.dense_refine import register_segments
        rng = np.random.default_rng(0)
        plane = np.c_[rng.uniform(0, 1, (2000, 2)), np.zeros(2000)]
        result = register_segments(self.cloud(plane + [0, 0, .01]), self.cloud(plane), max_distance=.15, device=self.device)
        self.assertEqual(result['fitness'], 0.0)
        np.testing.assert_allclose(result['transform'], np.eye(4))

    def test_register_segments_scores_at_the_requested_distance(self):
        from room_reconstruction.dense_refine import register_segments
        reg = self.o3d.t.pipelines.registration
        source, target = self.cloud(corner_scene(small_transform(2.0, (.03, -.02, .01)))), self.cloud(corner_scene())
        result = register_segments(source, target, max_distance=.3, device=self.device, score_distance=.06)
        T = self.o3d.core.Tensor(result['transform'], self.o3d.core.float64)
        expected = reg.evaluate_registration(source, target, .03, T)
        self.assertAlmostEqual(result['fitness'], float(expected.fitness), places=6)
        self.assertAlmostEqual(result['inlier_rmse'], float(expected.inlier_rmse), places=6)

    def test_global_register_recovers_a_large_offset(self):
        from room_reconstruction.dense_refine import global_register
        rng = np.random.default_rng(0)
        box = rng.uniform([.6, .6, 0], [1.0, 1.2, .5], (3000, 3))  # a block of points
        sphere = rng.normal(size=(2000, 3)); sphere = sphere / np.linalg.norm(sphere, axis=1, keepdims=True) * .25 + [1.5, .5, .3]
        scene = np.r_[corner_scene(), box, sphere]
        T = small_transform(40.0, (1.5, -.5, .3))
        moved = scene @ T[:3, :3].T + T[:3, 3]
        result = global_register(self.cloud(moved), self.cloud(scene), voxel=.05, max_distance=.1, device=self.device)
        error = result['transform'] @ T
        angle = np.degrees(np.arccos(np.clip((np.trace(error[:3, :3]) - 1) / 2, -1, 1)))
        self.assertLess(angle, 2.0)
        self.assertLess(np.linalg.norm(error[:3, 3]), .05)
        self.assertGreater(result['fitness'], .5)

    def test_optimise_segments_closes_loop(self):
        from room_reconstruction.dense_refine import optimise_segments
        # Four segments in a chain; the loop 3 -> 0 says segment 3 sits 0.1 off in X.
        info = np.eye(6) * 1000; loop = np.eye(4); loop[0, 3] = -.1
        edges = [dict(source=k + 1, target=k, transform=np.eye(4), information=info, loop=False) for k in range(3)]
        edges.append(dict(source=3, target=0, transform=loop, information=info, loop=True))
        corrections = optimise_segments(4, edges, max_distance=.2)
        np.testing.assert_allclose(corrections[0], np.eye(4), atol=1e-9)
        after = abs((np.linalg.inv(corrections[0]) @ corrections[3] @ np.linalg.inv(loop))[0, 3])
        self.assertLess(after, .05)

    def test_identity_edge_measures_overlap_without_moving(self):
        from room_reconstruction.dense_refine import identity_edge
        same = identity_edge(self.cloud(corner_scene()), self.cloud(corner_scene()), max_distance=.15, device=self.device)
        moved = identity_edge(self.cloud(corner_scene(small_transform(0, (.03, 0, 0)))), self.cloud(corner_scene()),
                              max_distance=.15, device=self.device)
        np.testing.assert_allclose(moved['transform'], np.eye(4))
        self.assertGreater(same['fitness'], .9)
        self.assertGreater(moved['inlier_rmse'], same['inlier_rmse'])
        self.assertEqual(np.asarray(moved['information']).shape, (6, 6))

    def test_edge_without_correspondences_scores_zero(self):
        from room_reconstruction.dense_refine import identity_edge
        result = identity_edge(self.cloud(corner_scene() + 50), self.cloud(corner_scene()), max_distance=.15, device=self.device)
        self.assertEqual(result['fitness'], 0)
        np.testing.assert_allclose(result['information'], np.zeros((6, 6)))

    def test_unconnected_segment_keeps_identity(self):
        from room_reconstruction.dense_refine import optimise_segments
        info = np.eye(6) * 1000; shift = np.eye(4); shift[0, 3] = .1
        corrections = optimise_segments(3, [dict(source=1, target=0, transform=shift, information=info, loop=False)],
                                        max_distance=.2)
        np.testing.assert_allclose(corrections[2], np.eye(4), atol=1e-9)
        np.testing.assert_allclose(corrections[1], shift, atol=1e-6)

    def test_group_without_root_aligns_internally(self):
        from room_reconstruction.dense_refine import optimise_segments
        info = np.eye(6) * 1000; shift = np.eye(4); shift[0, 3] = .1
        edges = [dict(source=1, target=0, transform=np.eye(4), information=info, loop=False),
                 dict(source=3, target=2, transform=shift, information=info, loop=False)]
        corrections = optimise_segments(4, edges, max_distance=.2)
        np.testing.assert_allclose(corrections[2], np.eye(4), atol=1e-9)  # the group's first node keeps its placement
        np.testing.assert_allclose(corrections[3], shift, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
