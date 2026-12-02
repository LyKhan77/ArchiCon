import importlib.util
import unittest

import numpy as np

HAS_OPEN3D = importlib.util.find_spec('open3d') is not None
CAMERA = [dict(K=np.array([[50., 0, 32], [0, 50., 24], [0, 0, 1]]), c2w=np.eye(4), size=(64, 48))]


def quad(z, facing_camera=True, half=5.0):
    """Square at depth z covering the view; triangle winding gives a normal towards (or away from) the camera."""
    v = np.array([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]])
    t = np.array([[0, 2, 1], [0, 3, 2]]) if facing_camera else np.array([[0, 1, 2], [0, 2, 3]])
    return v, t


def merge(*parts):
    vertices, triangles, base = [], [], 0
    for v, t in parts:
        vertices.append(v); triangles.append(t + base); base += len(v)
    return np.concatenate(vertices), np.concatenate(triangles)


@unittest.skipUnless(HAS_OPEN3D, 'Open3D is only installed in the server geometry runtime')
class StackingTests(unittest.TestCase):
    def fraction(self, *parts, limit=.2):
        from room_reconstruction.surface_stacking import stacking_fraction
        return stacking_fraction(*merge(*parts), CAMERA, limit=limit, stride=8)

    def test_single_plane_has_no_stacking(self):
        result = self.fraction(quad(2))
        self.assertGreater(result['front_hits'], 0)
        self.assertEqual(result['fraction'], 0)

    def test_two_front_facing_layers_are_stacked(self):
        self.assertGreater(self.fraction(quad(2), quad(2.05))['fraction'], .9)

    def test_layers_further_apart_than_limit_are_not_stacked(self):
        self.assertEqual(self.fraction(quad(2), quad(2.5))['fraction'], 0)

    def test_back_side_is_not_stacking(self):
        self.assertEqual(self.fraction(quad(2), quad(2.05, facing_camera=False))['fraction'], 0)


@unittest.skipUnless(HAS_OPEN3D, 'Open3D is only installed in the server geometry runtime')
class FloaterTests(unittest.TestCase):
    def test_floater_fraction_counts_rays_blocked_before_the_seen_surface(self):
        from room_reconstruction.surface_stacking import floater_fraction
        camera = dict(CAMERA[0], depth=np.full((48, 64), 3.0))
        wall = merge(quad(3))
        self.assertEqual(floater_fraction(*wall, [camera], margin=.1, stride=4)[0], 0)
        blocker = merge(quad(3), quad(1, half=.4))   # covers the central 40 x 40 pixels at z = 1
        fraction = floater_fraction(*blocker, [camera], margin=.1, stride=4)[0]
        self.assertAlmostEqual(fraction, 40 * 40 / (64 * 48), delta=.05)


if __name__ == '__main__':
    unittest.main()
