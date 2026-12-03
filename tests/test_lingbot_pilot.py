import importlib.util
from pathlib import Path
import unittest

import numpy as np


def pilot():
    spec = importlib.util.spec_from_file_location('lingbot_pilot', Path(__file__).resolve().parents[1] / 'scripts/lingbot_pilot.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class LingbotPilotMapTests(unittest.TestCase):
    def test_tilted_world_gets_gravity_up_and_floor_below_cameras(self):
        module = pilot()
        angle = np.radians(30)
        tilt = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
        rng = np.random.default_rng(0)
        floor = np.c_[rng.uniform(0, 8, 4000), np.zeros(4000), rng.uniform(0, 2, 4000)]
        wall = np.c_[rng.uniform(0, 8, 1000), rng.uniform(0, 2.5, 1000), np.full(1000, 2.0)]
        world = np.r_[floor, wall] @ tilt.T
        cameras = []
        for x in np.linspace(1, 7, 10):
            pose = np.eye(4)
            # OpenCV camera: x right, y down, z forward; level camera looking along +Z at height 1.5.
            pose[:3, :3] = tilt @ np.diag([-1, -1, 1])
            pose[:3, 3] = tilt @ [x, 1.5, 1.0]
            cameras.append(pose)
        basis = module.horizontal_frame(np.array(cameras), world)
        self.assertAlmostEqual(float(basis[1] @ (tilt @ [0, 1, 0])), 1.0, places=6)
        self.assertGreater(abs(float(basis[0] @ (tilt @ [1, 0, 0]))), .99)
        self.assertAlmostEqual(float(np.linalg.det(basis)), 1.0, places=6)
        display = world @ basis.T
        heights = np.array(cameras)[:, :3, 3] @ basis[1]
        self.assertAlmostEqual(module.floor_height(display[:, 1], heights), 0.0, delta=.03)

    def test_gpu_cap_is_the_budget_share_of_the_device(self):
        module = pilot()
        gib = 1024 ** 3
        self.assertAlmostEqual(module.memory_fraction(14, 16 * gib), .875)
        self.assertEqual(module.memory_fraction(40, 16 * gib), 1.0)

    def test_memory_levers_keyframes_first_then_kv_window(self):
        module = pilot()
        self.assertEqual(module.next_lever('sdpa', 4, 64), (8, 64))
        self.assertEqual(module.next_lever('sdpa', 8, 64), (8, 32))
        # FlashInfer preallocates its paged cache for the window: a longer keyframe interval does not shrink it.
        self.assertEqual(module.next_lever('flashinfer', 2, 64), (2, 32))
        self.assertIsNone(module.next_lever('sdpa', 8, 16))

    def test_unproject_inverts_projection(self):
        module = pilot()
        K = np.array([[[100., 0, 4], [0, 100., 3], [0, 0, 1]]])
        angle = np.radians(20)
        R = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        w2c = np.c_[R, [.5, -.2, 1.0]][None]
        points = module.unproject(np.full((1, 6, 8, 1), 2.0), K, w2c)[0]
        camera = points @ R.T + w2c[0, :, 3]
        self.assertTrue(np.allclose(camera[1, 6], [.04, -.04, 2.0], atol=1e-5))
        exact = module.unproject(np.full((1, 6, 8, 1), 2.0), K, w2c)[0, 3, 4]
        self.assertTrue(np.allclose(R @ exact + w2c[0, :, 3], [0, 0, 2.0], atol=1e-5))

    def test_points_glb_is_valid_binary_gltf(self):
        import json, struct
        module = pilot()
        data = module.points_glb(np.array([[0, 0, 0], [1, 2, 3]], np.float32), np.array([[255, 0, 0], [0, 255, 0]], np.uint8))
        magic, version, total = struct.unpack('<4sII', data[:12])
        self.assertEqual((magic, version, total), (b'glTF', 2, len(data)))
        length, kind = struct.unpack('<I4s', data[12:20])
        gltf = json.loads(data[20:20 + length])
        self.assertEqual(kind, b'JSON'); self.assertEqual(gltf['meshes'][0]['primitives'][0]['mode'], 0)
        self.assertEqual([a['count'] for a in gltf['accessors']], [2, 2])
        self.assertEqual(gltf['accessors'][0]['max'], [1, 2, 3])
        self.assertEqual(len(data) % 4, 0)

    def test_unrotate_restores_portrait_geometry(self):
        module = pilot()
        rng = np.random.default_rng(1)
        height, width = 7, 4  # portrait original
        K = np.array([[[50., 0, 1.7], [0, 60., 3.2], [0, 0, 1]]], np.float32)
        angle = np.radians(15)
        R = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        w2c = np.c_[R, [.2, .1, .3]][None].astype(np.float32)
        depth = rng.uniform(1, 3, (1, height, width, 1)).astype(np.float32)
        images = rng.integers(0, 255, (1, height, width, 3), dtype=np.uint8)
        expected = module.unproject(depth, K, w2c)
        # Build what the model would see for the frame rotated 90 degrees clockwise.
        to_rotated = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float32)
        K_rot = np.array([[[60., 0, height - 1 - 3.2], [0, 50., 1.7], [0, 0, 1]]], np.float32)
        rotated = dict(images=np.rot90(images, k=-1, axes=(1, 2)), depth=np.rot90(depth, k=-1, axes=(1, 2)),
                       intrinsic=K_rot, extrinsic_w2c=to_rotated @ w2c)
        self.assertTrue(np.allclose(module.unproject(rotated['depth'], K_rot, rotated['extrinsic_w2c']),
                                    np.rot90(expected, k=-1, axes=(1, 2)), atol=1e-4))
        back = module.unrotate(rotated)
        self.assertTrue(np.array_equal(back['images'], images))
        self.assertTrue(np.allclose(back['intrinsic'], K) and np.allclose(back['extrinsic_w2c'], w2c, atol=1e-6))
        self.assertTrue(np.allclose(module.unproject(back['depth'], back['intrinsic'], back['extrinsic_w2c']), expected, atol=1e-4))


if __name__ == '__main__':
    unittest.main()
