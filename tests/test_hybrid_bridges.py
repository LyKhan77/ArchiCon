import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from room_reconstruction import hybrid_bridges


def pose(angle, centre):
    a = np.radians(angle); P = np.eye(4)
    P[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    P[:3, 3] = centre
    return P


class BridgeHelperTests(unittest.TestCase):
    def test_bridge_pose_matches_similarity_carried_pose(self):
        # LingBot world = s R (root world) + t.
        s, a = 2.5, np.radians(30); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        t = np.array([1., -2., .5])
        def to_lingbot(P):
            L = np.eye(4); L[:3, :3] = R @ P[:3, :3]; L[:3, 3] = s * R @ P[:3, 3] + t
            return L
        anchor, bridge = np.eye(4), pose(20, (.4, -.1, .8))
        result = hybrid_bridges.bridge_pose(to_lingbot(bridge), to_lingbot(anchor), anchor, 1 / s)
        np.testing.assert_allclose(result, bridge, atol=1e-9)

    def test_bridge_windows_pad_with_nearest_placed(self):
        bridges = list(np.arange(10) * .5)          # 0.0 .. 4.5
        placed = list(5.0 + np.arange(30) * .5)     # 5.0 .. 19.5
        windows = hybrid_bridges.bridge_windows(bridges, placed, size=16)
        self.assertEqual([list(b) for b, _ in windows], [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
        for b, p in windows:
            self.assertEqual(len(b) + len(p), 16)
            self.assertEqual(list(p), list(range(11)))  # the 11 placed frames nearest in time
            self.assertEqual(list(p), sorted(p))

    def test_frames_only_in_rejected_components_become_bridges(self):
        # b and d have S05 depth only in a rejected component (or none at all); a and c were placed.
        lingbot = dict(a=None, b=None, c=None, d=None)
        placed = dict(a=None, c=None)
        times = dict(a=1., b=3., c=2., d=.5)
        self.assertEqual(hybrid_bridges.bridge_frames(lingbot, placed, times), ['d', 'b'])

    def test_all_frames_placed_means_no_bridges(self):
        times = {'f0': 0.0, 'f1': 0.5}
        self.assertEqual(hybrid_bridges.bridge_frames({'f0': None, 'f1': None}, {'f0': {}, 'f1': {}}, times), [])

    def test_no_bridges_gives_no_windows(self):
        self.assertEqual(hybrid_bridges.bridge_windows([], [0., .5, 1.]), [])

    def test_distortion_models(self):
        distortion = hybrid_bridges.distortion
        K, coefficients = distortion('OPENCV', [500, 510, 320, 240, .1, -.05, .001, .002])
        np.testing.assert_allclose(K, [[500, 0, 320], [0, 510, 240], [0, 0, 1]])
        np.testing.assert_allclose(coefficients, [.1, -.05, .001, .002])
        K, coefficients = distortion('SIMPLE_RADIAL', [500, 320, 240, .1])
        np.testing.assert_allclose(K, [[500, 0, 320], [0, 500, 240], [0, 0, 1]])
        np.testing.assert_allclose(coefficients, [.1, 0, 0, 0])
        K, coefficients = distortion('SIMPLE_PINHOLE', [500, 320, 240])
        np.testing.assert_allclose(coefficients, 0)
        with self.assertRaisesRegex(ValueError, 'Unsupported camera model: FISHEYE'):
            distortion('FISHEYE', [1, 2, 3, 4])


class BlendTests(unittest.TestCase):
    def anchor(self, t, x, yaw):
        c, s = np.cos(yaw), np.sin(yaw); R = np.eye(4); R[:2, :2] = [[c, -s], [s, c]]; R[0, 3] = x
        return (t, np.eye(4), R)  # LingBot anchor at the bridge pose, so each side carries to the anchor's own pose

    def test_one_sided_bridge_uses_its_only_anchor(self):
        script = hybrid_bridges
        _, L, P = self.anchor(0., 1., 0.)
        np.testing.assert_allclose(script.blend_bridge_pose(np.eye(4), 2., (0., L, P), None, 1.),
                                   script.bridge_pose(np.eye(4), L, P, 1.))
        np.testing.assert_allclose(script.blend_bridge_pose(np.eye(4), -1., None, (0., L, P), 1.), P)

    def test_disagreement_is_spread_by_time(self):
        pose = hybrid_bridges.blend_bridge_pose(np.eye(4), 1., self.anchor(0., 0., 0.), self.anchor(4., 2., np.pi / 2), 1.)
        self.assertAlmostEqual(pose[0, 3], .5)
        self.assertAlmostEqual(np.arctan2(pose[1, 0], pose[0, 0]), np.pi / 8)
        np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-12)

    def test_bridge_at_an_anchor_time_takes_that_anchor(self):
        a, b = self.anchor(0., 0., 0.), self.anchor(4., 2., .3)
        np.testing.assert_allclose(hybrid_bridges.blend_bridge_pose(np.eye(4), 0., a, b, 1.), a[2], atol=1e-12)


class AnchorTests(unittest.TestCase):
    """A gap of 10 bridges between two placed runs on a curved walk; LingBot turns with 0.2 degrees of noise."""
    def plan(self, spoil):
        rng = np.random.default_rng(0)
        truth = {f'f{k:02}': pose(6 * k, [3 * np.cos(k / 5), 0, 3 * np.sin(k / 5)]) for k in range(30)}
        lingbot = {f: c @ pose(rng.normal(0, .2), [0, 0, 0]) for f, c in truth.items()}
        for f in spoil:  # LingBot jumps: 5 units off and turned by 88 degrees (long video, 121.2 s)
            lingbot[f] = lingbot[f] @ pose(88, [5, 0, 0])
        ids = [f for f in truth if not 10 <= int(f[1:]) < 20]
        placement = dict(frame_ids=np.array(ids), component=np.array(['main'] * len(ids)),
                         w2c_refined=np.stack([np.linalg.inv(truth[f])[:3] for f in ids]))
        rows = [dict(frame_id=f, timestamp_seconds=float(f[1:])) for f in truth]
        plan = hybrid_bridges.plan_bridges(placement, dict(placement=dict(root='main')), lingbot, rows, {})
        off = max(np.linalg.norm(plan['carried'][f]['c2w'][:3, 3] - truth[f][:3, 3]) for f in plan['bridges'])
        return plan, off

    def test_bridges_are_not_carried_from_a_frame_where_the_lingbot_path_jumps(self):
        plan, off = self.plan(['f20'])  # carried from it, the whole gap swings 4 units away from the recording
        self.assertLess(off, .1)
        self.assertFalse([f for f in plan['bridges'] if 'f20' in plan['carried'][f]['anchors']])
        self.assertIn('f20', plan['placed'])  # it keeps its own COLMAP pose

    def test_bridges_keep_the_nearest_anchors_on_a_steady_path(self):
        plan, off = self.plan([])
        self.assertLess(off, .1)
        self.assertEqual({tuple(plan['carried'][f]['anchors']) for f in plan['bridges']}, {('f09', 'f20')})


class RigidGroupTests(unittest.TestCase):
    def test_demoted_group_moves_as_one_body_and_ignores_a_lingbot_jump(self):
        # COLMAP: 6 frames on an L-shaped path in the group's own world. Targets: the same path scaled x2 and shifted
        # by +10 along x in the root world, except frame f3 whose LingBot pose jumped 9 units along z.
        centres = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [2, 2, 0], [2, 3, 0]], float)
        colmap = {f'f{k}': np.c_[np.eye(3), -c] for k, c in enumerate(centres)}  # w2c with identity rotation
        target = {}
        for k, c in enumerate(centres):
            target[f'f{k}'] = np.eye(4); target[f'f{k}'][:3, 3] = 2 * c + [10, 0, 0]
        target['f3'][2, 3] += 9.
        poses = hybrid_bridges.rigid_group_poses(colmap, target)
        np.testing.assert_allclose(np.array([poses[f'f{k}'][:3, 3] for k in range(6)]), 2 * centres + [10, 0, 0], atol=1e-6)
        np.testing.assert_allclose(poses['f2'][:3, :3], np.eye(3), atol=1e-6)

    def test_too_few_frames_leave_the_group_to_per_frame_carrying(self):
        colmap = {'a': np.c_[np.eye(3), [0., 0., 0.]], 'b': np.c_[np.eye(3), [-1., 0., 0.]]}
        self.assertEqual(hybrid_bridges.rigid_group_poses(colmap, {f: np.eye(4) for f in colmap}), {})

    def test_a_straight_walk_group_falls_back_to_per_frame_carrying(self):
        # Phase 2 rejects such a group because its centres are collinear; the same fit must not stop the bridge stage.
        colmap = {f'f{k}': np.c_[np.eye(3), [-k, 0., 0.]] for k in range(6)}
        target = {f: np.eye(4) for f in colmap}
        for k, f in enumerate(colmap):
            target[f][:3, 3] = [2. * k, 0, 0]
        self.assertEqual(hybrid_bridges.rigid_group_poses(colmap, target), {})



def load_bridges_script():
    spec = importlib.util.spec_from_file_location(
        'run_hybrid_bridges', Path(__file__).resolve().parents[1] / 'scripts/run_hybrid_bridges.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class EmptyBridgeTests(unittest.TestCase):
    def test_empty_bridge_plan_skips_da3(self):
        script = load_bridges_script()
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'; out.mkdir()
            with patch.dict(sys.modules, {'torch': None}):  # importing torch would raise
                report = script.write_empty(out, plan=dict(root='main', bridges=[], scale=1.0))
            self.assertEqual((report['bridges'], report['artifacts']), (0, []))
            self.assertTrue((out / 'report.json').is_file())

if __name__ == '__main__':
    unittest.main()
