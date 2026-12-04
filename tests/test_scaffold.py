import unittest

import numpy as np

from room_reconstruction.scaffold import camera_groups, place_components, split_segments, transform_frame, trimmed_similarity


def random_sim3(scale=2.0, angle=30.0, shift=(1., -2., .5)):
    a = np.radians(angle); S = np.eye(4)
    S[:3, :3] = scale * np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    S[:3, 3] = shift
    return S


def scene(noise=None, seed=1):
    """LingBot centres for 90 frames and components seen through known Sim3s, with optional noise per component."""
    rng = np.random.default_rng(seed); ids = [f'f{i:03d}' for i in range(90)]
    lingbot = dict(zip(ids, rng.normal(size=(90, 3)) * 5))
    extent = np.linalg.norm(np.ptp(np.array(list(lingbot.values())), axis=0))
    sims = dict(main=random_sim3(2, 10), component_001=random_sim3(.5, -40, (3, 0, 0)), component_002=random_sim3(1.5, 70))
    spans = dict(main=ids[:40], component_001=ids[30:60], component_002=ids[55:])
    components = {}
    for cid, keys in spans.items():
        inverse = np.linalg.inv(sims[cid]); sigma = (noise or {}).get(cid, 0) * extent
        components[cid] = {k: inverse[:3, :3] @ (lingbot[k] + rng.normal(0, sigma, 3) * (sigma > 0)) + inverse[:3, 3]
                           for k in keys}
    return lingbot, components, ids


def rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def camera_rows(poses, ids, S=np.eye(4)):
    """Camera rows of the frames `ids` as a component sees them: world points X appear as inverse(S) X."""
    scale = np.cbrt(np.linalg.det(S[:3, :3])); inverse = np.linalg.inv(S); rows = []
    for k in ids:
        c2w = np.eye(4)
        c2w[:3, :3] = (S[:3, :3] / scale).T @ poses[k][:3, :3]
        c2w[:3, 3] = inverse[:3, :3] @ poses[k][:3, 3] + inverse[:3, 3]
        rows.append(dict(frame_id=f'f{k:03d}', timestamp_seconds=float(k), c2w=c2w))
    return rows


class ScaffoldTests(unittest.TestCase):
    def test_trimmed_similarity_recovers_transform_with_outliers(self):
        rng = np.random.default_rng(0); src = rng.normal(size=(50, 3)); S = random_sim3()
        dst = src @ S[:3, :3].T + S[:3, 3]; dst[:3] += 5.0  # three wrong correspondences
        fit, inliers, rms = trimmed_similarity(src, dst)
        np.testing.assert_allclose(fit, S, atol=1e-6)
        self.assertFalse(inliers[:3].any()); self.assertTrue(inliers[3:].all())
        self.assertLess(rms, 1e-6)

    def test_place_components_maps_into_root_world(self):
        lingbot, components, ids = scene()
        placed = place_components(lingbot, {k: components[k] for k in ('main', 'component_001')})
        self.assertEqual((placed['root'], sorted(placed['accepted'])), ('main', ['component_001', 'main']))
        M = placed['to_root']['component_001']; other, root = components['component_001'], components['main']
        for k in ids[30:40]:  # shared frames land on the root's own centres
            np.testing.assert_allclose(M[:3, :3] @ other[k] + M[:3, 3], root[k], atol=1e-6)
        np.testing.assert_allclose(placed['to_root']['main'], np.eye(4), atol=1e-9)

    def test_component_with_large_residual_rejected(self):
        # Root and component_001 fit LingBot to about 1%; component_002 is 10% off, above 3x the root's residual.
        lingbot, components, _ = scene(noise=dict(main=.01, component_001=.01, component_002=.10))
        placed = place_components(lingbot, components)
        self.assertEqual(placed['rejected'], {'component_002': 'residual'})
        self.assertEqual(sorted(placed['accepted']), ['component_001', 'main'])
        # A residual rejection still gets its LingBot placement as a second-chance candidate.
        self.assertEqual(list(placed['candidates']), ['component_002'])
        self.assertEqual(np.asarray(placed['candidates']['component_002']).shape, (4, 4))

    def test_walk_on_one_floor_with_mirrored_height_noise_is_placed(self):
        # Camera centres on one floor: height varies ~1% of the walk. Height noise anti-correlated between the two
        # trajectories makes the unconstrained Umeyama optimum a reflection, as in lantai3-pt1-baseline2 main.
        rng = np.random.default_rng(3); ids = [f'f{i:03d}' for i in range(80)]
        walk = np.c_[rng.normal(size=(80, 2)) * 5, rng.normal(size=80) * .05]
        lingbot = dict(zip(ids, walk)); colmap = walk * [1, 1, -1]
        placed = place_components(lingbot, {'main': dict(zip(ids, colmap))})
        self.assertEqual(placed['accepted'], ['main'])
        self.assertLess(placed['fit']['main']['rms_rel'], .01)

    def test_degenerate_component_rejected_with_reason(self):
        lingbot, components, ids = scene()
        two = {k: components['main'][k] for k in ids[:2]}  # two frames: fit_similarity raises
        placed = place_components(lingbot, {'main': components['main'], 'component_004': two})
        self.assertIn('component_004', placed['rejected'])
        self.assertNotIn('component_004', placed['to_root'])

    def test_camera_groups_join_components_through_validated_shared_cameras(self):
        rng = np.random.default_rng(4); poses = []
        for _ in range(60):
            c2w = np.eye(4); c2w[:3, :3] = rotation(rng); c2w[:3, 3] = rng.normal(size=3) * 4; poses.append(c2w)
        S = random_sim3(.6, 50, (2, 1, -1))
        groups = camera_groups(dict(main=camera_rows(poses, range(0, 24)), component_001=camera_rows(poses, range(16, 36), S),
                                    component_002=camera_rows(poses, range(45, 60))))
        self.assertEqual({cid: anchor for cid, (anchor, _) in groups.items()},
                         dict(main='main', component_001='main', component_002='component_002'))
        np.testing.assert_allclose(groups['component_001'][1], S, atol=1e-6)  # component_001 world -> main world
        np.testing.assert_allclose(groups['component_002'][1], np.eye(4))

    def test_camera_group_is_placed_by_its_shared_cameras_not_by_lingbot(self):
        lingbot, components, ids = scene()
        pair = {k: components[k] for k in ('main', 'component_001')}
        M, _, _ = trimmed_similarity(np.array([pair['component_001'][k] for k in ids[30:40]]),
                                     np.array([pair['main'][k] for k in ids[30:40]]))
        rng = np.random.default_rng(5); drifted = dict(lingbot)
        for k in ids[40:60]:  # LingBot drifts where only component_001 sees the walk
            drifted[k] = lingbot[k] + rng.normal(0, 3, 3)
        self.assertEqual(place_components(drifted, pair)['rejected'], {'component_001': 'residual'})
        placed = place_components(drifted, pair, groups=dict(main=('main', np.eye(4)), component_001=('main', M)))
        self.assertEqual(sorted(placed['accepted']), ['component_001', 'main'])
        self.assertEqual(placed['group'], dict(main='main', component_001='main'))
        np.testing.assert_allclose(placed['to_root']['component_001'], M, atol=1e-9)

    def test_transform_frame_moves_centre_and_scales(self):
        w2c = np.eye(4); w2c[:3, 3] = [0, 0, -2]  # camera centre at (0, 0, 2)
        S = random_sim3()
        new, scale = transform_frame(w2c, S)
        c2w = np.linalg.inv(new)
        np.testing.assert_allclose(c2w[:3, 3], S[:3, :3] @ [0, 0, 2] + S[:3, 3], atol=1e-9)
        np.testing.assert_allclose(c2w[:3, :3] @ c2w[:3, :3].T, np.eye(3), atol=1e-9)
        self.assertAlmostEqual(scale, 2.0)

    def test_split_segments_breaks_on_component_and_path(self):
        centres = np.c_[np.arange(20) * .5, np.zeros(20), np.zeros(20)]
        labels = np.array(['main'] * 12 + ['component_001'] * 8)
        segments = split_segments(centres, labels, np.full(20, 1.0))  # a new segment every 2.0 path units
        self.assertEqual(list(segments[:12]), [0] * 4 + [1] * 4 + [2] * 4)
        self.assertNotEqual(segments[12], segments[11])

    def test_split_segments_groups_interleaved_components_per_window(self):
        # Two COLMAP components take alternate frames over the same stretch: one segment per component per window.
        centres = np.c_[np.arange(16) * .5, np.zeros(16), np.zeros(16)]
        labels = np.array(['component_001', 'component_002'] * 8)
        segments = split_segments(centres, labels, np.full(16, 1.0))  # windows of 2.0 path units = 4 frames
        self.assertEqual(len(set(segments)), 8)
        for s in set(segments):
            self.assertEqual(len(set(labels[segments == s])), 1)
            self.assertEqual((segments == s).sum(), 2)


if __name__ == '__main__':
    unittest.main()
