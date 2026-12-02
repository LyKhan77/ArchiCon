import unittest

import numpy as np

from room_reconstruction.depth_consistency import find_revisits, pair_agreement
from room_reconstruction.depth_scale import normalise_scales, pair_constraints, solve_log_scales


def plane_frames(xs):
    """Depth of the plane z=4 seen by cameras translated along X (no rotation)."""
    xs = list(xs)
    K = np.tile([[40., 0, 31.5], [0, 40., 23.5], [0, 0, 1]], (len(xs), 1, 1))
    w2c = np.stack([np.c_[np.eye(3), [-x, 0, 0]] for x in xs])
    return np.full((len(xs), 48, 64), 4.0), K, w2c


def chain(n=6):
    return [dict(i=i, j=j, m=0.0, weight=100) for i in range(n) for j in range(i + 1, n)]


def exact(truth):
    return [dict(c, m=-(truth[c['i']] - truth[c['j']])) for c in chain(len(truth))]


class SolveTests(unittest.TestCase):
    truth = np.array([0, .02, -.03, .05, .01, -.04]) - np.mean([0, .02, -.03, .05, .01, -.04])

    def test_recovers_known_scales(self):
        x, report = solve_log_scales(6, exact(self.truth))
        np.testing.assert_allclose(x, self.truth, atol=1e-9)
        self.assertEqual(report['rejected'], 0)

    def test_outlier_constraint_rejected(self):
        constraints = exact(self.truth) + [dict(i=0, j=5, m=0.25, weight=100)]  # a false revisit
        x, report = solve_log_scales(6, constraints)
        np.testing.assert_allclose(x, self.truth, atol=1e-6)
        self.assertEqual(report['rejected'], 1)

    def test_unconstrained_frame_keeps_unit_scale(self):
        x, _ = solve_log_scales(6, chain(5))  # frame 5 has no constraint
        self.assertEqual(x[5], 0.0)
        self.assertTrue(np.isfinite(x).all())


class ConstraintTests(unittest.TestCase):
    def test_low_overlap_pair_gives_no_constraint(self):
        depth, K, w2c = plane_frames([0, 50])  # far apart: no overlap
        self.assertEqual(pair_constraints(depth, K, w2c, [(0, 1)], min_pixels=10), [])

    def test_scale_correction_restores_revisit_agreement(self):
        # Out-and-back over a plane; the return visit's depth is 8% too deep (outside the 5% band).
        depth, K, w2c = plane_frames(list(np.linspace(0, 6, 13)) + list(np.linspace(6, 0, 13)[1:]))
        depth[13:] *= 1.08
        pairs = find_revisits(K, w2c, np.median(depth.reshape(len(depth), -1), 1))
        self.assertTrue(pairs)
        agree = lambda d: np.median([pair_agreement(d[i], d[j], K[i], K[j], w2c[i], w2c[j])['within_5pct']
                                     for i, j in pairs])
        before = agree(depth)
        scales, report = normalise_scales(depth, K, w2c, pairs, min_pixels=10)
        after = agree(depth * scales[:, None, None])
        self.assertGreater(after, .95)
        self.assertGreater(after, before)

    def test_revisit_pairs_use_their_own_overlap_threshold(self):
        # Revisits overlap less than neighbours; their minimum comes from their own overlap, not the neighbours'.
        depth, K, w2c = plane_frames(list(np.linspace(0, 6, 13)) + list(np.linspace(6, 0, 13)[1:]))
        pairs = find_revisits(K, w2c, np.full(len(depth), 4.0))
        _, strict = normalise_scales(depth, K, w2c, pairs, min_pixels=10, revisit_min_pixels=10 ** 6)
        _, own = normalise_scales(depth, K, w2c, pairs, min_pixels=10, revisit_min_pixels=10)
        self.assertEqual(strict['passes'][0]['revisit_constraints'], 0)
        self.assertEqual(own['passes'][0]['revisit_constraints'], len(pairs))


if __name__ == '__main__':
    unittest.main()
