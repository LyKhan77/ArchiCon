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

    def realistic(self, seed=0, n=120):
        """Chain (i+1, i+2) with 0.4% noise plus genuine revisits with 1% noise, as on loop2."""
        rng = np.random.default_rng(seed)
        truth = np.cumsum(rng.normal(0, .003, n)); truth -= truth.mean()
        rows = [dict(i=i, j=i + g, m=-(truth[i] - truth[i + g]) + rng.normal(0, .004), weight=8000, kind='neighbour')
                for g in (1, 2) for i in range(n - g)]
        for i in range(0, 40):
            j = n - 1 - i
            rows.append(dict(i=i, j=j, m=-(truth[i] - truth[j]) + rng.normal(0, .01), weight=4000, kind='revisit'))
        return truth, rows

    def test_genuine_revisits_survive_rejection(self):
        # One MAD over all rows is set by the many tight neighbour rows and throws out real revisits.
        _, rows = self.realistic()
        _, report = solve_log_scales(120, rows)
        self.assertLessEqual(report['rejected_by_kind'].get('revisit', 0), 2)

    def test_false_revisit_rejected_on_chain_topology(self):
        truth, rows = self.realistic(seed=1)
        rows.append(dict(i=10, j=60, m=-(truth[10] - truth[60]) + .2, weight=4000, kind='revisit'))  # wrong place
        x, report = solve_log_scales(120, rows)
        self.assertGreaterEqual(report['rejected_by_kind']['revisit'], 1)
        self.assertLess(np.abs(x - truth).max(), .02)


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
