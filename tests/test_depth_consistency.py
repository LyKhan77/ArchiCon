import unittest

import numpy as np

from room_reconstruction.depth_consistency import find_revisits, pair_agreement, sequence_agreement


def plane_view(x_offset, noise=0.0, seed=0):
    """Depth of the plane z=4 seen by a camera translated along X (no rotation)."""
    K = np.array([[40., 0, 31.5], [0, 40., 23.5], [0, 0, 1]])
    w2c = np.c_[np.eye(3), [-x_offset, 0, 0]]
    depth = np.full((48, 64), 4.0)
    if noise:
        depth = depth * (1 + np.random.default_rng(seed).normal(0, noise, depth.shape))
    return depth, K, w2c


def out_and_back(steps=21):
    """Camera walks +X 0..10 then back to 0, looking +Z at a plane 2 units away."""
    xs = np.r_[np.linspace(0, 10, steps), np.linspace(10, 0, steps)[1:]]
    K = np.tile([[40., 0, 31.5], [0, 40., 23.5], [0, 0, 1]], (len(xs), 1, 1))
    w2c = np.stack([np.c_[np.eye(3), [-x, 0, 0]] for x in xs])
    return xs, K, w2c, np.full(len(xs), 2.0)


class DepthConsistencyTests(unittest.TestCase):
    def test_exact_views_agree(self):
        (a, Ka, Ea), (b, Kb, Eb) = plane_view(0), plane_view(.5)
        result = pair_agreement(a, b, Ka, Kb, Ea, Eb, stride=1)
        self.assertLess(result['median_abs_rel'], 1e-6)
        self.assertEqual(result['within_5pct'], 1.0)
        self.assertGreater(result['overlap'], .5)

    def test_noisy_neighbour_disagrees(self):
        (a, Ka, Ea), (b, Kb, Eb) = plane_view(0), plane_view(.5, noise=.1)
        self.assertGreater(pair_agreement(a, b, Ka, Kb, Ea, Eb, stride=1)['median_abs_rel'], .03)

    def test_sequence_reports_each_gap(self):
        views = [plane_view(x * .1) for x in range(8)]
        result = sequence_agreement(np.stack([v[0] for v in views]), np.stack([v[1] for v in views]),
                                    np.stack([v[2] for v in views]), gaps=(1, 3), step=1)
        self.assertEqual(set(result), {'gap1', 'gap3'})
        self.assertEqual(result['gap1']['pairs'], 7)
        self.assertLess(result['gap3']['median_abs_rel'], 1e-6)

    def test_reports_signed_log_ratio(self):
        a, K, E = plane_view(0)
        result = pair_agreement(a, a * 1.05, K, K, E, E)
        self.assertAlmostEqual(result['median_log_ratio'], np.log(1 / 1.05), places=6)
        self.assertGreater(result['pixels'], 0)


class RevisitTests(unittest.TestCase):
    def test_finds_return_visits_only(self):
        xs, K, w2c, depth = out_and_back()
        pairs = find_revisits(K, w2c, depth)
        self.assertTrue(pairs)
        for i, j in pairs:
            self.assertLessEqual(abs(xs[i] - xs[j]), 2.0)
            self.assertGreaterEqual(j - i, 2)  # never consecutive frames

    def test_straight_walk_has_no_revisits(self):
        xs, K, w2c, depth = out_and_back()
        self.assertEqual(find_revisits(K[:21], w2c[:21], depth[:21]), [])

    def test_one_revisit_per_source_frame(self):
        xs, K, w2c, depth = out_and_back(steps=41)
        sources = [i for i, _ in find_revisits(K, w2c, depth)]
        self.assertEqual(len(sources), len(set(sources)))

    def test_one_revisit_per_target_frame(self):
        # A standing spot on the first visit must not send many sources to one return frame.
        xs = np.r_[np.zeros(20), np.linspace(0, 10, 21)[1:], np.linspace(10, 0, 21)[1:]]
        K = np.tile([[40., 0, 31.5], [0, 40., 23.5], [0, 0, 1]], (len(xs), 1, 1))
        w2c = np.stack([np.c_[np.eye(3), [-x, 0, 0]] for x in xs])
        targets = [j for _, j in find_revisits(K, w2c, np.full(len(xs), 2.0))]
        self.assertTrue(targets)
        self.assertEqual(len(targets), len(set(targets)))


if __name__ == '__main__':
    unittest.main()
