import unittest

import numpy as np

from room_reconstruction.depth_consistency import pair_agreement, sequence_agreement


def plane_view(x_offset, noise=0.0, seed=0):
    """Depth of the plane z=4 seen by a camera translated along X (no rotation)."""
    K = np.array([[40., 0, 31.5], [0, 40., 23.5], [0, 0, 1]])
    w2c = np.c_[np.eye(3), [-x_offset, 0, 0]]
    depth = np.full((48, 64), 4.0)
    if noise:
        depth = depth * (1 + np.random.default_rng(seed).normal(0, noise, depth.shape))
    return depth, K, w2c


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


if __name__ == '__main__':
    unittest.main()
