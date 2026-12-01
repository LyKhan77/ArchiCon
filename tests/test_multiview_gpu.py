import importlib.util
import unittest

import numpy as np

from room_reconstruction.filtering import view_evidence
from room_reconstruction.multiview_gpu import adaptive_tolerance

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_CUDA = False
if HAS_TORCH:
    import torch
    HAS_CUDA = torch.cuda.is_available()


def frame(depth, shift=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    values = np.full((30, 40), depth, np.float32)
    if noise:
        values = values * (1 + rng.normal(0, noise, values.shape)).astype(np.float32)
    w2c = np.eye(4); w2c[0, 3] = shift
    return {'depth': values, 'K': np.array([[30., 0, 19.5], [0, 30., 14.5], [0, 0, 1]]), 'w2c': w2c,
            'valid': np.ones(values.shape, bool)}


class AdaptiveToleranceTests(unittest.TestCase):
    def test_three_robust_sigma_of_residuals(self):
        residuals = np.array([-.02, -.01, 0, .01, .02, .5] * 200)
        mad = np.median(np.abs(residuals - np.median(residuals)))
        self.assertAlmostEqual(adaptive_tolerance(residuals, min_overlap=10), 3 * 1.4826 * mad)

    def test_too_few_residuals_give_no_tolerance(self):
        self.assertIsNone(adaptive_tolerance(np.zeros(9), min_overlap=10))

    def test_identical_depths_keep_a_positive_tolerance(self):
        tolerance = adaptive_tolerance(np.r_[np.zeros(1000), 1e-4], min_overlap=10)
        self.assertGreater(tolerance, 0)


class NumpyFallbackTests(unittest.TestCase):
    def test_numpy_path_matches_cpu_evidence_at_fixed_tolerance(self):
        from room_reconstruction.multiview_gpu import _numpy_evidence
        for source, target in [(frame(2), frame(2, -.3)), (frame(4), frame(2)), (frame(2), frame(4)),
                               (frame(2, noise=.05, seed=1), frame(2, -.2, noise=.05, seed=2))]:
            cpu = view_evidence(source, target, .12)
            fallback = _numpy_evidence(source, target, .12, 500)
            for key in ('support', 'occluded', 'contradiction', 'unknown'):
                np.testing.assert_array_equal(fallback[key], cpu[key], err_msg=key)


@unittest.skipUnless(HAS_CUDA, 'GPU evidence needs torch with CUDA (server geometry runtime)')
class PairEvidenceTests(unittest.TestCase):
    def test_matches_cpu_evidence_at_fixed_tolerance(self):
        from room_reconstruction.multiview_gpu import pair_evidence
        cases = [(frame(2), frame(2, -.3)), (frame(4), frame(2)), (frame(2), frame(4)),
                 (frame(2, noise=.05, seed=1), frame(2, -.2, noise=.05, seed=2))]
        for source, target in cases:
            cpu = view_evidence(source, target, .12)
            gpu = pair_evidence(source, target, 'cuda', tolerance=.12)
            for key in ('support', 'occluded', 'contradiction', 'unknown'):
                np.testing.assert_array_equal(gpu[key], cpu[key], err_msg=key)

    def test_adaptive_tolerance_tightens_on_consistent_frames(self):
        from room_reconstruction.multiview_gpu import pair_evidence
        source, target = frame(2, noise=.002, seed=1), frame(2, -.2, noise=.002, seed=2)
        target['depth'][:, :20] *= 1.1  # a 10% wrong patch passes 12% but not the adaptive tolerance
        loose = pair_evidence(source, target, 'cuda', tolerance=.12)
        tight = pair_evidence(source, target, 'cuda', min_overlap=50)
        self.assertLess(tight['tolerance'], .05)
        self.assertGreater(int(tight['occluded'].sum() + tight['contradiction'].sum()),
                           int(loose['occluded'].sum() + loose['contradiction'].sum()))

    def test_no_overlap_is_unknown_without_tolerance(self):
        from room_reconstruction.multiview_gpu import pair_evidence
        result = pair_evidence(frame(2), frame(2, 100.0), 'cuda')
        self.assertIsNone(result['tolerance'])
        self.assertTrue(result['unknown'].all())


if __name__ == '__main__':
    unittest.main()
