import importlib.util
import unittest

import numpy as np

from room_reconstruction.ownership import allowed, assign_owners, cell_index, shared_cells

CELL = .5


def plane(z, n=10, seed=0):
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(0, .49, (n, 2)), np.full(n, z)]


def build(offset, tolerance, quality=(2., 1.)):
    a, b = plane(.2), plane(.2 + offset, seed=1)
    points = np.r_[a, b]; segments = np.r_[np.zeros(len(a), int), np.ones(len(b), int)]
    q = np.r_[np.full(len(a), quality[0]), np.full(len(b), quality[1])]
    cells = cell_index(points, CELL)
    owners = assign_owners(cells, segments, q)
    return a, b, owners, shared_cells(points, cells, segments, owners, tolerance)


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'SciPy is only installed in the server geometry runtime')
class OwnershipTests(unittest.TestCase):
    def test_owner_is_segment_with_higher_total_quality(self):
        a, b, owners, _ = build(0, .01, quality=(1., 2.))
        self.assertEqual(owners, {(0, 0, 0): 1})

    def test_offset_layer_of_non_owner_is_masked(self):
        a, b, owners, shared = build(.1, .01)
        self.assertFalse(allowed(b, 1, CELL, owners, shared).any())
        self.assertTrue(allowed(a, 0, CELL, owners, shared).all())

    def test_agreeing_segments_share_a_cell(self):
        a, b, owners, shared = build(.001, .01)
        self.assertIn(((0, 0, 0), 1), shared)
        self.assertTrue(allowed(b, 1, CELL, owners, shared).all())

    def test_unowned_cell_is_allowed_and_bridges_only_go_there(self):
        a, b, owners, shared = build(.1, .01)
        elsewhere = a + [3.0, 0, 0]  # a cell no segment sampled
        self.assertTrue(allowed(elsewhere, 1, CELL, owners, shared).all())
        self.assertTrue(allowed(elsewhere, -1, CELL, owners, shared, unowned_only=True).all())
        self.assertFalse(allowed(a, -1, CELL, owners, shared, unowned_only=True).any())


if __name__ == '__main__':
    unittest.main()
