import importlib.util
import unittest

import numpy as np

from room_reconstruction.ownership import allowed, assign_owners, cell_index, claims, conflicts, shared_cells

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


def dense_plane(z, phase, spacing=.01, size=1.):
    g = np.arange(0, size, spacing) + phase
    a, b = np.meshgrid(g, g)
    return np.c_[a.ravel(), b.ravel(), np.full(a.size, z)]


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'SciPy is only installed in the server geometry runtime')
class ConflictTests(unittest.TestCase):
    """Per-point conflicts: an offset layer leaks through cell ownership wherever it crosses into a cell its owner
    never sampled; the conflict test masks it whatever the grid phase."""

    def setup(self, offset, phase=.037, cell=.213):
        a, b = dense_plane(.5, phase), dense_plane(.5 + offset, phase + .003)
        points = np.r_[a, b]; segments = np.r_[np.zeros(len(a), int), np.ones(len(b), int)]
        quality = np.r_[np.full(len(a), 2.), np.full(len(b), 1.)]
        cells = cell_index(points, cell)
        owners = assign_owners(cells, segments, quality)
        claim = claims(cells, segments, quality)
        hit = conflicts(points, segments, claim, points, segments, claim, reach=.184, tolerance=.007)
        shared = shared_cells(points, cells, segments, owners, .007)
        keep = np.r_[allowed(a, 0, cell, owners, shared), allowed(b, 1, cell, owners, shared)] & ~hit
        return keep[:len(a)], keep[len(a):]

    def test_offset_layer_is_masked_at_any_grid_phase(self):
        for phase in (.0, .037, .1, .17):
            owner, other = self.setup(.15, phase)
            self.assertTrue(owner.all())
            self.assertFalse(other.any())

    def test_agreeing_layer_is_kept(self):
        owner, other = self.setup(.001)
        self.assertTrue(owner.all()); self.assertTrue(other.all())

    def test_layer_beyond_reach_is_a_separate_surface(self):
        owner, other = self.setup(.3)
        self.assertTrue(owner.all()); self.assertTrue(other.all())

    def test_bridge_layer_next_to_an_owned_surface_is_masked(self):
        a = dense_plane(.5, .0)
        segments = np.zeros(len(a), int); quality = np.ones(len(a)); cells = cell_index(a, .213)
        claim = claims(cells, segments, quality)
        bridge = dense_plane(.6, .0)
        hit = conflicts(bridge, np.full(len(bridge), -1), np.zeros(len(bridge)), a, segments, claim, reach=.184, tolerance=.007)
        self.assertTrue(hit.all())


if __name__ == '__main__':
    unittest.main()
