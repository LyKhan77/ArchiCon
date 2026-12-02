import importlib.util
import unittest

import numpy as np

from room_reconstruction.ownership import keep_in_rank_order, masked_by, segment_rank

REACH, TOLERANCE = .184, .007


def plane(axis, value, phase=0., spacing=.01, size=1.):
    """Dense samples on the plane `axis = value` over [0, size)^2 of the other two axes."""
    g = np.arange(0, size, spacing) + phase
    a, b = np.meshgrid(g, g)
    points = np.zeros((a.size, 3)); others = [i for i in range(3) if i != axis]
    points[:, others[0]], points[:, others[1]], points[:, axis] = a.ravel(), b.ravel(), value
    return points


def scene(*parts):
    """parts: (points, quality) or (points, quality, view direction) per segment id 0, 1, ..."""
    points = np.concatenate([p[0] for p in parts])
    segments = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(parts)])
    quality = np.concatenate([np.full(len(p[0]), p[1]) for p in parts])
    views = np.concatenate([np.tile(p[2] if len(p) > 2 else [0, 0, -1.], (len(p[0]), 1)) for p in parts])
    return points, segments, quality, views


class RankTests(unittest.TestCase):
    def test_rank_by_median_quality_then_lower_id(self):
        segments = np.array([0, 0, 1, 1, 2, 2]); quality = np.array([1., 3., 5., 5., 2., 2.])
        self.assertEqual(segment_rank(segments, quality), [1, 0, 2])


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'SciPy is only installed in the server geometry runtime')
class RankOrderTests(unittest.TestCase):
    def keep(self, *parts):
        points, segments, quality, views = scene(*parts)
        kept, rank = keep_in_rank_order(points, segments, quality, REACH, TOLERANCE, views)
        return [kept[segments == k] for k in range(len(parts))]

    def test_offset_layer_of_lower_segment_is_masked(self):
        better, worse = self.keep((plane(2, .5), 2.), (plane(2, .65, phase=.003), 1.))
        self.assertTrue(better.all()); self.assertFalse(worse.any())

    def test_agreeing_layer_is_kept(self):
        better, worse = self.keep((plane(2, .5), 2.), (plane(2, .501, phase=.003), 1.))
        self.assertTrue(better.all()); self.assertTrue(worse.all())

    def test_layer_beyond_reach_is_a_separate_surface(self):
        better, worse = self.keep((plane(2, .5), 2.), (plane(2, .8), 1.))
        self.assertTrue(worse.all())

    def test_floor_next_to_a_better_wall_is_kept(self):
        wall = plane(0, 0.)                               # x = 0, spanning y and z
        floor = plane(2, 0.) + [.005, 0, 0]               # z = 0, starting 5 mm from the wall
        better, worse = self.keep((wall, 2.), (floor, 1.))
        self.assertTrue(better.all()); self.assertTrue(worse.all())

    def test_masked_point_always_has_a_kept_replacement(self):
        rng = np.random.default_rng(4)
        parts = [(plane(2, .5 + .02 * k, phase=rng.uniform(0, .01)), float(3 - k)) for k in range(3)]
        points, segments, quality, views = scene(*parts)
        kept, _ = keep_in_rank_order(points, segments, quality, REACH, TOLERANCE, views)
        from scipy.spatial import cKDTree
        distance, _ = cKDTree(points[kept]).query(points[~kept])
        self.assertTrue((distance <= REACH).all())
        self.assertTrue(kept[segments == 0].all())

    def test_two_faces_of_a_wall_seen_from_opposite_rooms_are_both_kept(self):
        # Face 1 seen from below (room 1), face 2 0.15 above it seen from above (room 2): not duplicates.
        better, worse = self.keep((plane(2, .5), 2., [0, 0, -1.]), (plane(2, .65, phase=.003), 1., [0, 0, 1.]))
        self.assertTrue(better.all()); self.assertTrue(worse.all())

    def test_bridge_only_fills_where_no_kept_surface_is(self):
        kept_points = plane(2, .5)
        parallel = plane(2, .6, phase=.003)               # near and aligned: an owned area
        across = plane(0, 2.)                             # far from everything: unowned
        hit = masked_by(np.r_[parallel, across], kept_points, REACH, TOLERANCE, agree_allowed=False)
        self.assertTrue(hit[:len(parallel)].all()); self.assertFalse(hit[len(parallel):].any())


if __name__ == '__main__':
    unittest.main()
