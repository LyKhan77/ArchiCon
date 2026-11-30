import unittest

from room_reconstruction.loop_pairs import coverage_diff, long_range_pairs


def scene(times, shared=None, centers=None, axes=None):
    """Frames f<t> at the given times, each seeing its own point plus shared ones."""
    ids = [f'f{t:g}' for t in times]
    points = {fid: {1000 + i} for i, fid in enumerate(ids)}
    for group, pts in (shared or {}).items():
        for fid in group:
            points[fid] |= set(pts)
    centers = centers or {fid: [float(i), 0.0, 0.0] for i, fid in enumerate(ids)}
    axes = axes or {fid: [0.0, 0.0, 1.0] for fid in ids}
    return points, dict(zip(ids, map(float, times))), centers, axes


class LongRangePairsTests(unittest.TestCase):
    def test_pairs_need_gap_shared_points_and_different_baseline_areas(self):
        points, times, centers, axes = scene([0, 10, 25], shared={('f0', 'f25'): [1, 2], ('f0', 'f10'): [3]})
        same = {'f0': 'main', 'f10': 'main', 'f25': 'main'}
        self.assertEqual(long_range_pairs(points, times, centers, axes, same), [])
        split = {'f0': 'a', 'f10': 'a', 'f25': 'b'}
        rows = long_range_pairs(points, times, centers, axes, split)
        self.assertEqual([(r['a']['frame_id'], r['b']['frame_id'], r['shared']) for r in rows], [('f0', 'f25', 2)])
        self.assertEqual((rows[0]['a']['t'], rows[0]['b']['t']), (0.0, 25.0))

    def test_unregistered_baseline_frame_counts_as_new_link(self):
        points, times, centers, axes = scene([0, 30], shared={('f0', 'f30'): [7]})
        rows = long_range_pairs(points, times, centers, axes, {'f0': 'main'})
        self.assertEqual(len(rows), 1)

    def test_best_pair_per_bucket_and_limit(self):
        times = [i * 5 for i in range(12)] + [100 + i * 5 for i in range(12)]
        shared = {(f'f{i * 5:g}', f'f{100 + i * 5:g}'): range(i + 1) for i in range(12)}
        shared[('f0', 'f105')] = range(50)  # same first bucket, other second bucket
        points, ts, centers, axes = scene(times, shared=shared)
        baseline = {fid: ('a' if ts[fid] < 100 else 'b') for fid in points}
        rows = long_range_pairs(points, ts, centers, axes, baseline)
        self.assertEqual(len(rows), 8)
        self.assertEqual([r['bucket_shared'] for r in rows], sorted((r['bucket_shared'] for r in rows), reverse=True))
        self.assertEqual((rows[0]['a']['frame_id'], rows[0]['b']['frame_id'], rows[0]['shared']), ('f0', 'f105', 50))

    def test_angle_and_distance_steps(self):
        centers = {'f0': [0.0, 0, 0], 'f1': [1.0, 0, 0], 'f2': [2.0, 0, 0], 'f30': [3.0, 0, 0]}
        axes = {'f0': [0.0, 0, 1], 'f1': [0.0, 0, 1], 'f2': [0.0, 0, 1], 'f30': [1.0, 0, 0]}
        points, times, _, _ = scene([0, 1, 2, 30], shared={('f0', 'f30'): [5]})
        rows = long_range_pairs(points, times, centers, axes, {'f0': 'a', 'f30': 'b'})
        self.assertAlmostEqual(rows[0]['angle_degrees'], 90.0)
        self.assertAlmostEqual(rows[0]['distance_steps'], 3.0)


class CoverageDiffTests(unittest.TestCase):
    def test_coverage_diff_lost_ranges(self):
        times = {f'f{t}': float(t) for t in range(1, 10)}
        baseline = {'f1': 'a', 'f2': 'a', 'f3': 'a', 'f7': 'b', 'f8': 'b'}
        continuity = {'f1': 'main', 'f2': 'main', 'f8': 'main', 'f9': 'main'}
        diff = coverage_diff(times, baseline, continuity)
        self.assertEqual(diff['baseline'], dict(frames=5, areas=2))
        self.assertEqual(diff['continuity'], dict(frames=4, areas=1))
        self.assertEqual(diff['lost'], [dict(start=3.0, end=3.0), dict(start=7.0, end=7.0)])

    def test_consecutive_lost_frames_form_one_range(self):
        times = {f'f{t}': float(t) for t in range(1, 6)}
        diff = coverage_diff(times, {k: 'a' for k in times}, {'f1': 'm', 'f5': 'm'})
        self.assertEqual(diff['lost'], [dict(start=2.0, end=4.0)])


if __name__ == '__main__':
    unittest.main()
