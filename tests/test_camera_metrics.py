"""Continuity metrics comparing camera reconstruction attempts."""
import unittest

import numpy as np

from room_reconstruction.camera_metrics import continuity_metrics, splits_closed


def frames(start, stop):
    return [{'frame_id': f'f{t:03d}', 'timestamp_seconds': float(t)} for t in range(start, stop + 1)]


def component(cid, rows, accepted=True, median=0.5, p95=1.5):
    return {'component_id': cid, 'accepted': accepted, 'frame_ids': [r['frame_id'] for r in rows],
            'quality': {'median_native_pixels': median, 'p95_native_pixels': p95}}


def cams(rows, xs):
    out = []
    for row, x in zip(rows, xs):
        c2w = np.eye(4); c2w[0, 3] = x
        out.append({'frame_id': row['frame_id'], 'timestamp_seconds': row['timestamp_seconds'], 'c2w': c2w.tolist()})
    return out


class ContinuityMetricsTests(unittest.TestCase):
    def test_largest_world_span_and_count_ignore_rejected(self):
        everything = frames(0, 60)
        a, b = frames(0, 10), frames(12, 40)
        comps = [component('component_000', a), component('component_001', b),
                 component('component_002', everything, accepted=False)]
        cameras = {'component_000': cams(a, range(len(a))), 'component_001': cams(b, range(len(b)))}
        metrics = continuity_metrics(everything, comps, cameras)
        self.assertEqual(metrics['world_count'], 2)
        self.assertEqual(metrics['registered_accepted'], len(a) + len(b))
        self.assertEqual(metrics['largest_world']['component_id'], 'component_001')
        self.assertEqual(metrics['largest_world']['span_seconds'], 28.0)
        self.assertEqual(metrics['residuals']['component_000'], {'median': 0.5, 'p95': 1.5})
        self.assertNotIn('component_002', metrics['residuals'])

    def test_speed_spike_ratio_and_time(self):
        rows = frames(0, 4)
        metrics = continuity_metrics(rows, [component('component_000', rows)],
                                     {'component_000': cams(rows, [0, 1, 2, 3, 13])})
        self.assertEqual(metrics['speed_spike']['component_id'], 'component_000')
        self.assertEqual(metrics['speed_spike']['ratio'], 10.0)
        self.assertEqual(metrics['speed_spike']['at_seconds'], 3.0)

    def test_speed_skips_export_error_and_zero_dt(self):
        rows = frames(0, 3)
        duplicate = cams(rows, [0, 1, 2, 3]) + cams([{'frame_id': 'f999', 'timestamp_seconds': 3.0}], [50])
        comps = [component('component_000', rows), component('component_001', frames(10, 12))]
        metrics = continuity_metrics(rows + frames(10, 12), comps,
                                     {'component_000': duplicate, 'component_001': []})
        self.assertEqual(metrics['speed_skipped'], ['component_001'])
        self.assertEqual(metrics['speed_spike']['ratio'], 1.0)

    def test_no_accepted_world(self):
        rows = frames(0, 3)
        metrics = continuity_metrics(rows, [component('component_000', rows, accepted=False)], {})
        self.assertEqual(metrics['world_count'], 0)
        self.assertIsNone(metrics['largest_world'])
        self.assertIsNone(metrics['speed_spike'])

    def test_splits_closed(self):
        baseline = [{'component_id': 'A', 'accepted': True, 'frame_ids': ['f1', 'f2']},
                    {'component_id': 'B', 'accepted': True, 'frame_ids': ['f3']}]
        rejected = [{'component_id': 'component_000', 'accepted': False, 'frame_ids': ['f1', 'f3']}]
        self.assertEqual(splits_closed(baseline, rejected, [('A', 'B')]),
                         [{'pair': ['A', 'B'], 'closed': False, 'component_id': None}])
        merged = rejected + [{'component_id': 'component_001', 'accepted': True, 'frame_ids': ['f2', 'f3']}]
        self.assertEqual(splits_closed(baseline, merged, [('A', 'B'), ('A', 'Z')]),
                         [{'pair': ['A', 'B'], 'closed': True, 'component_id': 'component_001'},
                          {'pair': ['A', 'Z'], 'closed': False, 'component_id': None}])

    def test_shared_boundary_frame_does_not_close_split(self):
        baseline = [{'component_id': 'A', 'accepted': True, 'frame_ids': ['f1', 'f2', 'f3']},
                    {'component_id': 'B', 'accepted': True, 'frame_ids': ['f3', 'f4']}]
        candidate = [{'component_id': 'component_000', 'accepted': True, 'frame_ids': ['f1', 'f2', 'f3']}]
        self.assertFalse(splits_closed(baseline, candidate, [('A', 'B')])[0]['closed'])
        candidate[0]['frame_ids'].append('f4')
        self.assertTrue(splits_closed(baseline, candidate, [('A', 'B')])[0]['closed'])


if __name__ == '__main__':
    unittest.main()
