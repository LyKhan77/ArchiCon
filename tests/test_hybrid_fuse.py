import importlib.util
from pathlib import Path
import unittest

import numpy as np

from room_reconstruction import hybrid_fuse


def at(x):
    P = np.eye(4); P[0, 3] = x
    return P


class FuseHelperTests(unittest.TestCase):
    def test_point_quality_prefers_confident_consistent_close_points(self):
        q = hybrid_fuse.point_quality
        base = q(np.array([2.]), np.array([1.]), .5, 1., 2.)
        self.assertAlmostEqual(q(np.array([2.]), np.array([2.]), .5, 1., 2.)[0], 2 * base[0])
        self.assertAlmostEqual(q(np.array([2.]), np.array([1.]), 1., 1., 2.)[0], 2 * base[0])
        self.assertAlmostEqual(q(np.array([1.]), np.array([1.]), .5, 1., 2.)[0], 2 * base[0])

    def test_all_cameras_list_each_frame_once_preferring_root(self):
        K = [[100, 0, 50], [0, 100, 80], [0, 0, 1]]
        placed = [dict(frame_id='f1', component='component_001', c2w=at(9), K=K, image_size=[100, 160], timestamp_seconds=1.),
                  dict(frame_id='f1', component='main', c2w=at(1), K=K, image_size=[100, 160], timestamp_seconds=1.),
                  dict(frame_id='f2', component='component_001', c2w=at(2), K=K, image_size=[100, 160], timestamp_seconds=2.)]
        lingbot = dict(f1=at(-1), f2=at(-2), f3=at(3))
        records = hybrid_fuse.all_cameras(lingbot, placed, 'main', np.eye(3), [10, 20], dict(f1=1., f2=2., f3=3.), set())
        self.assertEqual([r['frame_id'] for r in records], ['f1', 'f2', 'f3'])
        self.assertEqual(np.asarray(records[0]['c2w'])[0, 3], 1)
        self.assertEqual(records[2]['source'], 'lingbot')
        np.testing.assert_allclose(records[2]['K'], np.eye(3))
        self.assertEqual(records[2]['image_size'], [10, 20])

    def test_bridge_model_rows_are_unique_frames_preferring_root(self):
        ids = ['a', 'a', 'b', 'c', 'c', 'd']
        components = ['component_001', 'main', 'main', 'component_002', 'component_001', 'main']
        times = np.array([1., 1., 2., 3., 3., 9.])
        rows = hybrid_fuse.bridge_model_rows(times, ids, components, 'main', 1.5, 3)
        self.assertEqual([ids[k] for k in rows], ['a', 'b', 'c'])
        self.assertEqual(components[rows[0]], 'main')
        self.assertEqual(components[rows[2]], 'component_001')  # the larger non-root component

    def test_bridge_model_size_follows_the_root_surface_run(self):
        script = hybrid_fuse
        self.assertEqual(script.model_neighbours({'backend': {'multiview_neighbors': 5}}), 5)
        # Older S06 reports do not record it: the pipeline default applies.
        self.assertEqual(script.model_neighbours({'backend': {}}), 8)

    def test_accepted_bridges_join_the_model_nearest_in_time(self):
        script = hybrid_fuse
        ids, components, times = ['a', 'b', 'c', 'd'], ['main'] * 4, np.array([5., 6., 7., 8.])
        rows, chained = script.bridge_model(times, ids, components, 'main', 1., 3, {'x': 2., 'y': 1.5})
        self.assertEqual(chained, ['y', 'x'])
        self.assertEqual([ids[k] for k in rows], ['a'])
        rows, chained = script.bridge_model(times, ids, components, 'main', 1., 3, {})
        self.assertEqual([ids[k] for k in rows], ['a', 'b', 'c']); self.assertEqual(chained, [])

    def test_bridges_are_checked_nearest_to_placed_frames_first(self):
        order = hybrid_fuse.bridge_order({'p': 0., 'q': 2.5, 'r': 4.5, 's': 9.}, np.array([5., 6.]))
        self.assertEqual(order, ['r', 'q', 's', 'p'])

    def test_rejected_bridge_keeps_camera_but_no_geometry(self):
        script = hybrid_fuse
        reference = [dict(fitness=.6, inlier_rmse=.03), dict(fitness=.6, inlier_rmse=.03)]
        self.assertFalse(script.bridge_accepted(dict(fitness=.1, inlier_rmse=.03), reference))
        self.assertTrue(script.bridge_accepted(dict(fitness=.5, inlier_rmse=.03), reference))
        records = script.all_cameras(dict(f4=at(4)), [], 'main', np.eye(3), [10, 20], dict(f4=4.), {'f4'})
        self.assertEqual(records[0]['source'], 'bridge')


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'SciPy is only installed in the server geometry runtime')
class OwnAfterFreeSpaceTests(unittest.TestCase):
    def test_a_seen_through_ghost_layer_neither_survives_nor_removes_the_real_floor(self):
        g = np.arange(0, 1, .01); a, b = np.meshgrid(g, g)
        floor = np.c_[a.ravel(), b.ravel(), np.zeros(a.size)]
        ghost = floor + [.003, .003, .12]                     # a better-ranked floater 12 cm above the floor
        samples = dict(points=np.r_[ghost, floor], segments=np.r_[np.zeros(len(ghost), int), np.ones(len(floor), int)],
                       quality=np.r_[np.full(len(ghost), 2.), np.full(len(floor), 1.)],
                       views=np.tile([0, 0, 1.], (2 * len(floor), 1)), median_depth=1.5)
        eligible = np.r_[np.zeros(len(ghost), bool), np.ones(len(floor), bool)]   # free space removed the ghost
        kept, report = hybrid_fuse.own(samples, eligible, tolerance=.106, reach=.184)
        self.assertFalse(kept[:len(ghost)].any())
        self.assertTrue(kept[len(ghost):].all())
        self.assertEqual(report['dropped_without_replacement_within_reach'], 0)


class BridgeVerdictTests(unittest.TestCase):
    reference = [dict(fitness=.8, inlier_rmse=.01), dict(fitness=.6, inlier_rmse=.01)]

    def test_good_registration_is_accepted(self):
        self.assertEqual(hybrid_fuse.bridge_verdict(dict(fitness=.7, inlier_rmse=.01), self.reference), 'accepted')

    def test_too_little_overlap_to_test_is_unverified(self):
        self.assertEqual(hybrid_fuse.bridge_verdict(dict(fitness=.1, inlier_rmse=.01), self.reference), 'unverified')

    def test_no_correspondences_is_unverified_not_an_error(self):
        self.assertEqual(hybrid_fuse.bridge_verdict(dict(fitness=0., inlier_rmse=0.), self.reference), 'unverified')

    def test_no_correspondences_stay_unverified_when_the_reference_has_none_either(self):
        none = [dict(fitness=0., inlier_rmse=0.), dict(fitness=0., inlier_rmse=0.)]
        self.assertEqual(hybrid_fuse.bridge_verdict(dict(fitness=0., inlier_rmse=0.), none), 'unverified')

    def test_overlap_that_disagrees_is_rejected(self):
        self.assertEqual(hybrid_fuse.bridge_verdict(dict(fitness=.7, inlier_rmse=.05), self.reference), 'rejected')

    def test_unverified_low_detail_bridge_keeps_only_its_pose(self):
        script = hybrid_fuse
        self.assertEqual(script.bridge_verdict(dict(fitness=.1, inlier_rmse=.01), self.reference, low_detail=True), 'low_detail')
        self.assertEqual(script.bridge_verdict(dict(fitness=.7, inlier_rmse=.01), self.reference, low_detail=True), 'accepted')

    def test_low_detail_cameras_form_ranges_for_the_tour(self):
        ranges = hybrid_fuse.low_detail_ranges([0., 1., 2., 3., 4., 5.], [False, True, True, False, True, False])
        self.assertEqual(ranges, [dict(times=[1., 2.], frames=2), dict(times=[4., 4.], frames=1)])

    def test_accepted_and_unverified_bridges_are_fused_rejected_are_not(self):
        bridges = dict(a=('accepted', {}), b=('unverified', {}), c=('rejected', {}), d=('low_detail', {}))
        self.assertEqual(hybrid_fuse.fused_bridges(bridges), ['a', 'b'])

    def test_frames_by_source_counts_every_camera_once(self):
        records = [dict(frame_id='p', source='placed'), dict(frame_id='f1', source='bridge'), dict(frame_id='f2', source='bridge'),
                   dict(frame_id='f3', source='bridge'), dict(frame_id='f4', source='lingbot')]
        rows = [dict(frame_id='f1', verdict='accepted'), dict(frame_id='f2', verdict='unverified'), dict(frame_id='f3', verdict='rejected')]
        self.assertEqual(hybrid_fuse.frames_by_source(records, rows),
                         dict(placed=1, bridge_accepted=1, bridge_unverified=1, pose_only=2, low_detail=0))


class PathTests(unittest.TestCase):
    def test_step_within_the_fastest_group_motion_passes(self):
        self.assertEqual(hybrid_fuse.path_breaks([0, 1, 2], [[0, 0, 0], [1, 0, 0], [2, 0, 0]], 1.), [])

    def test_jump_beyond_it_is_a_break(self):
        self.assertEqual(hybrid_fuse.path_breaks([0, 1, 2], [[0, 0, 0], [1, 0, 0], [4.5, 0, 0]], 1.), [1])

    def test_a_long_time_gap_allows_a_longer_step(self):
        self.assertEqual(hybrid_fuse.path_breaks([0, 1, 4], [[0, 0, 0], [1, 0, 0], [4.5, 0, 0]], 1.), [])

    def test_path_report_names_breaks_by_tour_frame_number_and_time(self):
        report = hybrid_fuse.path_report(['a', 'b', 'c'], [0., 1., 2.], [[0, 0, 0], [1, 0, 0], [4.5, 0, 0]], 1.)
        self.assertEqual(report['max_step'], 3.5)
        self.assertEqual(report['breaks'], [dict(frames=['b', 'c'], numbers=[2, 3], times=[1., 2.], step=3.5, bound=2.)])


class TrustedCarryTests(unittest.TestCase):
    def test_bridge_between_a_placed_frame_and_a_corrected_bridge_follows_the_correction(self):
        # LingBot walks along x one unit per second; ICP moved the accepted bridge at t = 2 by +3.
        lingbot = dict(p=at(0), q=at(2), b=at(1))
        trusted = dict(p=(0., at(0)), q=(2., at(5)))
        pose = hybrid_fuse.carry_from_trusted(1., lingbot['b'], trusted, lingbot, 1.)
        self.assertAlmostEqual(pose[0, 3], 2.5)

    def test_a_frame_where_the_lingbot_path_jumps_does_not_carry_its_bridge(self):
        # LingBot turns q by 90 degrees; r, right after it, agrees with p again. The walk is 1 unit per second along x.
        turned = at(2); turned[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        lingbot = dict(p=at(0), b=at(1), q=turned, r=at(3))
        trusted = dict(p=(0., at(0)), q=(2., at(2)), r=(3., at(3)))
        pose = hybrid_fuse.carry_from_trusted(1., lingbot['b'], trusted, lingbot, 1., unsteady={'q'})
        np.testing.assert_allclose(pose, at(1), atol=1e-9)

    def test_bridge_after_the_last_trusted_frame_is_carried_from_it_alone(self):
        lingbot = dict(p=at(0), q=at(2), b=at(3))
        pose = hybrid_fuse.carry_from_trusted(3., lingbot['b'], dict(p=(0., at(0)), q=(2., at(5))), lingbot, 1.)
        self.assertAlmostEqual(pose[0, 3], 6.)



class FloaterSummaryTests(unittest.TestCase):
    def test_a_camera_without_usable_depth_is_reported_as_unknown(self):
        summary = hybrid_fuse.floater_summary([.1, None, .3])
        self.assertEqual(summary, dict(median=.2, p90=.28, per_camera=[.1, None, .3]))


class WorldComponentTests(unittest.TestCase):
    def test_world_component_points_at_hash_bound_files(self):
        component = hybrid_fuse.world_component(Path('/r'), Path('/r/outputs/x/fuse'), ['main', 'component_001'])
        self.assertEqual(component['id'], 'world')
        self.assertEqual(component['mesh'], 'outputs/x/fuse/world.glb')
        self.assertEqual(component['cameras'], 'outputs/x/fuse/undistorted/cameras.json')
        self.assertEqual(component['render_manifest'], 'outputs/x/fuse/render-manifest.json')
        self.assertEqual(component['source_component_ids'], ['main', 'component_001'])

if __name__ == '__main__':
    unittest.main()
