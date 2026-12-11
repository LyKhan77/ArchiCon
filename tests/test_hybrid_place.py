import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from room_reconstruction import hybrid_place
from room_reconstruction import pipeline_steps as steps


class LingbotCentresTests(unittest.TestCase):
    def test_lingbot_centres_map_names_to_frame_ids(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            w2c = np.zeros((2, 3, 4)); w2c[:, :, :3] = np.eye(3)
            w2c[0, :, 3], w2c[1, :, 3] = [-1, -2, -3], [-4, -5, -6]  # t = -centre with R = I
            np.savez(tmp / 'predictions.npz', names=np.array(['keyframe_000000.jpg', 'keyframe_000001.jpg']),
                     extrinsic_w2c=w2c)
            rows = [dict(frame_id='source_000010', image_path='frames/keyframe_000000.jpg'),
                    dict(frame_id='source_000020', image_path='frames/keyframe_000001.jpg')]
            centres = hybrid_place.lingbot_centres(tmp / 'predictions.npz', rows)
        np.testing.assert_allclose(centres['source_000010'], [1, 2, 3])
        np.testing.assert_allclose(centres['source_000020'], [4, 5, 6])


def make_run(base, frames, name='run'):
    run = Path(base) / name; run.mkdir()
    artifacts = []
    for frame_id, time in frames:
        np.savez(run / f'{frame_id}.npz', depth=np.full((4, 4), 2.0, np.float32), K=np.eye(3), w2c=np.eye(4)[:3])
        artifacts.append(dict(frame_id=frame_id, timestamp_seconds=time, file=f'{frame_id}.npz'))
    (run / 'report.json').write_text(json.dumps(dict(artifacts=artifacts)))
    return run


class LoadDepthRunTests(unittest.TestCase):
    def test_load_depth_run_orders_frames_by_time(self):
        with TemporaryDirectory() as tmp:
            run = make_run(tmp, [('f_b', 2.0), ('f_a', 1.0)])  # written out of time order
            data = hybrid_place.load_depth_run(run)
        self.assertEqual(data['frame_ids'], ['f_a', 'f_b'])
        self.assertEqual(data['depth'].shape[0], 2)
        np.testing.assert_array_equal(data['times'], [1.0, 2.0])

    def test_components_come_from_the_given_depth_runs(self):
        with TemporaryDirectory() as tmp:
            runs = dict(main=make_run(tmp, [('f_a', 1.0)], 'job_S05_depth_main_001'),
                        component_001=make_run(tmp, [('f_b', 2.0)], 'job_S05_depth_component_001_001'))
            components = hybrid_place.load_components(runs)
        self.assertEqual(components['main'][0], 'job_S05_depth_main_001')
        self.assertEqual(components['component_001'][1]['frame_ids'], ['f_b'])


class PlacementGateTests(unittest.TestCase):
    def test_junctions_must_agree_half_as_well_as_consecutive_frames(self):
        consistent = hybrid_place.placement_consistent
        def after(junction, pairs=40):
            return dict(sequence=dict(gap1=dict(within_5pct=.96)), junction=dict(pairs=pairs, within_5pct=junction))
        self.assertTrue(consistent(after(.73)))
        self.assertFalse(consistent(after(.17)))
        self.assertTrue(consistent(after(None, pairs=0)))  # one component: no junction to check


class PlanEdgesTests(unittest.TestCase):
    def test_odometry_within_component_junctions_across_and_loops_from_revisits(self):
        # Frames in time order: main segs 0,1 then interleaved a/b (segs 2,3), then main seg 4 again.
        segments = np.array([0, 0, 1, 1, 2, 3, 2, 3, 4, 4])
        labels = np.array(['main'] * 4 + ['a', 'b', 'a', 'b'] + ['main'] * 2)
        odometry, junctions, loops = hybrid_place.plan_edges(segments, labels, [(0, 9), (2, 3)])
        self.assertEqual(odometry, [(0, 1), (1, 4)])
        self.assertEqual(junctions, [(1, 2), (2, 3), (3, 4)])
        self.assertEqual(loops, [(0, 4)])


class OdometryFloorTests(unittest.TestCase):
    def test_odometry_without_overlap_gets_the_median_information_and_leaves_the_reference(self):
        info = [np.eye(6) * w for w in (100., 300., 0.)]
        odometry = [dict(fitness=.6, inlier_rmse=.03, information=info[0]), dict(fitness=.8, inlier_rmse=.04, information=info[1]),
                    dict(fitness=0., inlier_rmse=0., information=info[2])]
        floored, reference = hybrid_place.floor_odometry(odometry)
        np.testing.assert_allclose(floored[2]['information'], np.eye(6) * 200.)
        np.testing.assert_allclose(floored[0]['information'], info[0])
        self.assertEqual(len(reference), 2)


class EdgeAgreementTests(unittest.TestCase):
    def test_edge_kept_only_when_it_raises_agreement_of_its_pairs(self):
        # Both frames see a wall at z = 2; frame 1 is placed 0.2 too far back, so its depth lands at z = 1.8.
        K = np.array([[50., 0, 32], [0, 50., 24], [0, 0, 1]])
        w2c = np.stack([np.eye(4), np.eye(4)])[:, :3]; w2c[1, 2, 3] = .2
        frames = dict(depth=np.full((2, 48, 64), 2.0), K=np.stack([K, K]), w2c=w2c)
        segments = np.array([0, 1]); fix = np.eye(4); fix[2, 3] = .2  # maps segment 1 points onto segment 0
        gain = hybrid_place.raises_agreement
        self.assertTrue(gain(frames, segments, 0, 1, fix, [(0, 1)]))
        self.assertFalse(gain(frames, segments, 0, 1, np.eye(4), [(0, 1)]))

    def test_edge_that_pushes_the_view_out_of_overlap_is_not_kept(self):
        # Fixing the depth but also sliding frame 1 sideways leaves a sliver that agrees; overlap collapses.
        K = np.array([[50., 0, 32], [0, 50., 24], [0, 0, 1]])
        w2c = np.stack([np.eye(4), np.eye(4)])[:, :3]; w2c[1, 2, 3] = .2
        frames = dict(depth=np.full((2, 48, 64), 2.0), K=np.stack([K, K]), w2c=w2c)
        slide = np.eye(4); slide[0, 3], slide[2, 3] = 2.3, .2
        self.assertFalse(hybrid_place.raises_agreement(frames, np.array([0, 1]), 0, 1, slide, [(0, 1)]))

    def test_best_corrections_refuses_loops_that_cost_more_agreement_along_the_walk(self):
        # Frames 1 and 2 share a segment. Moving it makes the revisit (0, 2) agree and breaks the walk (0, 1): long
        # video, where two ICP loops turned the last 25 s by 15 degrees.
        K = np.array([[50., 0, 32], [0, 50., 24], [0, 0, 1]])
        w2c = np.stack([np.eye(4)] * 3)[:, :3]; w2c[2, 2, 3] = .2
        frames = dict(depth=np.full((3, 48, 64), 2.0), K=np.stack([K] * 3), w2c=w2c)
        fix = np.eye(4); fix[2, 3] = .2
        options = [('without', [np.eye(4), np.eye(4)]), ('with', [np.eye(4), fix])]
        def chosen(walk):
            return hybrid_place.best_corrections(frames, np.array([0, 1, 1]), {0: 0, 1: 1}, [(0, 2)], options, walk)[1]
        self.assertEqual(chosen([(0, 1)]), 'without')
        self.assertEqual(chosen([]), 'with')

    def test_best_corrections_picks_the_option_with_higher_agreement(self):
        K = np.array([[50., 0, 32], [0, 50., 24], [0, 0, 1]])
        w2c = np.stack([np.eye(4), np.eye(4)])[:, :3]; w2c[1, 2, 3] = .2
        frames = dict(depth=np.full((2, 48, 64), 2.0), K=np.stack([K, K]), w2c=w2c)
        fix = np.eye(4); fix[2, 3] = .2
        script = hybrid_place
        refined, chosen = script.best_corrections(frames, np.array([0, 1]), {0: 0, 1: 1}, [(0, 1)],
                                                  [('without', [np.eye(4), np.eye(4)]), ('with', [np.eye(4), fix])])
        self.assertEqual(chosen, 'with')
        np.testing.assert_allclose(np.linalg.inv(np.r_[refined[1], [[0, 0, 0, 1]]])[:3, 3], 0, atol=1e-9)


class GridTests(unittest.TestCase):
    def test_depth_on_another_grid_is_resampled_with_scaled_intrinsics(self):
        K = np.array([[100., 0, 21.5], [0, 100., 37.5], [0, 0, 1]])
        depth = np.arange(76 * 44, dtype=np.float32).reshape(76, 44)
        out, K2 = hybrid_place.to_grid(depth, K, (76, 42))
        self.assertEqual(out.shape, (76, 42))
        np.testing.assert_allclose(K2[0], [100 * 42 / 44, 0, (21.5 + .5) * 42 / 44 - .5])
        np.testing.assert_allclose(K2[1], K[1])
        same, K3 = hybrid_place.to_grid(depth, K, (76, 44))
        self.assertIs(same, depth); np.testing.assert_allclose(K3, K)


class CameraGroupTests(unittest.TestCase):
    def test_components_sharing_cameras_move_as_one_body_and_keep_their_depth_source(self):
        # main and component_001 register frames 6-11 in both worlds; LingBot drifts far over component_001's own frames.
        rng = np.random.default_rng(2); c2w = []
        for _ in range(18):
            q, r = np.linalg.qr(rng.normal(size=(3, 3))); q = q * np.sign(np.diag(r)); q = q if np.linalg.det(q) > 0 else -q
            E = np.eye(4); E[:3, :3] = q; E[:3, 3] = rng.normal(size=3) * 3; c2w.append(E)
        S = np.diag([.5, .5, .5, 1.]); S[:3, 3] = [1, 2, 3]  # component_001 world -> main world
        def component(ids, M):
            w2c = np.stack([np.linalg.inv(np.linalg.inv(M) @ c2w[k] @ np.diag([M[0, 0]] * 3 + [1]))[:3] for k in ids])
            n = len(ids)
            return dict(frame_ids=[f'f{k:02d}' for k in ids], times=np.array(ids, float), w2c=w2c,
                        depth=np.ones((n, 4, 4), np.float32), K=np.stack([np.eye(3)] * n))
        components = dict(main=('run_main', component(range(0, 12), np.eye(4))),
                          component_001=('run_001', component(range(6, 18), S)))
        lingbot = {f'f{k:02d}': c2w[k][:3, 3] + (rng.normal(size=3) * 5 if k >= 12 else 0) for k in range(18)}
        script = hybrid_place
        groups = script.shared_camera_groups(components)
        placed, frames = script.place(components, lingbot, groups)
        self.assertEqual(sorted(placed['accepted']), ['component_001', 'main'])
        self.assertEqual(set(frames['labels']), {'main'})  # one body for refinement
        self.assertEqual(sorted(set(frames['component'])), ['component_001', 'main'])  # depth still read from its own run
        for k, fid in enumerate(frames['frame_ids']):
            np.testing.assert_allclose(script.centre(frames['w2c'][k]), c2w[int(fid[1:])][:3, 3], atol=1e-6)


class ContinuityTests(unittest.TestCase):
    def walk(self, offset):
        # component_003 takes the first 5 frames, main the next 10: a frame every .35 s, .1 apart along x.
        times = np.arange(15) * .35
        centres = np.c_[np.arange(15) * .1, np.zeros(15), np.zeros(15)]
        centres[:5] += offset
        return times, centres, np.array(['component_003'] * 5 + ['main'] * 10)

    def test_group_the_camera_would_have_to_jump_to_is_discontinuous(self):
        times, centres, labels = self.walk([0, 2.3, 0])  # lantai2 at keyframe interval 16: 2.35 m in .82 s
        self.assertEqual(hybrid_place.discontinuous_groups(times, centres, centres, labels, 'main'), ['component_003'])

    def test_offset_within_one_frame_of_the_fastest_motion_is_continuous(self):
        times, centres, labels = self.walk([0, .15, 0])
        self.assertEqual(hybrid_place.discontinuous_groups(times, centres, centres, labels, 'main'), [])


class SecondChanceTests(unittest.TestCase):
    def frames(self, candidate_offset):
        # A wall at z = 2 seen by five cameras in time order; the candidate's camera may sit too far back.
        K = np.array([[50., 0, 32], [0, 50., 24], [0, 0, 1]])
        w2c = np.stack([np.eye(4)] * 5)[:, :3].copy(); w2c[3, 2, 3] = candidate_offset
        labels = np.array(['main', 'component_001', 'main', 'component_003', 'main'])
        return dict(depth=np.full((5, 48, 64), 2.0), K=np.stack([K] * 5), w2c=w2c), labels

    def test_candidate_with_junctions_as_good_as_accepted_ones_is_accepted(self):
        frames, labels = self.frames(0.)
        verdict = hybrid_place.candidate_verdicts(frames, frames['w2c'], labels, ['component_003'])
        self.assertTrue(verdict['component_003']['accepted'])

    def test_candidate_whose_junctions_disagree_is_rejected(self):
        frames, labels = self.frames(.2)
        verdict = hybrid_place.candidate_verdicts(frames, frames['w2c'], labels, ['component_003'])
        self.assertFalse(verdict['component_003']['accepted'])
        self.assertEqual(verdict['component_003']['reference'], 1.0)


class DemotionTests(unittest.TestCase):
    frames = SecondChanceTests.frames

    def test_group_with_the_worst_junctions_is_demoted(self):
        frames, labels = self.frames(.2)
        self.assertEqual(hybrid_place.worst_junction_group(frames, frames['w2c'], labels, 'main'), 'component_003')

    def test_root_is_never_demoted_and_root_alone_gives_none(self):
        frames, _ = self.frames(0.)
        only_root = np.array(['main'] * 5)
        self.assertIsNone(hybrid_place.worst_junction_group(frames, frames['w2c'], only_root, 'main'))

    def test_group_speed_is_the_fastest_motion_inside_one_group(self):
        times = [0., 1., 2., 3.]; motion = [[0, 0, 0], [1, 0, 0], [5, 0, 0], [5.5, 0, 0]]
        self.assertAlmostEqual(hybrid_place.max_group_speed(times, motion, ['a', 'a', 'b', 'b']), 1.0)


class NoRevisitTests(unittest.TestCase):
    def test_without_revisits_the_distance_comes_from_the_root_lingbot_fit(self):
        # Root centres span 10 units along x; LingBot fits them with a 2% residual: carried frames may be 0.2 off.
        w2c = np.stack([np.eye(4)[:3]] * 3); w2c[:, 0, 3] = [0., -5., -10.]   # centres 0, 5, 10
        frames = dict(w2c=w2c, labels=np.array(['main', 'main', 'main']))
        edges = hybrid_place.edges_without_revisits(dict(root='main', fit=dict(main=dict(rms_rel=.02))), frames)
        self.assertAlmostEqual(edges['max_distance'], .2)
        self.assertAlmostEqual(edges['voxel'], .05)
        self.assertEqual(edges['skipped'], 'no revisit pairs')



class PlaceWorldTests(unittest.TestCase):
    def test_root_fit_failure_is_a_named_stop_with_a_report(self):
        # root 'main' shares only two frames with LingBot: trimmed_similarity cannot fit
        components = {'main': ('d1', dict(frame_ids=['a', 'b', 'c'], times=np.array([0., 1., 2.]),
                                         w2c=np.stack([np.eye(4)[:3]] * 3), depth=np.ones((3, 4, 4)), K=np.stack([np.eye(3)] * 3)))}
        lingbot = {'a': np.zeros(3), 'b': np.ones(3)}
        with self.assertRaises(hybrid_place.PlacementStop) as caught:
            hybrid_place.place_world(components, lingbot, 'CPU:0')
        self.assertEqual(caught.exception.stop, 'root_fit_failed')
        self.assertEqual(caught.exception.report['stop'], 'root_fit_failed')
        self.assertIn('LingBot', caught.exception.report['reason'])

    def test_place_command_uses_the_geometry_runtime(self):
        command = steps.stage_command(Path('/r'), 'place', config='c.json')
        self.assertEqual(command[:2], ['/r/.venv-geometry/bin/python', '/r/scripts/run_hybrid_place.py'])

if __name__ == '__main__':
    unittest.main()
