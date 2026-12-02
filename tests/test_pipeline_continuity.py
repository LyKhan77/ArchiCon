import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from room_reconstruction import pipeline_continuity as continuity
from room_reconstruction.pipeline_state import AwaitingLoopCheck, WaitingResources
from room_reconstruction.provenance import sha256_file

FLAGS = dict(matching='sequential', overlap=32, quadratic_overlap=True, loop_detection=True,
             vocab_tree_path='models/colmap/vocab_tree_faiss_flickr100K_words256K.bin', seed_features_only=True,
             fixed_intrinsics_from='component_000', min_model_size=10, merge_shared_models=True)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


class ChooseCameraTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = root = Path(self.tmp.name).resolve()
        self.job_dir = root / 'outputs/jobs/job1'; self.job_dir.mkdir(parents=True)
        self.audit = root / 'outputs/audit'; self.audit.mkdir(parents=True)
        self.camera = root / 'outputs/baseline'; write(self.camera / 'report.json', dict(components=[]))
        self.job = dict(job_id='job1', input_sha256='sha', processing=dict(continuity=dict(enabled=True)))
        self.pairs = [dict(a=dict(frame_id='f0', t=0.0), b=dict(frame_id='f9', t=30.0), shared=40)]
        self.fail_continuity = None
        self.runner = Mock(); self.runner.run.side_effect = self.execute
        self.disjoint = [dict(id='main', frames=[{'frame_id': 'f0'}]), dict(id='component_001', frames=[{'frame_id': 'f9'}])]
        self.area_map = {}
        self.areas = patch.object(continuity, 'accepted_areas',
                                  side_effect=lambda root, run: self.area_map.get(Path(run).name, self.disjoint))
        self.areas.start(); self.addCleanup(self.areas.stop)
        valid = patch('room_reconstruction.pipeline_steps._validate_camera'); valid.start(); self.addCleanup(valid.stop)

    def execute(self, stage, inputs, params, command, **kwargs):
        if stage == 'S03_continuity':
            if self.fail_continuity:
                raise self.fail_continuity
            run = self.root / 'outputs/continuity'; run.mkdir(exist_ok=True)
            return run
        run = self.root / 'outputs/pairs'
        write(run / 'loop-pairs.json', dict(schema_version=1, pairs=self.pairs, coverage={}))
        return run

    def choose(self):
        return continuity.choose_camera(self.root, self.job_dir, self.job, self.audit, self.camera, self.runner,
                                        dict(timeout=10), 'configs/paths.server.yaml')

    def state(self):
        return json.loads((self.job_dir / continuity.STATE_FILE).read_text())

    def decide(self, decision, **override):
        evidence = self.root / 'outputs/pairs/loop-pairs.json'
        write(self.job_dir / continuity.DECISION_FILE, dict(dict(decision=decision, pairs_run='pairs',
              loop_pairs_sha256=sha256_file(evidence)), **override))

    def stages(self):
        return [c.args[0] for c in self.runner.run.call_args_list]

    def test_single_area_baseline_skips_continuity(self):
        with patch.object(continuity, 'accepted_areas', return_value=[{}]):
            self.assertEqual(self.choose(), self.camera)
        self.assertEqual(self.stages(), [])

    def test_disabled_config_skips_continuity(self):
        self.job['processing'] = {}
        self.assertEqual(self.choose(), self.camera)
        self.assertEqual(self.stages(), [])

    def test_no_new_links_continues_with_baseline(self):
        self.pairs = []
        self.assertEqual(self.choose(), self.camera)
        self.assertEqual(self.state()['status'], 'no_new_links')

    def test_pairs_without_decision_raise_awaiting(self):
        with self.assertRaises(AwaitingLoopCheck):
            self.choose()
        state = self.state()
        self.assertEqual((state['status'], state['pairs_run'], state['baseline_run'], state['continuity_run']),
                         ('awaiting', 'pairs', 'baseline', 'continuity'))
        self.assertEqual(state['loop_pairs_sha256'], sha256_file(self.root / 'outputs/pairs/loop-pairs.json'))

    def test_resume_without_decision_pauses_again(self):
        for _ in range(2):
            with self.assertRaises(AwaitingLoopCheck):
                self.choose()
        self.assertNotIn('S05_depth_main', self.stages())

    def test_approved_decision_returns_continuity_camera(self):
        with self.assertRaises(AwaitingLoopCheck):
            self.choose()
        self.decide('approved')
        self.assertEqual(self.choose(), self.root / 'outputs/continuity')
        self.assertEqual((self.state()['status'], self.state()['decision']), ('decided', 'approved'))

    def test_rejected_decision_returns_baseline(self):
        with self.assertRaises(AwaitingLoopCheck):
            self.choose()
        self.decide('rejected')
        self.assertEqual(self.choose(), self.camera)

    def test_stale_decision_asks_for_a_new_check(self):
        # Different pair evidence (e.g. a COLMAP rerun) needs a new user check, not a hard failure.
        with self.assertRaises(AwaitingLoopCheck):
            self.choose()
        self.decide('approved', loop_pairs_sha256='0' * 64)
        with self.assertRaises(AwaitingLoopCheck):
            self.choose()
        state = self.state()
        self.assertEqual(state['status'], 'awaiting')
        self.assertEqual(state['loop_pairs_sha256'], sha256_file(self.root / 'outputs/pairs/loop-pairs.json'))
        self.assertNotIn('S05_depth_main', self.stages())

    def test_decision_survives_rerun_with_identical_evidence(self):
        with self.assertRaises(AwaitingLoopCheck):
            self.choose()
        self.decide('approved', pairs_run='pairs_A001')  # the same evidence, produced by an earlier attempt
        self.assertEqual(self.choose().name, 'continuity')
        self.assertEqual((self.state()['status'], self.state()['decision']), ('decided', 'approved'))

    def test_overlapping_unmerged_areas_fall_back_to_baseline(self):
        self.area_map['continuity'] = [dict(id='main', frames=[{'frame_id': 'f0'}, {'frame_id': 'f5'}]),
                                       dict(id='component_001', frames=[{'frame_id': 'f5'}, {'frame_id': 'f9'}])]
        self.assertEqual(self.choose(), self.camera)
        self.assertEqual(self.stages(), ['S03_continuity'])
        self.assertEqual(self.state()['status'], 'continuity_overlap_unmerged')
        self.assertEqual(self.state()['overlaps'], [['main', 'component_001']])
        self.assertEqual(self.state()['continuity_run'], 'continuity')

    def test_unreadable_continuity_areas_fall_back_to_baseline(self):
        def areas(root, run):
            if Path(run).name == 'continuity':
                raise FileNotFoundError('cameras.json')
            return self.disjoint
        with patch.object(continuity, 'accepted_areas', side_effect=areas):
            self.assertEqual(self.choose(), self.camera)
        self.assertEqual(self.state()['status'], 'continuity_failed')
        self.assertIn('FileNotFoundError', self.state()['reason'])

    def test_disjoint_areas_still_reach_loop_check(self):
        with self.assertRaises(AwaitingLoopCheck):
            self.choose()
        self.assertEqual(self.stages(), ['S03_continuity', 'S03L_loop_pairs'])

    def test_continuity_failure_falls_back_to_baseline(self):
        self.fail_continuity = RuntimeError('Merged model reprojection error 3.1 px exceeds 1.5x')
        self.assertEqual(self.choose(), self.camera)
        self.assertEqual(self.state()['status'], 'continuity_failed')
        self.assertIn('reprojection error', self.state()['reason'])
        self.assertEqual(self.stages(), ['S03_continuity'])

    def test_waiting_resources_propagates(self):
        self.fail_continuity = WaitingResources('Host MemAvailable dropped below 2 GiB')
        with self.assertRaises(WaitingResources):
            self.choose()

    def test_continuity_params_match_e3_flags(self):
        with self.assertRaises(AwaitingLoopCheck):
            self.choose()
        call = self.runner.run.call_args_list[0]
        params = call.args[2]
        self.assertEqual({k: params[k] for k in FLAGS}, FLAGS)
        self.assertEqual(params['seed_database_run'], 'baseline')
        command = call.args[3]
        for flag in ('--seed-features-only', '--merge-shared-models', '--quadratic-overlap', '--loop-detection'):
            self.assertIn(flag, command)
        self.assertEqual(command[command.index('--min-model-size') + 1], '10')


class WorkerAwaitingTests(unittest.TestCase):
    def test_worker_reports_awaiting_loop_check(self):
        spec = importlib.util.spec_from_file_location('pipeline_worker_loop', Path(__file__).parents[1] / 'scripts/pipeline_worker.py')
        worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config = write(root / 'configs/server.json', dict(profile='server', paths=dict(project_root=str(root))))
            directory = root / 'outputs/job1'
            write(directory / 'job.json', dict(job_id='job1', machine_config=str(config.relative_to(root))))
            with patch.object(worker, 'run_server', side_effect=AwaitingLoopCheck('pairs_A001')), patch.object(worker, 'StageRunner'):
                self.assertEqual(worker.process_job(root, 'job1'), 76)
            state = json.loads((directory / 'worker-status.json').read_text())
            self.assertEqual((state['execution_status'], state['reason']), ('awaiting_loop_check', 'pairs_A001'))


if __name__ == '__main__':
    unittest.main()


class DecisionAndControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = root = Path(self.tmp.name).resolve()
        self.directory = root / 'outputs/jobs/job'; self.directory.mkdir(parents=True)
        self.job = dict(job_id='job', transport={'mode': 'local'}, delivery_root='end_product', input_video='raw_videos/v.MOV',
                        local_input_video='raw_videos/v.MOV', input_sha256='x', machine_config='configs/m.yaml')
        evidence = write(self.directory / 'qa/loop-check/loop-pairs.json', dict(pairs=[{}]))
        self.state = dict(status='awaiting', pairs_run='pairs_A001', loop_pairs_sha256=sha256_file(evidence))
        write(self.directory / 'qa/loop-check' / continuity.STATE_FILE, self.state)

    def test_record_decision_binds_pairs_run_and_sha(self):
        saved = continuity.record_loop_decision(self.root, self.job, 'approved')
        on_disk = json.loads((self.directory / continuity.DECISION_FILE).read_text())
        self.assertEqual(saved, on_disk)
        self.assertEqual((on_disk['decision'], on_disk['pairs_run'], on_disk['loop_pairs_sha256']),
                         ('approved', 'pairs_A001', self.state['loop_pairs_sha256']))

    def test_second_decision_refused(self):
        first = continuity.record_loop_decision(self.root, self.job, 'rejected')
        self.assertEqual(continuity.record_loop_decision(self.root, self.job, 'rejected'), first)
        with self.assertRaisesRegex(ValueError, 'sudah tersimpan'):
            continuity.record_loop_decision(self.root, self.job, 'approved')

    def test_new_evidence_supersedes_stale_decision_and_keeps_it(self):
        stale = dict(schema_version=1, decision='approved', pairs_run='pairs_A000', loop_pairs_sha256='0' * 64)
        write(self.directory / continuity.DECISION_FILE, stale)
        saved = continuity.record_loop_decision(self.root, self.job, 'approved')
        self.assertEqual((saved['pairs_run'], saved['loop_pairs_sha256']), ('pairs_A001', self.state['loop_pairs_sha256']))
        kept = self.directory / f'loop-check-decision.superseded-{"0" * 12}.json'
        self.assertEqual(json.loads(kept.read_text()), stale)

    def test_decision_requires_awaiting_state_and_valid_value(self):
        with self.assertRaises(ValueError):
            continuity.record_loop_decision(self.root, self.job, 'maybe')
        write(self.directory / 'qa/loop-check' / continuity.STATE_FILE, dict(self.state, status='no_new_links'))
        with self.assertRaisesRegex(ValueError, 'tidak sedang menunggu'):
            continuity.record_loop_decision(self.root, self.job, 'approved')

    def test_decision_refused_when_local_evidence_differs(self):
        write(self.directory / 'qa/loop-check/loop-pairs.json', dict(pairs=[{}, {}]))
        with self.assertRaisesRegex(ValueError, 'tidak cocok'):
            continuity.record_loop_decision(self.root, self.job, 'approved')

    def test_prepare_server_syncs_decision_file(self):
        from room_reconstruction import pipeline_cli
        video = self.root / 'raw_videos/v.MOV'; video.parent.mkdir(); video.write_bytes(b'v')
        self.job['input_sha256'] = sha256_file(video)
        def lists():
            with patch.object(pipeline_cli, '_sync') as sync, \
                    patch.object(pipeline_cli, 'remote_call', return_value='{"ready": true, "exists": true}'):
                pipeline_cli.prepare_server(self.root, self.job)
            return [c.args[2] for c in sync.call_args_list if len(c.args) > 2]
        self.assertNotIn('outputs/jobs/job/' + continuity.DECISION_FILE, lists()[0])
        continuity.record_loop_decision(self.root, self.job, 'approved')
        self.assertIn('outputs/jobs/job/' + continuity.DECISION_FILE, lists()[0])

    def test_process_server_stops_on_awaiting_loop_check(self):
        from room_reconstruction import pipeline_cli
        with patch.object(pipeline_cli, 'prepare_server'), patch.object(pipeline_cli, 'start_worker') as start, \
                patch.object(pipeline_cli, 'worker_state', side_effect=[{'execution_status': 'running', 'updated_at': '1'},
                    {'execution_status': 'awaiting_loop_check', 'reason': 'pairs_A001', 'updated_at': '2'}]), \
                patch.object(pipeline_cli.time, 'sleep'), \
                patch.object(pipeline_cli, 'fetch_loop_evidence', return_value=self.state) as fetch:
            with self.assertRaises(AwaitingLoopCheck):
                pipeline_cli.process_server(self.root, self.job)
        fetch.assert_called_once(); start.assert_not_called()
        state = json.loads((self.directory / 'job-status.json').read_text())
        self.assertEqual(state['execution_status'], 'awaiting_loop_check')

    def test_resume_ignores_the_stale_awaiting_status_it_restarts_from(self):
        from room_reconstruction import pipeline_cli
        old = {'execution_status': 'awaiting_loop_check', 'reason': 'pairs_A001', 'updated_at': '1'}
        states = [old, old, old, {'execution_status': 'running', 'updated_at': '2'}, {'execution_status': 'complete', 'updated_at': '3'}]
        with patch.object(pipeline_cli, 'prepare_server'), patch.object(pipeline_cli, 'start_worker') as start, \
                patch.object(pipeline_cli, 'worker_state', side_effect=states), patch.object(pipeline_cli.time, 'sleep'), \
                patch.object(pipeline_cli, 'fetch_loop_evidence') as fetch, \
                patch.object(pipeline_cli, 'obtain_bundle', return_value={'job_id': 'job'}) as bundle:
            self.assertEqual(pipeline_cli.process_server(self.root, self.job), {'job_id': 'job'})
        start.assert_called_once(); fetch.assert_not_called(); bundle.assert_called_once()

    def test_main_keeps_awaiting_status_and_returns_76(self):
        from room_reconstruction import pipeline_cli
        write(self.directory / 'job.json', self.job)
        with patch.object(pipeline_cli, 'process_server', side_effect=AwaitingLoopCheck('pairs_A001')):
            self.assertEqual(pipeline_cli.main(self.root, ['resume', '--job-id', 'job']), 76)
        state = json.loads((self.directory / 'job-status.json').read_text())
        self.assertEqual(state['execution_status'], 'awaiting_loop_check')

    def test_cli_loop_check_records_decision(self):
        from room_reconstruction import pipeline_cli
        write(self.directory / 'job.json', self.job)
        self.assertEqual(pipeline_cli.main(self.root, ['loop-check', '--job-id', 'job', '--decision', 'rejected']), 0)
        self.assertEqual(json.loads((self.directory / continuity.DECISION_FILE).read_text())['decision'], 'rejected')


class AcceptedAreasTests(unittest.TestCase):
    def make(self, root, comps):
        camera = root / 'outputs/cam'
        rows = []
        for name, (accepted, frames) in comps.items():
            write(camera / 'components' / name / 'undistorted/cameras.json', dict(frames=[
                dict(frame_id=fid, image_name=fid + '.jpg', timestamp_seconds=float(i), c2w=[[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
                for i, (fid, x) in enumerate(frames)]))
            rows.append(dict(component_id=name, path=f'components/{name}', accepted=accepted))
        write(camera / 'report.json', dict(components=rows))
        return camera

    def test_component_with_trajectory_outlier_still_counts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            big = [(f'f{i}', float(i)) for i in range(8)] + [('far', 10000.0)]
            camera = self.make(root, dict(component_000=(True, big), component_001=(True, [('g0', 0), ('g1', 1), ('g2', 2)]),
                                          component_002=(False, [('h0', 0), ('h1', 1), ('h2', 2)]),
                                          component_003=(True, [('f1', 1), ('f2', 2), ('f3', 3)])))
            areas = continuity.accepted_areas(root, camera)
            self.assertEqual([a['id'] for a in areas], ['main', 'component_001'])
            self.assertEqual([f['frame_id'] for f in areas[0]['frames']], [f'f{i}' for i in range(8)])
            self.assertEqual(areas[0]['camera_component'], 'outputs/cam/components/component_000')
