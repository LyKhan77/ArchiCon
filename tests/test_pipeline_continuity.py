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
        self.areas = patch('room_reconstruction.pipeline_steps.select_components', return_value=([{}, {}], []))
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
        with patch('room_reconstruction.pipeline_steps.select_components', return_value=([{}], [])):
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

    def test_stale_decision_rejected(self):
        with self.assertRaises(AwaitingLoopCheck):
            self.choose()
        self.decide('approved', loop_pairs_sha256='0' * 64)
        with self.assertRaisesRegex(ValueError, 'another pairs run'):
            self.choose()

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
