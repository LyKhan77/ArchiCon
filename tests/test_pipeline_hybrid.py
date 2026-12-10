import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from room_reconstruction import pipeline_hybrid
from room_reconstruction import pipeline_steps as steps
from room_reconstruction.pipeline_state import StageExecutionError


def load_helpers():
    spec = importlib.util.spec_from_file_location('pipeline_steps_helpers', Path(__file__).with_name('test_pipeline_steps.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


helpers = load_helpers()


class HybridStageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.root = Path(self.tmp.name).resolve()
        self.job, _ = helpers.PipelineStepsTests().fixture(self.root)
        self.job_dir = self.root / 'outputs/test_job'; self.job_dir.mkdir()
        self.audit, self.run_dir = self.root / 'outputs/audit', self.root / 'outputs/failed'
        self.trajectory = self.root / 'outputs/trajectory'
        row = self.job['reuse']['components'][0]
        self.components = [steps._validate_render(self.root, {k: row[k] for k in
                           ('id', 'name', 'camera_component', 'depth_run', 'surface_run', 'render_run')})]
        self.fuse = self.root / 'outputs/fuse'

    def tearDown(self):
        self.tmp.cleanup()

    def world(self, runner):
        return pipeline_hybrid.hybrid_world(self.root, self.job_dir, self.job, self.audit, self.trajectory, self.components,
                                            runner, {}, reuse={})

    def test_trajectory_oom_stops_the_job_with_capture_guidance(self):
        error = StageExecutionError('Stage exited 2', self.run_dir, dict(status='failed', stop='trajectory_too_long',
                                                                         reason='ValueError: OOM at 16'))
        runner = Mock(); runner.run.side_effect = error
        with self.assertRaises(pipeline_hybrid.HybridStop) as caught:
            pipeline_hybrid.trajectory_stage(self.root, self.job_dir, self.audit, 'cfg.yaml', runner, {})
        self.assertIn('terlalu panjang', str(caught.exception))
        self.assertIn('Kualitas Rekaman', str(caught.exception))

    def test_root_fit_failure_stops_the_job(self):
        error = StageExecutionError('Stage exited 2', self.run_dir, dict(status='failed', stop='root_fit_failed',
                                                                         reason='ValueError: Root component could not be fitted'))
        runner = Mock(); runner.run.side_effect = error
        with self.assertRaises(pipeline_hybrid.HybridStop) as caught:
            self.world(runner)
        self.assertIn('tidak bisa ditempatkan', str(caught.exception))
        self.assertIn('Kualitas Rekaman', str(caught.exception))

    def test_other_stage_failures_are_not_turned_into_stops(self):
        error = StageExecutionError('Stage exited 2', self.run_dir, dict(status='failed', reason='RuntimeError: driver'))
        runner = Mock(); runner.run.side_effect = error
        with self.assertRaises(StageExecutionError):
            self.world(runner)

    def test_world_stages_run_in_order_on_the_gpu(self):
        runner = Mock()
        runner.run.side_effect = lambda stage, *args, **kwargs: self.root / 'outputs' / stage[len('S06H_'):]
        info = self.world(runner)
        self.assertEqual([c.args[0] for c in runner.run.call_args_list], ['S06H_place', 'S06H_bridges', 'S06H_fuse'])
        self.assertTrue(all(c.kwargs['gpu'] for c in runner.run.call_args_list))
        self.assertEqual(info['component']['id'], 'world')
        self.assertEqual(info['qa']['path_breaks'], 0)
        self.assertEqual(info['coverage']['gaps'], ['f3', 'f4'])

    def test_tampered_world_mesh_is_refused(self):
        info = pipeline_hybrid.hybrid_world(self.root, self.job_dir, self.job, self.audit, self.trajectory, self.components,
                                            Mock(), {}, reuse=self.job['reuse']['hybrid'])
        (self.fuse / 'world.glb').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA'):
            pipeline_hybrid.world_artifacts(self.root, info)

    def test_reused_placement_of_other_components_is_rebuilt(self):
        reuse = dict(self.job['reuse']['hybrid'])
        helpers.write(self.root / 'outputs/place/report.json', dict(depth_runs=dict(main='depth', gone='depth_gone'),
                      placement=dict(root='main', accepted=['main'], rejected={})))
        runner = Mock()
        def run(stage, *args, **kwargs):
            helpers.fake_world(self.root, self.job['reuse']['components'])
            return self.root / 'outputs' / stage[len('S06H_'):]
        runner.run.side_effect = run
        pipeline_hybrid.hybrid_world(self.root, self.job_dir, self.job, self.audit, self.trajectory, self.components,
                                     runner, {}, reuse=reuse)
        self.assertEqual([c.args[0] for c in runner.run.call_args_list], ['S06H_place', 'S06H_bridges', 'S06H_fuse'])

    def test_coverage_counts_placed_and_fused_bridges_and_names_the_rest(self):
        coverage = pipeline_hybrid.world_coverage(['a', 'b', 'c', 'd'], {'a'}, [dict(frame_id='b', verdict='accepted'),
                                                  dict(frame_id='c', verdict='low_detail')])
        self.assertEqual((coverage['processed'], coverage['gaps']), (2, ['c', 'd']))



def load_script(name):
    spec = importlib.util.spec_from_file_location('stop_' + name, Path(__file__).resolve().parents[1] / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class StopContractTests(unittest.TestCase):
    """The stage scripts write the stop the orchestrator maps to a readable reason."""

    def test_every_script_stop_has_a_reason(self):
        from room_reconstruction import hybrid_trajectory
        for stop in (hybrid_trajectory.STOP_TOO_LONG, 'root_fit_failed', 'placement_inconsistent'):
            self.assertIn(stop, pipeline_hybrid.STOPS)

    def test_trajectory_starts_no_torch_compile_workers(self):
        # PyTorch warms a pool of compile processes the stage never uses; the runner counts their RSS (11 GiB) as ours.
        with patch.dict(os.environ):
            os.environ.pop('TORCHINDUCTOR_COMPILE_THREADS', None)
            load_script('run_hybrid_trajectory')
            self.assertEqual(os.environ.get('TORCHINDUCTOR_COMPILE_THREADS'), '1')

    def test_trajectory_oom_writes_the_stop_and_keeps_the_report(self):
        script = load_script('run_hybrid_trajectory')
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            stop = script.TrajectoryStop('LingBot ran out of memory at keyframe interval 16 (654 frames)',
                                         dict(stage='hybrid_trajectory', oom_attempts=[dict(keyframe_interval=16)]))
            with patch.object(sys, 'argv', ['s', '--audit-run', 'A', '--config', 'c.yaml', '--run-id', 'r']), \
                    patch.object(sys, 'stderr', io.StringIO()), \
                    patch.object(script, 'create_run_dir', return_value=run), patch.object(script, 'execute', side_effect=stop):
                self.assertEqual(script.main(), 2)
            status = json.loads((run / 'status.json').read_text())
            self.assertEqual((status['status'], status['stop'], status['error_type']), ('failed', 'trajectory_too_long', 'ValueError'))
            self.assertEqual(json.loads((run / 'report.json').read_text())['oom_attempts'], [dict(keyframe_interval=16)])
            self.assertFalse(StageExecutionError('Stage exited 2', run, status).resource_wait)

    def test_placement_stop_writes_the_stop_and_keeps_the_report(self):
        from room_reconstruction.hybrid_place import PlacementStop
        script = load_script('run_hybrid_place')
        for stop in ('root_fit_failed', 'placement_inconsistent'):
            with self.subTest(stop=stop), TemporaryDirectory() as tmp:
                run = Path(tmp)
                with patch.object(sys, 'stderr', io.StringIO()), patch.object(script, 'create_run_dir', return_value=run), \
                        patch.object(script, 'check_runtime'), patch.object(script, 'load_config', return_value={}), \
                        patch.object(script, 'execute', side_effect=PlacementStop(stop, dict(stop=stop, reason='Root component could not be fitted'))):
                    self.assertEqual(script.main(['--config', 'c.json', '--run-id', 'r']), 2)
                status = json.loads((run / 'status.json').read_text())
                self.assertEqual((status['status'], status['stop'], status['error_type']), ('failed', stop, 'ValueError'))
                self.assertEqual(json.loads((run / 'report.json').read_text())['stop'], stop)

if __name__ == '__main__':
    unittest.main()
