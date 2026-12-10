import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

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


if __name__ == '__main__':
    unittest.main()
