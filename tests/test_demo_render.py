import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from room_reconstruction import demo_render

PANE = dict(x=96, y=60, w=540, h=960)
SCENES = dict(total=1500, scenes=[dict(id='intro', job=None, start=0, end=600),
                                  dict(id='split', job=0, start=600, end=1350),
                                  dict(id='outro', job=None, start=1350, end=1500)])
JOBS = [dict(video='raw_videos/a.MOV', split=dict(start=20.0, end=45.0, speed=1.0))]


class OverlayFilterTests(unittest.TestCase):
    def test_overlay_filter_times_and_speed(self):
        graph = demo_render.overlay_filter(JOBS, SCENES, PANE, 30)
        self.assertIn("between(t,20.000,45.000)", graph)
        self.assertIn('trim=start=20.000:end=45.000', graph)
        self.assertIn('setpts=(PTS-STARTPTS)/1.0+20.000/TB', graph)
        self.assertTrue(graph.endswith('[out]'))

    def test_overlay_filter_speed_changes_pts_only(self):
        jobs = [dict(JOBS[0], split=dict(start=10.0, end=60.0, speed=2.0))]
        graph = demo_render.overlay_filter(jobs, SCENES, PANE, 30)
        self.assertIn('trim=start=10.000:end=60.000', graph)
        self.assertIn('setpts=(PTS-STARTPTS)/2.0+20.000/TB', graph)

    def test_overlay_filter_portrait_pane(self):
        graph = demo_render.overlay_filter(JOBS, SCENES, PANE, 30)
        self.assertIn('scale=540:960:force_original_aspect_ratio=decrease', graph)
        self.assertIn('pad=540:960:(ow-iw)/2:(oh-ih)/2:color=0x262626', graph)
        self.assertIn('overlay=96:60', graph)

    def test_each_job_uses_its_own_input(self):
        scenes = dict(total=10, scenes=[dict(id='split', job=0, start=0, end=3), dict(id='split', job=1, start=3, end=6)])
        jobs = [JOBS[0], dict(JOBS[0], video='raw_videos/b.MOV')]
        graph = demo_render.overlay_filter(jobs, scenes, PANE, 30)
        self.assertIn('[1:v]trim', graph); self.assertIn('[2:v]trim', graph)


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'outputs/demo').mkdir(parents=True)

    def test_existing_output_refused(self):
        out = self.root / 'outputs/demo/demo.mp4'; out.write_bytes(b'first')
        with patch.object(demo_render, 'capture_frames') as capture, patch.object(demo_render, 'load_config') as config:
            with self.assertRaises(FileExistsError):
                demo_render.render(self.root, self.root / 'c.yaml', out, fetch_logs=False, max_seconds=None)
            capture.assert_not_called(); config.assert_not_called()
        self.assertEqual(out.read_bytes(), b'first')

    def test_output_outside_demo_folder_refused(self):
        with self.assertRaises(ValueError):
            demo_render.render(self.root, self.root / 'c.yaml', self.root / 'outputs/jobs/x.mp4',
                               fetch_logs=False, max_seconds=None)

    def test_fetch_logs_copies_only_progress_logs(self):
        transport = dict(ssh_target='server', project_root='/srv/archicon')
        with patch.object(demo_render.subprocess, 'run') as run:
            demo_render.fetch_progress_logs(self.root, ['job_S05_depth_A001', 'old_E3_camera_A001'], self.root / 'logs', transport)
        remotes = [call.args[0][-2] for call in run.call_args_list]
        self.assertEqual(len(remotes), 2)
        for remote in remotes:
            self.assertTrue(remote.startswith('server:/srv/archicon/'))
            self.assertTrue(remote.endswith('/progress.log'))
        self.assertTrue(run.call_args_list[0].args[0][-1].endswith('logs/job_S05_depth_A001/progress.log'))


if __name__ == '__main__':
    unittest.main()
