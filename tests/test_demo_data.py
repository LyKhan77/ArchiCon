import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from room_reconstruction import demo_data
from room_reconstruction.provenance import sha256_file

YAW90 = [[0, 0, 1, 0.5], [0, 1, 0, 0], [-1, 0, 0, 0]]
IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data)
    return path


class DemoDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = root = Path(self.tmp.name)
        video = root / 'raw_videos/room.MOV'; video.parent.mkdir(parents=True); video.write_bytes(b'video')
        out = root / 'outputs'
        write(out / 'jobs/demo/job.json', dict(job_id='demo', input_video='raw_videos/elsewhere.mov',
                                                input_sha256=sha256_file(video)))
        self.runs = dict(audit_run='old_S02_audit_A001', camera_run='old_E3_camera_A001',
                         depth_run='demo_S05_depth_A001', surface_run='demo_S06_surface_A001',
                         render_run='demo_S06R_render_A001', tour_run='demo_S07_tour_A001')
        write(out / 'jobs/demo/bundle.json', dict(
            job_id='demo', audit_run=self.runs['audit_run'], camera_run=self.runs['camera_run'],
            tour_run=self.runs['tour_run'], coverage=dict(attempted=4, processed=3, gaps=['source_000090']),
            components=[dict(id='main', depth_run=self.runs['depth_run'], surface_run=self.runs['surface_run'],
                             render_run=self.runs['render_run'])]))
        frames = [dict(frame_id=f'source_{i:06d}', timestamp_seconds=round(i / 59.94, 3)) for i in (0, 30, 60, 90)]
        write(out / self.runs['audit_run'] / 'frame_manifest.json', dict(frames=frames))
        write(out / self.runs['render_run'] / 'report.json', dict(elapsed_seconds=42.5))
        write(out / self.runs['camera_run'] / 'report.json', dict(elapsed_seconds=12.0))
        cams = [dict(frame_id=f, time=0, matrix=m, vertical_fov_degrees=60.0, position=[m[0][3], m[1][3], m[2][3]])
                for f, m in (('source_000000', IDENTITY), ('source_000030', YAW90), ('source_000060', IDENTITY))]
        write(out / self.runs['tour_run'] / 'tour-data.json',
              dict(components=[dict(id='main', mesh_file='main-viewer.glb', cameras=cams)]))
        (out / self.runs['tour_run'] / 'main-viewer.glb').write_bytes(b'glTF')
        tour = out / self.runs['tour_run']
        write(tour / 'manifest.json', dict(artifacts=[dict(file=n, sha256=sha256_file(tour / n)) for n in ('tour-data.json', 'main-viewer.glb')]))
        write(root / 'end_product/demo/v001/manifest.json',
              dict(artifacts=[dict(file='mesh/main.glb'), dict(file='denah/main.svg'), dict(file='room_tour/index.html')]))
        self.job = dict(job_id='demo', video='raw_videos/room.MOV', split=dict(start=0.2, end=1.0, speed=1.0))
        probe = patch.object(demo_data, 'video_duration', return_value=2.0); probe.start(); self.addCleanup(probe.stop)

    def facts(self, logs=None, **job):
        return demo_data.job_facts(self.root, dict(self.job, **job), logs)

    def test_camera_times_come_from_audit_manifest(self):
        cams = self.facts()['cameras']
        self.assertEqual([c['t'] for c in cams], [0.0, 0.501, 1.001])

    def test_quaternion_from_matrix(self):
        cams = self.facts()['cameras']
        self.assertEqual(cams[0]['quaternion'], [0.0, 0.0, 0.0, 1.0])
        for got, want in zip(cams[1]['quaternion'], [0, 0.7071, 0, 0.7071]):
            self.assertAlmostEqual(got, want, places=4)
        self.assertEqual(cams[1]['position'], [0.5, 0, 0]); self.assertEqual(cams[1]['fov'], 60.0)

    def test_stage_rows_mark_reused_runs(self):
        rows = {r['name']: r for r in self.facts()['stages']}
        self.assertEqual(list(rows), ['audit', 'kamera', 'sambung area', 'depth', 'TSDF', 'mesh', 'tour'])
        self.assertEqual((rows['audit']['reused'], rows['audit']['note']), (True, 'dari run sebelumnya'))
        self.assertEqual((rows['kamera']['reused'], rows['kamera']['note']), (True, 'run E3 · dari run sebelumnya'))
        self.assertEqual(rows['sambung area']['run_id'], self.runs['camera_run'])
        self.assertEqual(rows['sambung area']['note'], 'run E3 · dari run sebelumnya')
        self.assertIsNone(rows['sambung area']['seconds'])  # part of the camera run, timed there once
        for name in ('depth', 'TSDF', 'mesh', 'tour'):
            self.assertFalse(rows[name]['reused']); self.assertIsNone(rows[name]['note'])
        self.assertEqual(rows['mesh']['seconds'], 42.5)

    def test_missing_progress_log_gives_no_duration(self):
        rows = {r['name']: r for r in self.facts()['stages']}
        self.assertIsNone(rows['depth']['seconds'])

    def test_progress_log_duration(self):
        logs = self.root / 'demo-logs'
        write(logs / self.runs['depth_run'] / 'progress.log',
              '2026-11-27T03:08:19.500000+00:00 start\n2026-11-27T03:09:49.500000+00:00 done\n')
        rows = {r['name']: r for r in self.facts(logs)['stages']}
        self.assertEqual(rows['depth']['seconds'], 90.0)

    def test_facts_summary(self):
        facts = self.facts()
        self.assertEqual((facts['frames'], facts['coverage'], facts['areas']), (4, dict(attempted=4, processed=3), 1))
        self.assertEqual(facts['outputs'], ['mesh/main.glb', 'denah/main.svg', 'room_tour/index.html'])
        self.assertTrue(facts['mesh'].endswith('main-viewer.glb')); self.assertEqual(facts['video_duration'], 2.0)

    def test_video_hash_mismatch_rejected(self):
        (self.root / 'raw_videos/other.MOV').write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'SHA'):
            self.facts(video='raw_videos/other.MOV')

    def test_tour_files_checked_against_tour_manifest(self):
        for name, data in (('tour-data.json', '{"components": []}'), ('main-viewer.glb', 'glTF changed')):
            with self.subTest(name=name):
                path = self.root / 'outputs' / self.runs['tour_run'] / name; original = path.read_bytes()
                path.write_text(data)
                with self.assertRaisesRegex(ValueError, 'SHA'):
                    self.facts()
                path.write_bytes(original)

    def test_invalid_span_rejected(self):
        for split in (dict(start=1.0, end=1.0, speed=1), dict(start=0, end=2.5, speed=1), dict(start=0, end=1, speed=0)):
            with self.subTest(split=split), self.assertRaises(ValueError):
                self.facts(split=split)

    def test_paths_escaping_workspace_rejected(self):
        with self.assertRaises(ValueError):
            self.facts(video='../x.MOV')

    def test_build_demo_data_shape(self):
        data = demo_data.build_demo_data(self.root, dict(schema_version=1, jobs=[self.job]), None)
        self.assertEqual((data['schema_version'], data['fps'], data['size']), (1, 30, [1920, 1080]))
        self.assertEqual(data['pane'], dict(x=96, y=60, w=540, h=960))
        self.assertEqual(data['intro'], 'ArchiCon mengubah video ruangan biasa menjadi model 3D, denah draft dan tour HTML offline.')
        self.assertEqual(data['jobs'][0]['job_id'], 'demo')

    def test_load_config_rejects_bad_schema(self):
        bad = write(self.root / 'c.yaml', 'schema_version: 2\njobs: []\n')
        with self.assertRaises(ValueError):
            demo_data.load_config(bad)
        good = write(self.root / 'g.yaml', 'schema_version: 1\njobs:\n  - job_id: demo\n    video: raw_videos/room.MOV\n'
                                           '    split: {start: 0.2, end: 1.0, speed: 1.0}\n')
        self.assertEqual(demo_data.load_config(good)['jobs'][0]['job_id'], 'demo')


if __name__ == '__main__':
    unittest.main()
