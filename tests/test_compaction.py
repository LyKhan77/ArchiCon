import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from room_reconstruction.compaction import apply_compaction, plan_compaction
from room_reconstruction.pipeline_layout import create_job_dir, reserve_run
from room_reconstruction.pipeline_state import FileLock, StageRunner
from room_reconstruction.provenance import sha256_file


def tree(root):
    """{relative path: (size, inode)} for every file under root."""
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_ino) for p in sorted(root.rglob('*')) if p.is_file()}


class CompactionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve(); self.job = create_job_dir(self.root, 'job')
        self.stages = {}
        self.audit = self.attempt('S02_audit', 'A001', {'frames/k0.jpg': b'frame'})
        self.camera = self.attempt('S03_camera', 'A001', {'images/k0.jpg': b'frame'})
        self.depth = self.attempt('S05_depth_main', 'A001', {'source_1.npz': b'final', 'window_000/source_1.npz': b'window',
                                                             'window_000/report.json': b'{}'})
        self.failed = self.attempt('S05_depth_main', 'A002', {'window_000/source_1.npz': b'retry'}, status='failed')
        self.surface = self.attempt('S06_surface_main', 'A001', {'strict.ply': b'p' * 40, 'strict.glb': b'g' * 20,
                                                                 'audit.ply': b'a' * 10})
        self.save()

    def attempt(self, stage, suffix, files, status='passed'):
        run_id = f'job_{stage}_{suffix}'
        run = reserve_run(self.root, self.job, stage, run_id)
        for name, data in files.items():
            (run / name).parent.mkdir(parents=True, exist_ok=True); (run / name).write_bytes(data)
        self.stages.setdefault(stage, []).append(dict(run_id=run_id, status=status,
                                                      artifacts={n: sha256_file(run / n) for n in files}))
        return run

    def save(self):
        (self.job / 'stages.json').write_text(json.dumps(self.stages))

    def rel(self, path):
        return str(path.relative_to(self.root))

    def test_plan_lists_windows_ply_twins_and_identical_copies(self):
        plan = plan_compaction(self.root, 'job')
        self.assertEqual({row['kind'] for row in plan['removed']}, {'depth_windows', 'ply_twin'})
        self.assertEqual(sorted(row['path'] for row in plan['removed']),
                         sorted([self.rel(self.depth / 'window_000/source_1.npz'), self.rel(self.depth / 'window_000/report.json'),
                                 self.rel(self.surface / 'strict.ply')]))
        self.assertEqual(len(plan['linked']), 1)
        self.assertEqual(sorted(plan['linked'][0]['paths']),
                         sorted([self.rel(self.audit / 'frames/k0.jpg'), self.rel(self.camera / 'images/k0.jpg')]))
        sizes = plan['bytes']
        self.assertEqual((sizes['depth_windows'], sizes['ply_twin'], sizes['linked']), (8, 40, 5))
        self.assertEqual(sizes['total'], 53)

    def test_only_latest_passed_attempt_is_touched(self):
        plan = plan_compaction(self.root, 'job')
        self.assertFalse(any(self.failed.name in row['path'] for row in plan['removed']))

    def test_ply_without_glb_twin_is_kept(self):
        plan = plan_compaction(self.root, 'job')
        self.assertNotIn(self.rel(self.surface / 'audit.ply'), [row['path'] for row in plan['removed']])

    def test_dry_plan_changes_nothing(self):
        before = tree(self.root); plan_compaction(self.root, 'job')
        self.assertEqual(before, tree(self.root))

    def test_apply_removes_links_and_records(self):
        plan = plan_compaction(self.root, 'job')
        result = apply_compaction(self.root, 'job')
        self.assertFalse((self.depth / 'window_000').exists())
        self.assertFalse((self.surface / 'strict.ply').exists())
        self.assertTrue((self.depth / 'source_1.npz').is_file() and (self.surface / 'strict.glb').is_file())
        self.assertTrue((self.surface / 'audit.ply').is_file() and (self.failed / 'window_000/source_1.npz').is_file())
        self.assertEqual((self.audit / 'frames/k0.jpg').stat().st_ino, (self.camera / 'images/k0.jpg').stat().st_ino)
        record_path = self.job / 'compaction/compaction-001.json'
        self.assertEqual(result['record_path'], self.rel(record_path))
        record = json.loads(record_path.read_text())
        self.assertEqual((record['removed'], record['linked'], record['bytes']), (plan['removed'], plan['linked'], plan['bytes']))
        self.assertIn('created_at', record)

    def test_link_skips_files_whose_hash_changed(self):
        (self.camera / 'images/k0.jpg').write_bytes(b'other')
        self.assertEqual(plan_compaction(self.root, 'job')['linked'], [])
        apply_compaction(self.root, 'job')
        self.assertNotEqual((self.audit / 'frames/k0.jpg').stat().st_ino, (self.camera / 'images/k0.jpg').stat().st_ino)

    def test_second_compaction_is_noop(self):
        apply_compaction(self.root, 'job')
        again = apply_compaction(self.root, 'job')
        self.assertIsNone(again['record']); self.assertEqual(again['bytes']['total'], 0)
        self.assertFalse((self.job / 'compaction/compaction-002.json').exists())

    def test_refuses_while_worker_lock_held(self):
        before = tree(self.root)
        with FileLock(self.job / 'worker.lock'):
            with self.assertRaises(RuntimeError):
                apply_compaction(self.root, 'job')
        after = {k: v for k, v in tree(self.root).items() if not k.endswith('worker.lock')}
        self.assertEqual({k: v for k, v in before.items() if not k.endswith('worker.lock')}, after)


CHILD = '''import pathlib,shutil,sys
sys.path.insert(0,sys.argv[3])
from room_reconstruction.provenance import create_run_dir
run=create_run_dir(sys.argv[1],sys.argv[2])
if sys.argv[5]=='depth':
    (run/'window_000').mkdir();(run/'window_000/a.npz').write_text('w');(run/'a.npz').write_text('final')
else:
    (run/'frame.jpg').write_bytes(pathlib.Path(sys.argv[4]).read_bytes())
(run/'status.json').write_text('{"status":"complete"}')
'''


class StageReuseAfterCompactionTests(unittest.TestCase):
    def test_runner_recomputes_compacted_stage_and_reuses_linked_stage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp); job = create_job_dir(root, 'job')
            frame = root / 'frame.jpg'; frame.write_bytes(b'frame')
            runner = StageRunner(root, job, {'compute': {'min_host_available_gib': .001, 'min_disk_free_gib': .001}})
            source = str(Path(__file__).resolve().parents[1] / 'src')
            command = lambda kind: [sys.executable, '-c', CHILD, str(root), '@RUN_ID@', source, str(frame), kind]
            first_a = runner.run('S02_audit', [frame], {}, command('copy'))
            first_b = runner.run('S03_camera', [frame], {}, command('copy'))
            depth = runner.run('S05_depth_main', [frame], {}, command('depth'))
            apply_compaction(root, 'job')
            self.assertEqual((first_a / 'frame.jpg').stat().st_ino, (first_b / 'frame.jpg').stat().st_ino)
            self.assertNotEqual(depth, runner.run('S05_depth_main', [frame], {}, command('depth')))
            self.assertEqual(first_a, runner.run('S02_audit', [frame], {}, command('copy')))
            self.assertEqual(first_b, runner.run('S03_camera', [frame], {}, command('copy')))


if __name__ == '__main__':
    unittest.main()
