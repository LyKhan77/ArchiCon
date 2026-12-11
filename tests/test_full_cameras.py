import importlib.util
import builtins
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from room_reconstruction import full_cameras
from room_reconstruction.provenance import sha256_file


def frames(count=302):
    return [dict(frame_id=f'f{i:03}', timestamp_seconds=i / 2 + .0167,
                 source_index=i, split='validation' if i % 5 == 4 else 'train',
                 image_path=f'frames/f{i:03}.jpg', image_sha256=str(i), display_size=[1080, 1920])
            for i in range(count)]


class FullCameraTests(unittest.TestCase):
    def test_full_selection_keeps_all_302_and_original_audit_splits(self):
        original = frames()
        selected = full_cameras.select_full_frames(list(reversed(original)))
        self.assertEqual(len(selected), 302)
        self.assertEqual(sum(row['audit_split'] == 'validation' for row in selected), 60)
        self.assertEqual(selected[0]['timestamp_seconds'], .0167)
        self.assertEqual(selected[-1]['timestamp_seconds'], 150.5167)
        self.assertTrue(all(row['reconstruction_role'] == 'production' for row in selected))
        self.assertEqual(selected[4]['split'], 'validation')
        self.assertNotIn('audit_split', original[4])

    def test_full_selection_rejects_ambiguous_ids_names_and_invalid_time(self):
        for key, value in [('frame_id', 'f000'), ('image_path', 'other/f000.jpg'),
                           ('timestamp_seconds', float('nan')), ('split', 'test')]:
            with self.subTest(key=key):
                rows = frames(3)
                rows[1][key] = value
                with self.assertRaises(ValueError):
                    full_cameras.select_full_frames(rows)

    def test_small_component_passes_without_global_coverage_gate(self):
        cameras = {'frames': [dict(K=[[800, 0, 540], [0, 900, 960], [0, 0, 1]],
                                  camera_params=[800, 900, 540, 960, 0, 0, 0, 0],
                                  image_size=[1080, 1920], c2w=np.eye(4).tolist()) for _ in range(3)]}
        quality = full_cameras.component_quality([.1, .5, 1], cameras)
        self.assertTrue(quality['passed'])
        self.assertNotIn('registration_rate_min', quality['thresholds'])
        cameras['frames'][0]['K'][0][0] = -1
        self.assertFalse(full_cameras.component_quality([.1], cameras)['passed'])
        cameras['frames'][0]['K'][0][0] = 800
        cameras['frames'][0]['c2w'][0][0] = -1
        self.assertFalse(full_cameras.component_quality([.1], cameras)['passed'])
        self.assertFalse(full_cameras.component_quality([], cameras)['passed'])

    def test_coverage_accounts_for_overlap_rejected_models_and_gaps(self):
        rows = frames(7)
        components = [dict(component_id='component_000', accepted=True, frame_ids=['f000', 'f001', 'f002']),
                      dict(component_id='component_001', accepted=True, frame_ids=['f002', 'f003', 'f004']),
                      dict(component_id='component_002', accepted=False, frame_ids=['f005'])]
        result = full_cameras.coverage_summary(rows, components)
        self.assertEqual(result['registered_union_count'], 6)
        self.assertEqual(result['accepted_union_count'], 5)
        self.assertEqual(result['missing_frame_ids'], ['f005', 'f006'])
        self.assertEqual(result['unregistered_frame_ids'], ['f006'])
        self.assertFalse(result['coverage_complete'])
        self.assertTrue(result['partial_coverage'])
        self.assertEqual(len(result['frame_assignments']), 7)
        duplicate = result['frame_assignments'][2]
        self.assertEqual(duplicate['primary_component_id'], 'component_000')
        self.assertEqual(duplicate['component_ids'], ['component_000', 'component_001'])
        self.assertEqual(result['missing_frames'][0]['timestamp_seconds'], rows[5]['timestamp_seconds'])
        components.append(dict(component_id='component_003', accepted=True, frame_ids=['f005', 'f006']))
        self.assertTrue(full_cameras.coverage_summary(rows, components)['coverage_complete'])

    def test_empty_models_account_for_every_frame_as_unregistered(self):
        result = full_cameras.coverage_summary(frames(3), [])
        self.assertEqual(result['registered_union_count'], 0)
        self.assertEqual(result['accepted_union_count'], 0)
        self.assertEqual(result['missing_frame_ids'], ['f000', 'f001', 'f002'])
        self.assertTrue(result['all_selected_frames_accounted'])
        self.assertTrue(all(row['primary_component_id'] is None for row in result['frame_assignments']))
        with self.assertRaisesRegex(ValueError, 'outside selected audit'):
            full_cameras.coverage_summary(frames(3), [dict(component_id='c', accepted=True, frame_ids=['unknown'])])

    def test_real_audit_selection_has_entire_observed_span(self):
        root = Path(__file__).resolve().parents[1]
        path = root / 'outputs/l2bp3_audit_local_002/frame_manifest.json'
        if not path.exists():
            path = root / 'outputs/archive/experiments_2026-10-16/flat/l2bp3_audit_local_002/frame_manifest.json'
        if not path.exists():
            self.skipTest('Local audit unavailable')
        selected = full_cameras.select_full_frames(json.loads(path.read_text())['frames'])
        self.assertEqual(len(selected), 302)
        self.assertEqual(sum(row['audit_split'] == 'validation' for row in selected), 60)
        self.assertAlmostEqual(selected[-1]['timestamp_seconds'], 150.823333, places=4)

    def test_production_camera_export_preserves_audit_split_and_scope(self):
        rows = frames(5)
        camera = SimpleNamespace(width=1080, height=1920, model_name='OPENCV',
            params=np.array([800, 900, 540, 960, 0, 0, 0, 0]),
            calibration_matrix=lambda: np.array([[800, 0, 540], [0, 900, 960], [0, 0, 1]]))
        image = SimpleNamespace(name='f004.jpg', camera_id=1,
            cam_from_world=lambda: SimpleNamespace(matrix=lambda: np.column_stack([np.eye(3), [1, 2, 3]])))
        model = SimpleNamespace(reg_image_ids=lambda: [1], images={1: image}, cameras={1: camera})
        result = full_cameras.production_cameras(model, rows, 'component_002')
        self.assertEqual(result['coordinate_frame_id'], 'component_002')
        self.assertIn('component-local', result['world'])
        row = result['frames'][0]
        self.assertEqual(row['split'], 'train')
        self.assertEqual(row['audit_split'], 'validation')
        self.assertEqual(row['reconstruction_role'], 'production')


class FullCameraCliTests(unittest.TestCase):
    def cli(self):
        path = Path(__file__).resolve().parents[1] / 'scripts/reconstruct_full_cameras.py'
        spec = importlib.util.spec_from_file_location('full_camera_cli', path)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        return cli

    def setup_run(self, root):
        audit, run = root / 'outputs/audit', root / 'outputs/full'
        audit.mkdir(parents=True)
        run.mkdir()
        (audit / 'frames').mkdir()
        rows = frames(7)
        for row in rows:
            path = audit / row['image_path']
            path.write_bytes(row['frame_id'].encode())
            row['image_sha256'] = sha256_file(path)
        (audit / 'status.json').write_text('{"stage":"video_audit","status":"complete"}')
        (audit / 'frame_manifest.json').write_text(json.dumps({'source_sha256': 'video-hash', 'frames': rows}))
        (root / 'config.yaml').write_text(f'profile: server\npaths:\n  project_root: {root}\n')
        args = SimpleNamespace(config='config.yaml', threads=4, audit_run='audit', run_id='full',
                               max_image_size=960, max_features=4096, camera_model='OPENCV',
                               matching='exhaustive', overlap=16, loop_detection=False,
                               seed_database_run=None, fixed_intrinsics_from=None, min_model_size=3,
                               seed_features_only=False, quadratic_overlap=False,
                               peak_threshold=None, match_ratio=None, helper_fps=None, calibrate=False,
                               merge_shared_models=False)
        return audit, run, args

    def setup_seed(self, root, manifest_sha=None, status='camera_passed'):
        seed = root / 'outputs/seed'
        (seed / 'components/component_000/primary').mkdir(parents=True)
        (seed / 'database.db').write_bytes(b'seed-database')
        (seed / 'status.json').write_text(json.dumps({'stage': 'camera_full', 'status': status}))
        audit_sha = manifest_sha or sha256_file(root / 'outputs/audit/frame_manifest.json')
        (seed / 'manifest.json').write_text(json.dumps({'audit_run': 'audit', 'audit_manifest_sha256': audit_sha,
                                                        'matching_policy': {'mode': 'sequential', 'overlap': 32}}))
        return seed

    def fake_seed_colmap(self, names=None, db_cameras=None, component_camera=None):
        calls, updated = [], []
        camera = lambda **k: SimpleNamespace(**dict(dict(camera_id=1, model_name='OPENCV', width=1080, height=1920,
                                                       params=[800., 800., 540., 960., 0., 0., 0., 0.],
                                                       has_prior_focal_length=False), **k))
        names = names if names is not None else [f'f{i:03}.jpg' for i in range(7)]
        db_cameras = db_cameras if db_cameras is not None else {1: camera(params=[1., 1., 1., 1., 0., 0., 0., 0.])}
        component_camera = component_camera or camera(camera_id=7)
        class Database:
            def __init__(self, *args):
                raise TypeError('pycolmap._core.Database: No constructor defined!')
            @classmethod
            def open(cls, path):
                db = object.__new__(cls); db.path = Path(path); calls.append(('open', db.path.name))
                return db
            def read_all_images(self):
                return [SimpleNamespace(name=name) for name in names]
            def read_all_cameras(self):
                return list(db_cameras.values())
            def update_camera(self, value):
                calls.append('update'); updated.append(dict(vars(value)))
            def clear_two_view_geometries(self):
                calls.append('clear')
            def clear_matches(self):
                calls.append('clear_matches')
            def num_verified_image_pairs(self):
                return 42
            def close(self):
                calls.append('close')
        fake = SimpleNamespace(Database=Database,
            Reconstruction=lambda path: SimpleNamespace(cameras={7: component_camera}),
            GeometricVerifierOptions=lambda: SimpleNamespace(),
            geometric_verification=lambda database_path, **k: calls.append(('verify', k['verifier_options'].num_threads)))
        return fake, calls, updated

    def seed_call(self, cli, root, run, args, fake):
        audit_sha = sha256_file(root / 'outputs/audit/frame_manifest.json')
        return cli.prepare_seed_database(fake, root, run, args, frames(7), audit_sha)

    def test_fixed_intrinsics_requires_seed_run(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(cli, 'ROOT', root), patch.object(cli, 'run_full') as run:
                result = cli.main(['--audit-run', 'audit', '--run-id', 'new_full',
                                   '--fixed-intrinsics-from', 'component_000'])
            self.assertEqual(result, 2)
            run.assert_not_called()
            status = json.loads((root / 'outputs/new_full/status.json').read_text())
            self.assertEqual(status['status'], 'failed')
            self.assertIn('seed', status['reason'])

    def test_seed_rejects_different_audit_manifest(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, run, args = self.setup_run(root)
            self.setup_seed(root, manifest_sha='other')
            args.seed_database_run = 'seed'
            fake, _, _ = self.fake_seed_colmap()
            with self.assertRaisesRegex(ValueError, 'audit'):
                self.seed_call(cli, root, run, args, fake)
            self.assertFalse((run / 'database.db').exists())

    def test_seed_rejects_incomplete_seed_run(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, run, args = self.setup_run(root)
            self.setup_seed(root, status='failed')
            args.seed_database_run = 'seed'
            fake, _, _ = self.fake_seed_colmap()
            with self.assertRaisesRegex(ValueError, 'finished full camera'):
                self.seed_call(cli, root, run, args, fake)
            self.assertFalse((run / 'database.db').exists())

    def test_seed_rejects_image_name_mismatch(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, run, args = self.setup_run(root)
            self.setup_seed(root)
            args.seed_database_run = 'seed'
            fake, _, _ = self.fake_seed_colmap(names=['f000.jpg', 'other.jpg'])
            with self.assertRaisesRegex(ValueError, 'image names'):
                self.seed_call(cli, root, run, args, fake)

    def test_seed_rejects_multi_camera_or_model_mismatch(self):
        cli = self.cli()
        cam = lambda **k: SimpleNamespace(**dict(dict(camera_id=1, model_name='OPENCV', width=1080, height=1920,
                                                    params=[1.], has_prior_focal_length=False), **k))
        cases = [dict(db_cameras={1: cam(), 2: cam(camera_id=2)}),
                 dict(component_camera=cam(model_name='SIMPLE_RADIAL')),
                 dict(component_camera=cam(width=960))]
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                _, run, args = self.setup_run(root)
                self.setup_seed(root)
                args.seed_database_run, args.fixed_intrinsics_from = 'seed', 'component_000'
                fake, calls, _ = self.fake_seed_colmap(**case)
                with self.assertRaisesRegex(ValueError, 'camera'):
                    self.seed_call(cli, root, run, args, fake)
                self.assertNotIn('update', calls)

    def test_seed_copies_db_freezes_camera_and_reverifies(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, run, args = self.setup_run(root)
            seed = self.setup_seed(root)
            before = sha256_file(seed / 'database.db')
            args.seed_database_run, args.fixed_intrinsics_from = 'seed', 'component_000'
            fake, calls, updated = self.fake_seed_colmap()
            provenance = self.seed_call(cli, root, run, args, fake)
            self.assertEqual(sha256_file(seed / 'database.db'), before)
            self.assertTrue((run / 'database.db').is_file())
            self.assertEqual(updated[0]['camera_id'], 1)
            self.assertEqual(updated[0]['params'], [800., 800., 540., 960., 0., 0., 0., 0.])
            self.assertTrue(updated[0]['has_prior_focal_length'])
            names = [c for c in calls if not isinstance(c, tuple) or c[0] == 'verify']
            self.assertLess(names.index('update'), names.index('clear'))
            self.assertLess(names.index('clear'), names.index(('verify', 4)))
            self.assertLess(calls.index('close'), calls.index(('verify', 4)))
            self.assertTrue(all(c[1] == 'database.db' for c in calls if isinstance(c, tuple) and c[0] == 'open'))
            self.assertEqual(provenance['seed_database_run'], 'seed')
            self.assertEqual(provenance['seed_database_sha256'], before)
            self.assertEqual(provenance['fixed_intrinsics']['component_id'], 'component_000')
            self.assertEqual(provenance['fixed_intrinsics']['params'], [800., 800., 540., 960., 0., 0., 0., 0.])
            self.assertEqual(provenance['reverified_pairs'], 42)
            self.assertEqual(provenance['matching_policy'], {'mode': 'sequential', 'overlap': 32})

    def test_features_only_requires_seed(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(cli, 'ROOT', root), patch.object(cli, 'run_full') as run:
                result = cli.main(['--audit-run', 'audit', '--run-id', 'new_full', '--seed-features-only'])
            self.assertEqual(result, 2)
            run.assert_not_called()
            self.assertIn('seed', json.loads((root / 'outputs/new_full/status.json').read_text())['reason'])

    def test_features_only_clears_matches_and_skips_reverify(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, run, args = self.setup_run(root)
            seed = self.setup_seed(root)
            before = sha256_file(seed / 'database.db')
            args.seed_database_run, args.fixed_intrinsics_from, args.seed_features_only = 'seed', 'component_000', True
            fake, calls, updated = self.fake_seed_colmap()
            provenance = self.seed_call(cli, root, run, args, fake)
            self.assertEqual(sha256_file(seed / 'database.db'), before)
            self.assertIn('clear_matches', calls)
            self.assertIn('clear', calls)
            self.assertTrue(updated[0]['has_prior_focal_length'])
            self.assertFalse(any(isinstance(c, tuple) and c[0] == 'verify' for c in calls))
            self.assertTrue(provenance['matches_cleared'])
            self.assertIsNone(provenance['reverified_pairs'])

    def test_seeded_features_only_runs_sequential_matching(self):
        self.check_cpu_models('sequential', loop_detection=True, seeded=True, features_only=True)

    def test_seed_rejects_new_matching_flags(self):
        cli = self.cli()
        for extra in (['--loop-detection'], ['--vocab-tree-path', 'vocab.bin'], ['--matching', 'sequential'],
                      ['--quadratic-overlap'], ['--match-ratio', '0.85'], ['--peak-threshold', '0.002'],
                      ['--seed-features-only', '--peak-threshold', '0.002']):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                with patch.object(cli, 'ROOT', root), patch.object(cli, 'run_full') as run:
                    result = cli.main(['--audit-run', 'audit', '--run-id', 'new_full',
                                       '--seed-database-run', 'seed', *extra])
                self.assertEqual(result, 2)
                run.assert_not_called()
                status = json.loads((root / 'outputs/new_full/status.json').read_text())
                self.assertIn('seed', status['reason'])

    def test_seeded_run_skips_matching_and_freezes_intrinsics(self):
        self.check_cpu_models('exhaustive', seeded=True)

    def test_resource_rejection_precedes_numpy_colmap_import(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, run, args = self.setup_run(root)
            original_import = builtins.__import__
            def guarded_import(name, *args, **kwargs):
                if name in ('numpy', 'pycolmap', 'room_reconstruction.full_cameras', 'room_reconstruction.poses'):
                    raise AssertionError('Heavy import reached before resource gate')
                return original_import(name, *args, **kwargs)
            with patch.object(cli, 'evaluate_resources', return_value={'resource_ready': False, 'errors': ['low memory']}), \
                    patch('builtins.__import__', side_effect=guarded_import):
                with self.assertRaisesRegex(ValueError, 'low memory'):
                    cli.run_full(root, run, args)
            self.assertFalse((run / 'manifest.json').exists())

    def test_incomplete_audit_rejected_before_copying_frames(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            audit, run, args = self.setup_run(root)
            (audit / 'status.json').write_text('{"stage":"video_audit","status":"failed"}')
            with patch.object(cli, 'evaluate_resources', return_value={'resource_ready': True}):
                with self.assertRaisesRegex(ValueError, 'completed video_audit'):
                    cli.run_full(root, run, args)
            self.assertFalse((run / 'images').exists())

    def test_main_reports_accepted_partial_coverage_without_calling_it_complete(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            report = dict(camera_ready=True, coverage_complete=False, partial_coverage=True,
                          accepted_union_count=5, selected_frame_count=302)
            with patch.object(cli, 'ROOT', root), patch.object(cli, 'run_full', return_value=report) as run:
                result = cli.main(['--audit-run', 'audit', '--run-id', 'new_full'])
            self.assertEqual(result, 0)
            args = run.call_args.args[2]
            self.assertEqual((args.threads, args.max_image_size, args.max_features, args.camera_model),
                             (4, 960, 4096, 'OPENCV'))
            self.assertEqual((args.matching, args.overlap), ('exhaustive', 16))
            status = json.loads((root / 'outputs/new_full/status.json').read_text())
            self.assertEqual(status['status'], 'camera_passed')
            self.assertTrue(status['camera_ready'])
            self.assertFalse(status['coverage_complete'])
            self.assertTrue(status['partial_coverage'])

    def test_cpu_models_preserved_separately_and_accepted_components_undistorted(self):
        self.check_cpu_models('exhaustive')

    def test_sequential_cpu_pairing_preserves_full_selection_and_arguments(self):
        self.check_cpu_models('sequential')

    def test_sequential_loop_detection_flag_reaches_pairing(self):
        self.check_cpu_models('sequential', loop_detection=True)

    def test_helper_frames_join_the_matching_and_leave_the_models(self):
        self.check_cpu_models('sequential', seeded=True, features_only=True, helpers=True)

    def test_calibration_maps_once_freely_then_freezes_the_largest_model(self):
        self.check_cpu_models('sequential', calibrate=True)

    def test_calibration_is_refused_for_a_seeded_attempt(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, 'ROOT', Path(tmp).resolve()), \
                patch.object(cli, 'run_full') as run:
            self.assertEqual(cli.main(['--audit-run', 'audit', '--run-id', 'new_full', '--calibrate',
                                       '--seed-database-run', 'seed']), 2)
        run.assert_not_called()

    def test_misplaced_frames_are_dropped_and_reported(self):
        dropped = {}
        def drop(model, times):
            dropped.update(times)
            model.ids = [i for i in model.ids if i != 4]
            return ['f004.jpg'] if len(model.ids) == 2 else []
        with patch('room_reconstruction.camera_jumps.drop_misplaced', side_effect=drop):
            report = self.check_cpu_models('exhaustive', jumps=True)
        self.assertEqual(dropped['f004.jpg'], 2.0167)
        self.assertEqual(report['misplaced_frames'], ['f004.jpg'])
        # The model left with 2 frames goes; f005 was alone from the start.
        self.assertEqual([c['frame_ids'] for c in report['components']], [['f000', 'f001', 'f002'], ['f005']])

    def test_helper_frames_need_sequential_matching(self):
        cli = self.cli()
        for extra in ([], ['--matching', 'sequential', '--helper-fps', '0'],
                      ['--matching', 'exhaustive'], ['--seed-database-run', 'seed']):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                with patch.object(cli, 'ROOT', Path(tmp).resolve()), patch.object(cli, 'run_full') as run:
                    result = cli.main(['--audit-run', 'audit', '--run-id', 'new_full', '--helper-fps', '10', *extra])
                self.assertEqual(result, 2)
                run.assert_not_called()

    def test_helper_frames_allow_the_contrast_threshold_with_seeded_features(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, 'ROOT', Path(tmp).resolve()), \
                patch.object(cli, 'run_full', side_effect=RuntimeError('reached')) as run:
            cli.main(['--audit-run', 'audit', '--run-id', 'new_full', '--helper-fps', '10', '--matching', 'sequential',
                      '--seed-database-run', 'seed', '--seed-features-only', '--peak-threshold', '0.002'])
        run.assert_called_once()

    def test_merge_flag_passes_models_through_merge(self):
        self.check_cpu_models('exhaustive', merge=True)

    def test_without_merge_flag_models_untouched(self):
        self.check_cpu_models('exhaustive')

    def test_merge_error_fails_attempt(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'outputs').mkdir()
            with patch.object(cli, 'ROOT', root), \
                    patch.object(cli, 'run_full', side_effect=RuntimeError('triangulation failed')):
                result = cli.main(['--audit-run', 'audit', '--run-id', 'merge_full', '--merge-shared-models'])
            self.assertEqual(result, 2)
            status = json.loads((root / 'outputs/merge_full/status.json').read_text())
            self.assertEqual(status['status'], 'failed')
            self.assertIn('triangulation failed', status['reason'])

    def test_nonpositive_overlap_rejected_before_reconstruction(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(cli, 'ROOT', root), patch.object(cli, 'run_full') as run:
                result = cli.main(['--audit-run', 'audit', '--run-id', 'new_full', '--overlap', '0'])
            self.assertEqual(result, 2)
            run.assert_not_called()
            status = json.loads((root / 'outputs/new_full/status.json').read_text())
            self.assertIn('overlap', status['reason'])

    def check_cpu_models(self, matching_mode, loop_detection=False, seeded=False, features_only=False, merge=False,
                         helpers=False, calibrate=False, jumps=False):
        cli = self.cli()
        helper = 'f003_helper01.jpg'
        class Model:
            def __init__(self, ids, undistorted=False):
                self.ids = ids
                width, height, focal = (800, 1420, 600) if undistorted else (1080, 1920, 800)
                camera = SimpleNamespace(width=width, height=height,
                    model_name='PINHOLE' if undistorted else 'OPENCV',
                    params=np.array([focal, focal, width / 2, height / 2]),
                    calibration_matrix=lambda: np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]))
                self.cameras = {1: camera}
                self.points3D = {1: None}
                self.images = {i: SimpleNamespace(name=helper if i == 100 else f'f{i:03}.jpg', camera_id=1, frame_id=i,
                    projection_center=lambda: np.zeros(3),
                    cam_from_world=lambda: SimpleNamespace(matrix=lambda: np.column_stack([np.eye(3), [1, 2, 3]]))) for i in ids}
            def reg_image_ids(self):
                return self.ids
            def deregister_frame(self, frame_id):
                self.ids = [i for i in self.ids if i != frame_id]
            def write(self, path):
                (Path(path) / 'native.bin').write_bytes(b'model')
        models = {8: Model([2, 3, 100, 4] if helpers else [2, 3, 4]), 2: Model([0, 1, 2]), 9: Model([5])}
        extracted = []
        undistorted = {}
        calls = []
        matching_calls = []
        expected_vocab_tree = None
        def undistort(output, primary, images, **kwargs):
            output = Path(output)
            (output / 'images').mkdir(parents=True)
            index = int(output.parent.name.rsplit('_', 1)[1])
            ids = [0, 1, 2] if index == 0 else [2, 3, 4]
            for i in ids:
                (output / 'images' / f'f{i:03}.jpg').write_bytes(b'undistorted')
            undistorted[str(output / 'sparse')] = Model(ids, True)
            calls.append(output.parent.name)
        options = lambda: SimpleNamespace(sift=SimpleNamespace(), mapper=SimpleNamespace(init_min_num_inliers=100))
        fake = SimpleNamespace(__version__='4.2.1', FeatureExtractionOptions=options,
            FeatureMatchingOptions=options, ImageReaderOptions=options, IncrementalPipelineOptions=options,
            SequentialPairingOptions=options,
            Database=SimpleNamespace(open=lambda path: SimpleNamespace(clear_two_view_geometries=lambda: None,
                                                                      close=lambda: None)),
            BundleAdjustmentBackend=SimpleNamespace(CERES='ceres'), CameraMode=SimpleNamespace(SINGLE='single'),
            Device=SimpleNamespace(cpu='cpu'), extract_features=lambda *a, **k: None,
            match_exhaustive=lambda *a, **k: None, incremental_mapping=lambda *a, **k: models,
            undistort_images=undistort, Reconstruction=lambda path: undistorted[str(path)])
        def extract(*args, **kwargs):
            self.assertFalse(seeded and not helpers, 'Seeded attempt must reuse the copied database features')
            extracted.append((kwargs.get('image_names'), vars(kwargs['reader_options']).get('existing_camera_id')))
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '4')
            self.assertFalse(kwargs['extraction_options'].use_gpu)
            self.assertEqual(kwargs['device'], 'cpu')
            expected = (1600, 8192) if matching_mode == 'sequential' else (960, 4096)
            self.assertEqual((kwargs['extraction_options'].max_image_size,
                              kwargs['extraction_options'].sift.max_num_features), expected)
            # Unset options keep COLMAP's own defaults.
            self.assertEqual(vars(kwargs['extraction_options'].sift).get('peak_threshold'),
                             .002 if matching_mode == 'sequential' else None)
        def match(*args, **kwargs):
            self.assertFalse(seeded and not features_only, 'Seeded attempt must reuse the copied database matches')
            matching_calls.append('exhaustive')
            self.assertFalse(kwargs['matching_options'].use_gpu)
            self.assertEqual(kwargs['device'], 'cpu')
        def sequential(*args, **kwargs):
            matching_calls.append('sequential')
            self.assertFalse(seeded and not features_only, 'Seeded attempt must reuse the copied database matches')
            self.assertFalse(kwargs['matching_options'].use_gpu)
            self.assertEqual(kwargs['device'], 'cpu')
            self.assertEqual(kwargs['matching_options'].sift.max_ratio, .85)
            pairing = kwargs['pairing_options']
            self.assertEqual(pairing.overlap, 16)
            self.assertEqual(pairing.num_threads, 4)
            self.assertEqual(pairing.quadratic_overlap, features_only)
            self.assertEqual(pairing.loop_detection, loop_detection)
            if loop_detection:
                self.assertEqual(pairing.vocab_tree_path, expected_vocab_tree)
        mapped = []
        def mapping(*args, **kwargs):
            mapped.append((Path(args[2]).name, vars(kwargs['options']).get('ba_refine_focal_length')))
            self.assertFalse(kwargs['options'].ba_use_gpu)
            self.assertEqual(kwargs['options'].ba_global_backend, 'ceres')
            self.assertEqual(kwargs['options'].min_model_size, 10 if seeded and not helpers else 3)
            if seeded:
                options = kwargs['options']
                self.assertEqual((options.ba_refine_focal_length, options.ba_refine_principal_point,
                                  options.ba_refine_extra_params), (False, False, False))
            return models
        fake.extract_features, fake.match_exhaustive, fake.incremental_mapping = extract, match, mapping
        fake.match_sequential = sequential
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            audit, run, args = self.setup_run(root)
            args.matching = matching_mode
            args.loop_detection = loop_detection
            args.vocab_tree_path = None
            if loop_detection:
                args.vocab_tree_path = str(root / 'vocab_tree.bin')
                Path(args.vocab_tree_path).write_bytes(b'vocab-tree-fixture')
                expected_vocab_tree = str(Path(args.vocab_tree_path).resolve())
            if seeded:
                args.seed_database_run, args.fixed_intrinsics_from, args.min_model_size = 'seed', 'component_000', 10
                args.seed_features_only = args.quadratic_overlap = features_only
            args.calibrate = calibrate
            if helpers:
                args.helper_fps, args.min_model_size = 10, 3
                (root / 'raw.mov').write_bytes(b'video')
                (audit / 'source_manifest.json').write_text(json.dumps({'source_path': str(root / 'raw.mov')}))
                manifest = json.loads((audit / 'frame_manifest.json').read_text())
                (audit / 'frame_manifest.json').write_text(json.dumps(dict(manifest, source_sha256=sha256_file(root / 'raw.mov'))))
            if matching_mode == 'sequential':
                args.max_image_size, args.max_features = 1600, 8192
                args.peak_threshold, args.match_ratio = .002, .85
            original_manifest = (audit / 'frame_manifest.json').read_bytes()
            args.merge_shared_models = merge
            merge_calls = []
            def fake_merge(p, models_in, database, images, output, threads, frozen_intrinsics):
                merge_calls.append(dict(output=output, threads=threads, frozen=frozen_intrinsics))
                return {2: models_in[2], 9: models_in[9]}, {'merged': True, 'absorbed': [{'model_id': 8}]}
            with patch('room_reconstruction.model_merge.merge_shared_models', side_effect=fake_merge), \
                    patch.object(cli, 'evaluate_resources', return_value={'resource_ready': True}), \
                    patch.dict('sys.modules', {'pycolmap': fake}), \
                    patch.dict(os.environ), \
                    patch('room_reconstruction.poses.observation_residuals', return_value=[.1, .5]), \
                    patch('room_reconstruction.helper_frames.weak_pairs', return_value=[3]), \
                    patch('room_reconstruction.helper_frames.shared_camera', return_value=7), \
                    patch('room_reconstruction.helper_frames.extract_helpers', return_value=[helper]) as extract_helpers, \
                    patch.object(cli, 'reverify', return_value=12) as reverify, \
                    patch.object(cli, 'set_calibration', return_value={'params': [800.]}) as set_calibration, \
                    patch.object(cli, 'prepare_seed_database', return_value={
                        'seed_database_run': 'seed', 'matching_policy': {'mode': 'sequential', 'overlap': 32}}) as seed:
                report = cli.run_full(root, run, args)
            if jumps:
                return report
            self.assertEqual(seed.called, seeded)
            self.assertEqual(report['camera_policy']['merge_shared_models'], merge)
            if merge:
                self.assertEqual(merge_calls, [dict(output=run / 'sparse/merged', threads=4, frozen=False)])
                self.assertTrue(report['model_merge']['merged'])
                self.assertEqual(len(report['components']), 2)
                self.assertTrue(report['model_relationship'].startswith('Models sharing'))
                return
            self.assertEqual(merge_calls, [])
            self.assertIsNone(report.get('model_merge'))
            self.assertEqual(report['camera_policy']['min_model_size'], 10 if seeded and not helpers else 3)
            self.assertEqual(report['camera_policy']['intrinsics_refinement'], 'frozen' if seeded or calibrate else 'refined')
            if calibrate:
                self.assertEqual(mapped, [('calibration', None), ('sparse', False)])
                self.assertIs(set_calibration.call_args.args[2], models[8])  # the model with the most images
                self.assertEqual(reverify.call_count, 1)
                self.assertEqual(report['camera_policy']['calibration'], {'params': [800.], 'reverified_pairs': 12})
                return
            self.assertFalse(set_calibration.called)
            if helpers:
                video, rows, weak, fps, images = extract_helpers.call_args.args
                self.assertEqual((video, weak, fps, images), (root / 'raw.mov', [3], 10, run / 'images'))
                self.assertEqual(extracted, [([helper], 7)])
                self.assertEqual(matching_calls, ['sequential', 'sequential'])
                self.assertEqual([c['frame_ids'] for c in report['components']], [['f000', 'f001', 'f002'], ['f002', 'f003', 'f004']])
                self.assertEqual((report['helper_frames']['weak_pairs'], report['helper_frames']['frames']), (1, 1))
                return
            self.assertFalse(extract_helpers.called)
            if features_only:
                self.assertEqual(matching_calls, ['sequential'])
                self.assertEqual(report['matching_policy']['mode'], 'sequential')
                self.assertEqual(report['matching_policy']['features_from_seed'], 'seed')
                self.assertTrue(report['matching_policy']['quadratic_overlap'])
                self.assertTrue(report['matching_policy']['loop_detection'])
                return
            if seeded:
                self.assertEqual(report['camera_policy']['seed']['seed_database_run'], 'seed')
                self.assertEqual(report['matching_policy'], {'mode': 'seeded', 'seed_database_run': 'seed',
                                                             'source': {'mode': 'sequential', 'overlap': 32}})
                self.assertEqual(json.loads((run / 'manifest.json').read_text())['camera_policy']['min_model_size'], 10)
                return
            self.assertEqual(matching_calls, [matching_mode])
            parent_manifest = json.loads((run / 'manifest.json').read_text())
            self.assertEqual(parent_manifest['arguments']['matching'], matching_mode)
            self.assertEqual(parent_manifest['arguments']['overlap'], 16)
            self.assertEqual(len(parent_manifest['selected_frames']), 7)
            self.assertEqual(report['matching_policy']['mode'], matching_mode)
            self.assertEqual(report['matching_policy']['device'], 'cpu')
            self.assertEqual(calls, ['component_000', 'component_001'])
            self.assertEqual(report['accepted_union_count'], 5)
            self.assertEqual(report['registered_union_count'], 6)
            self.assertEqual(report['missing_frame_ids'], ['f005', 'f006'])
            self.assertFalse(report['coverage_complete'])
            self.assertEqual([c['model_id'] for c in report['components']], [2, 8, 9])
            for index in range(3):
                component = run / 'components' / f'component_{index:03}'
                self.assertTrue((component / 'primary/native.bin').exists())
                self.assertEqual(json.loads((component / 'status.json').read_text())['camera_ready'], index < 2)
                manifest = json.loads((component / 'manifest.json').read_text())
                self.assertEqual(manifest['stage'], 'camera_full_component')
                if index == 1:
                    self.assertEqual(manifest['selected_frames'][-1]['split'], 'validation')
            pinhole = json.loads((run / 'components/component_001/undistorted/cameras.json').read_text())['frames'][-1]
            self.assertEqual(pinhole['audit_split'], 'validation')
            self.assertEqual(pinhole['image_size'], [800, 1420])
            self.assertEqual(pinhole['K'][0][0], 600)
            self.assertEqual((audit / 'frame_manifest.json').read_bytes(), original_manifest)


if __name__ == '__main__':
    unittest.main()
