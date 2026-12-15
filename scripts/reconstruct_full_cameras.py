#!/usr/bin/env python3
"""CPU SfM over every audited video frame, preserving separate component worlds."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from room_reconstruction.pipeline_layout import resolve_run_dir
from room_reconstruction.provenance import create_run_dir, git_snapshot, load_yaml, sha256_file, write_json
from room_reconstruction.resources import ResourcePolicy, evaluate_resources, parse_mem_available


MERGED_RELATIONSHIP = ('Models sharing ≥6 registered frames merged by Sim(3) on shared camera centres, '
                       're-triangulated and bundle-adjusted; other models kept separate')


def progress(run, message):
    line = f'{datetime.now(timezone.utc).isoformat()} {message}'
    with (run / 'progress.log').open('a') as stream:
        stream.write(line + '\n')
    print(line, flush=True)


def set_calibration(p, db, model):
    """Give the database's single camera the calibration of `model`, as a prior; returns that calibration."""
    (db_camera,) = db.read_all_cameras()
    if len(model.cameras) != 1:
        raise ValueError('Fixed intrinsics component must hold exactly one camera')
    (camera,) = model.cameras.values()
    if (camera.model_name, camera.width, camera.height) != (db_camera.model_name, db_camera.width, db_camera.height):
        raise ValueError('Fixed intrinsics camera model or size differs from the seed database camera')
    camera.camera_id, camera.has_prior_focal_length = db_camera.camera_id, True
    db.update_camera(camera)
    return {'model': camera.model_name, 'size': [camera.width, camera.height], 'params': [float(v) for v in camera.params]}


def reverify(p, run, database, threads):
    """Verify the database's matches again with its calibrated camera; the number of pairs that pass."""
    progress(run, 'CPU re-verification of matches with frozen intrinsics')
    verifier = p.GeometricVerifierOptions()
    verifier.num_threads = threads
    p.geometric_verification(database, verifier_options=verifier)
    db = p.Database.open(database)
    try:
        pairs = int(db.num_verified_image_pairs())
    finally:
        db.close()
    if pairs <= 0:
        raise ValueError('Re-verification produced no verified image pairs')
    return pairs


def prepare_seed_database(p, root, run, args, frames, audit_manifest_sha256):
    """Copy a finished S03 database read-only; optionally freeze one component's calibration and re-verify."""
    seed = resolve_run_dir(root, args.seed_database_run)
    if not seed.is_relative_to(root / 'outputs'):
        raise ValueError('Seed run escapes outputs')
    try:
        status = json.loads((seed / 'status.json').read_text())
        manifest = json.loads((seed / 'manifest.json').read_text())
    except (OSError, ValueError) as exc:
        raise ValueError('Seed database requires a finished full camera run') from exc
    if status.get('stage') != 'camera_full' or status.get('status') not in ('camera_passed', 'camera_rejected'):
        raise ValueError('Seed database requires a finished full camera run')
    if (manifest.get('audit_run') != args.audit_run
            or manifest.get('audit_manifest_sha256') != audit_manifest_sha256):
        raise ValueError('Seed run was built from a different audit cohort')
    source = seed / 'database.db'
    seed_sha = sha256_file(source)
    database = run / 'database.db'
    shutil.copy2(source, database)
    provenance = {'seed_database_run': args.seed_database_run, 'seed_database_sha256': seed_sha,
                  'copied_database_sha256': sha256_file(database), 'fixed_intrinsics': None, 'reverified_pairs': None,
                  'matching_policy': manifest.get('matching_policy'), 'matches_cleared': False}
    db = p.Database.open(database)
    try:
        names = {image.name for image in db.read_all_images()}
        if names != {Path(row['image_path']).name for row in frames}:
            raise ValueError('Seed database image names differ from the audited frames')
        cameras = db.read_all_cameras()
        if len(cameras) != 1:
            raise ValueError('Seed database must hold exactly one shared camera')
        if args.seed_features_only:
            # Keep only seed features; this attempt computes and verifies its own matches.
            db.clear_matches()
            db.clear_two_view_geometries()
            provenance['matches_cleared'] = True
        if args.fixed_intrinsics_from:
            fixed = p.Reconstruction(seed / 'components' / args.fixed_intrinsics_from / 'primary')
            provenance['fixed_intrinsics'] = dict(component_id=args.fixed_intrinsics_from, **set_calibration(p, db, fixed))
            if not args.seed_features_only:
                db.clear_two_view_geometries()
    finally:
        db.close()
    if args.fixed_intrinsics_from and not args.seed_features_only:
        provenance['reverified_pairs'] = reverify(p, run, database, args.threads)
    return provenance


def run_full(root, run, args):
    started = time.monotonic()
    config = load_yaml(root / args.config)
    if config.get('profile') != 'server' or Path(config['paths']['project_root']).resolve() != root:
        raise ValueError('Full camera reconstruction requires the declared server project root')
    policy = ResourcePolicy.from_mapping(config.get('compute', {}))
    policy = replace(policy, min_host_available_gib=max(8, policy.min_host_available_gib),
                     min_disk_free_gib=max(50, policy.min_disk_free_gib))
    if not 1 <= args.threads <= min(4, policy.cpu_threads):
        raise ValueError('Threads exceed configured CPU resource policy')
    if args.matching not in ('exhaustive', 'sequential') or args.overlap <= 0:
        raise ValueError('Matching must be exhaustive/sequential and overlap must be positive')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    try:
        memory = parse_mem_available(Path('/proc/meminfo').read_text())
    except (OSError, ValueError):
        memory = None
    resources = evaluate_resources(gpus=[], policy=policy, selector=None, mem_available_bytes=memory,
        disk_free_bytes=shutil.disk_usage(run).free, busy_uuids=None, gpu_required=False)
    write_json(run / 'resources.json', resources)
    if not resources['resource_ready']:
        raise ValueError('; '.join(resources['errors']))
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', args.audit_run):
        raise ValueError('audit-run must be a run ID within outputs')
    audit = resolve_run_dir(root,args.audit_run)
    if not audit.is_relative_to(root / 'outputs'):
        raise ValueError('Audit run escapes outputs')
    audit_status_path, manifest_path = audit / 'status.json', audit / 'frame_manifest.json'
    try:
        status = json.loads(audit_status_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError('Full reconstruction requires a completed video_audit status.json') from exc
    if not isinstance(status, dict) or status.get('stage') != 'video_audit' or status.get('status') != 'complete':
        raise ValueError('Full reconstruction requires a completed video_audit status.json')
    manifest = json.loads(manifest_path.read_text())
    # Heavy numerical/SfM imports remain behind the CPU resource and audit gates.
    from room_reconstruction.full_cameras import (select_full_frames, production_cameras,
                                                  component_quality, coverage_summary)
    from room_reconstruction.poses import copy_pilot_images, observation_residuals
    from room_reconstruction import camera_jumps, helper_frames, model_merge
    frames = select_full_frames(manifest['frames'])
    common = {'audit_run': args.audit_run, 'scope': manifest.get('scope'),
              'audit_manifest_sha256': sha256_file(manifest_path),
              'audit_status_sha256': sha256_file(audit_status_path), 'source_sha256': manifest['source_sha256'],
              'production_uses_original_validation': True, 'reconstruction_role': 'production',
              'matching_policy': {'mode': args.matching,
                  'overlap': args.overlap if args.matching == 'sequential' else None,
                  'quadratic_overlap': args.quadratic_overlap, 'loop_detection': args.loop_detection, 'device': 'cpu',
                  'vocab_tree_path': str(Path(args.vocab_tree_path).resolve()) if args.vocab_tree_path else None,
                  'num_threads': args.threads},
              'camera_policy': {'min_model_size': args.min_model_size,
                  'intrinsics_refinement': 'frozen' if args.fixed_intrinsics_from or args.calibrate else 'refined',
                  'seed_database_run': args.seed_database_run, 'seed': None,
                  'merge_shared_models': args.merge_shared_models},
              'evaluation_scope': 'All audit splits used as production input; no unbiased held-out evaluation',
              'nvs_metrics': 'unavailable; production input includes original audit validation images'}
    import numpy as np
    import pycolmap as p
    if p.__version__ != '4.2.1':
        raise ValueError(f'Validated PyCOLMAP API requires 4.2.1; found {p.__version__}')
    if args.seed_database_run:
        progress(run, f'Seed database copied read-only from {args.seed_database_run}')
        common['camera_policy']['seed'] = prepare_seed_database(
            p, root, run, args, frames, common['audit_manifest_sha256'])
        if args.seed_features_only:
            common['matching_policy']['features_from_seed'] = args.seed_database_run
        else:
            # Features and matches come from the seed; record its matching, not this CLI's unused options.
            common['matching_policy'] = {'mode': 'seeded', 'seed_database_run': args.seed_database_run,
                                         'source': common['camera_policy']['seed']['matching_policy']}
    write_json(run / 'manifest.json', dict(common, stage='camera_full', source=git_snapshot(root),
        arguments=vars(args), selected_frames=frames,
        observed_timestamp_range_seconds=[frames[0]['timestamp_seconds'], frames[-1]['timestamp_seconds']]))
    progress(run, f'Copying all {len(frames)} audited observations at native resolution')
    copy_pilot_images(audit, run / 'images', frames)
    extraction = p.FeatureExtractionOptions()
    extraction.max_image_size = args.max_image_size
    extraction.num_threads, extraction.use_gpu = args.threads, False
    extraction.sift.max_num_features = args.max_features
    if args.peak_threshold is not None:
        extraction.sift.peak_threshold = args.peak_threshold
    matching = p.FeatureMatchingOptions()
    matching.num_threads, matching.use_gpu = args.threads, False
    if args.match_ratio is not None:
        matching.sift.max_ratio = args.match_ratio
    reader = p.ImageReaderOptions()
    reader.camera_model = args.camera_model
    mapping = p.IncrementalPipelineOptions()
    mapping.num_threads, mapping.mapper.num_threads = args.threads, args.threads
    mapping.ba_use_gpu, mapping.min_model_size = False, args.min_model_size
    if args.fixed_intrinsics_from:
        mapping.ba_refine_focal_length = mapping.ba_refine_principal_point = mapping.ba_refine_extra_params = False
    mapping.ba_local_backend = p.BundleAdjustmentBackend.CERES
    mapping.ba_global_backend = p.BundleAdjustmentBackend.CERES
    mapping.ba_local_max_num_iterations, mapping.ba_global_max_num_iterations = 25, 50
    mapping.ba_global_max_refinements, mapping.random_seed = 2, 0
    database, images, sparse = run / 'database.db', run / 'images', run / 'sparse'
    sparse.mkdir()
    def calibrate():
        # COLMAP starts from a guessed focal length. A first reconstruction measures it; verified again with it, the
        # matches connect more frames.
        if not args.calibrate:
            return
        progress(run, 'CPU calibration: a first reconstruction measures the intrinsics')
        (run / 'calibration').mkdir()
        first = p.incremental_mapping(database, images, run / 'calibration', options=mapping)
        if not first:
            raise ValueError('No reconstruction to calibrate the camera from')
        db = p.Database.open(database)
        try:
            calibration = set_calibration(p, db, max(first.values(), key=lambda model: len(model.reg_image_ids())))
            db.clear_two_view_geometries()
        finally:
            db.close()
        mapping.ba_refine_focal_length = mapping.ba_refine_principal_point = mapping.ba_refine_extra_params = False
        common['camera_policy']['calibration'] = dict(calibration, reverified_pairs=reverify(p, run, database, args.threads))

    if args.seed_database_run:
        progress(run, 'Seeded attempt: reuse copied features; no extraction')
    else:
        progress(run, 'CPU feature extraction; shared single camera; CUDA hidden')
        p.extract_features(database, images, camera_mode=p.CameraMode.SINGLE, reader_options=reader,
                           extraction_options=extraction, device=p.Device.cpu)
    if args.seed_database_run and not args.seed_features_only:
        progress(run, 'Seeded attempt: reuse copied matches; no matching')
    else:
        if args.matching == 'sequential':
            pairing = p.SequentialPairingOptions()
            pairing.overlap, pairing.num_threads = args.overlap, args.threads
            pairing.quadratic_overlap = args.quadratic_overlap
            pairing.loop_detection = args.loop_detection
            if args.loop_detection:
                if not args.vocab_tree_path:
                    raise ValueError('Loop detection requires a local --vocab-tree-path; offline download is disabled')
                vocab_tree = Path(args.vocab_tree_path).resolve()
                if not vocab_tree.is_file():
                    raise ValueError(f'Loop detection vocabulary tree is missing: {vocab_tree}')
                pairing.vocab_tree_path = str(vocab_tree)
            progress(run, f'CPU sequential matching: overlap={args.overlap}; loop closure={args.loop_detection}')
            p.match_sequential(database, matching_options=matching, pairing_options=pairing, device=p.Device.cpu)
            calibrate()
            if args.helper_fps:
                video = Path(json.loads((audit / 'source_manifest.json').read_text())['source_path']).resolve()
                if not video.is_relative_to(root) or sha256_file(video) != manifest['source_sha256']:
                    raise ValueError('Helper frames need the audited source video')
                # Weak: too few matches for COLMAP to start a model from the two frames.
                weak = helper_frames.weak_pairs(database, [Path(row['image_path']).name for row in frames],
                                                mapping.mapper.init_min_num_inliers)
                helpers = helper_frames.extract_helpers(video, frames, weak, args.helper_fps, images)
                common['helper_frames'] = dict(fps=args.helper_fps, weak_pairs=len(weak), frames=len(helpers))
                progress(run, f'Helper frames: {len(helpers)} between {len(weak)} weakly matched neighbours')
                if helpers:
                    reader.existing_camera_id = helper_frames.shared_camera(database)
                    p.extract_features(database, images, image_names=helpers, camera_mode=p.CameraMode.SINGLE,
                                       reader_options=reader, extraction_options=extraction, device=p.Device.cpu)
                    p.match_sequential(database, matching_options=matching, pairing_options=pairing, device=p.Device.cpu)
        else:
            progress(run, f'CPU exhaustive matching: {len(frames) * (len(frames) - 1) // 2} image pairs')
            p.match_exhaustive(database, matching_options=matching, device=p.Device.cpu)
            calibrate()
    progress(run, f"CPU incremental mapping; min_model_size={args.min_model_size}; "
                  f"intrinsics {common['camera_policy']['intrinsics_refinement']}; preserve all returned models")
    models = p.incremental_mapping(database, images, sparse, options=mapping)
    if args.merge_shared_models:
        progress(run, 'CPU merge of models sharing registered frames; re-triangulation and global BA')
        models, common['model_merge'] = model_merge.merge_shared_models(
            p, models, database, images, sparse / 'merged', args.threads, bool(args.fixed_intrinsics_from))
        progress(run, f"Model merge: merged={common['model_merge']['merged']} "
                      f"absorbed={[row['model_id'] for row in common['model_merge']['absorbed']]}")
    if args.helper_fps:
        models = helper_frames.drop_helpers(models, args.min_model_size)
    seconds = {Path(row['image_path']).name: float(row['timestamp_seconds']) for row in frames}
    common['misplaced_frames'] = []
    for model_id, model in list(models.items()):
        misplaced = camera_jumps.drop_misplaced(model, seconds)
        if misplaced:
            progress(run, f'Model {model_id}: {len(misplaced)} frames dropped, the camera cannot have moved there')
            common['misplaced_frames'] += misplaced
            if len(model.reg_image_ids()) < args.min_model_size:
                del models[model_id]
    ordered = sorted(models.items(), key=lambda item: (-len(item[1].reg_image_ids()), int(item[0])))
    (run / 'components').mkdir()
    by_name = {Path(row['image_path']).name: row for row in frames}
    components = []
    for index, (model_id, model) in enumerate(ordered):
        component_id = f'component_{index:03}'
        component = run / 'components' / component_id
        primary = component / 'primary'
        primary.mkdir(parents=True)
        model.write(primary)
        selected = sorted([by_name[model.images[i].name] for i in model.reg_image_ids()],
                          key=lambda row: (row['timestamp_seconds'], row['frame_id']))
        write_json(component / 'manifest.json', dict(common, stage='camera_full_component',
            parent_run=args.run_id, component_id=component_id, model_id=int(model_id),
            selected_frames=selected, coordinate_frame_id=component_id,
            coordinate_scope='Separate relative component-local world; not aligned to other models'))
        report = {'stage': 'camera_full_component', 'component_id': component_id,
                  'model_id': int(model_id), 'coordinate_frame_id': component_id,
                  'world': 'Relative unscaled component-local COLMAP world; no inter-component alignment',
                  'registered_images': len(selected), 'frame_ids': [row['frame_id'] for row in selected],
                  'points3D': len(model.points3D), 'undistorted': False,
                  'production_uses_original_validation': True,
                  'evaluation_scope': common['evaluation_scope']}
        try:
            cameras = production_cameras(model, frames, component_id)
            cameras['image_root'] = '../../images'
            quality = component_quality(observation_residuals(model), cameras)
            write_json(component / 'cameras.json', cameras)
        except (ValueError, KeyError, TypeError) as exc:
            # Keep native model for diagnosis; invalid numeric JSON cannot enter downstream geometry.
            cameras = {'frames': [], 'coordinate_frame_id': component_id, 'export_error': str(exc)}
            quality = component_quality([], cameras)
            report['camera_export_error'] = str(exc)
            write_json(component / 'cameras.json', cameras)
        report['quality'] = quality
        accepted = quality['passed']
        if accepted:
            progress(run, f'{component_id}: accepted {len(selected)} frames; undistorting independently')
            try:
                undistorted = component / 'undistorted'
                p.undistort_images(undistorted, primary, images, output_type='COLMAP', num_threads=args.threads)
                pinhole = p.Reconstruction(undistorted / 'sparse')
                native = {row['image_name']: row for row in cameras['frames']}
                pinhole_frames = []
                for image_id in pinhole.reg_image_ids():
                    image = pinhole.images[image_id]
                    camera = pinhole.cameras[image.camera_id]
                    if camera.model_name not in ('PINHOLE', 'SIMPLE_PINHOLE'):
                        raise ValueError('Undistorter did not produce a pinhole camera')
                    row = dict(native[image.name])
                    row.update(image_size=[camera.width, camera.height], camera_model=camera.model_name,
                        camera_params=camera.params.tolist(), K=camera.calibration_matrix().tolist(),
                        image_sha256=sha256_file(undistorted / 'images' / image.name))
                    pinhole_frames.append(row)
                if {row['frame_id'] for row in pinhole_frames} != set(report['frame_ids']):
                    raise ValueError('Undistortion changed registered frame membership')
                if not component_quality([0], {'frames': pinhole_frames})['calibration_valid']:
                    raise ValueError('Undistorted calibration is invalid')
                write_json(undistorted / 'cameras.json', dict(cameras,
                    frames=sorted(pinhole_frames, key=lambda row: row['timestamp_seconds']),
                    pixel_units='undistorted image pixels', image_root='images'))
                report['undistorted'] = True
            except Exception as exc:
                report['undistortion_error'] = f'{type(exc).__name__}: {exc}'
                accepted = False
        report['camera_ready'] = accepted
        write_json(component / 'report.json', report)
        write_json(component / 'status.json', {'stage': 'camera_full_component',
            'status': 'camera_passed' if accepted else 'camera_rejected', 'camera_ready': accepted,
            'inference_ready': False, 'coordinate_frame_id': component_id})
        components.append({'component_id': component_id, 'path': f'components/{component_id}',
            'model_id': int(model_id), 'accepted': accepted, 'frame_count': len(selected),
            'frame_ids': report['frame_ids'], 'quality': quality, 'undistorted': report['undistorted'],
            'coordinate_frame_id': component_id})
    coverage = coverage_summary(frames, components)
    passed = any(row['accepted'] for row in components)
    report = dict(common, stage='camera_full', components=components, candidate_model_count=len(components),
        component_count=len(components), accepted_component_count=sum(row['accepted'] for row in components),
        model_relationship=MERGED_RELATIONSHIP if common.get('model_merge', {}).get('merged') else
            'Returned models may overlap; retained in separate coordinate frames; no forced merging',
        camera_ready=passed, quality={'passed': passed, 'scope': 'At least one accepted component; coverage reported separately'},
        runtime_versions={'python': platform.python_version(), 'numpy': np.__version__, 'pycolmap': p.__version__},
        elapsed_seconds=time.monotonic() - started, **coverage)
    write_json(run / 'report.json', report)
    progress(run, f"Finished: accepted={report['accepted_component_count']} coverage={coverage['accepted_union_count']}/{len(frames)} complete={coverage['coverage_complete']}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-run', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config', default='configs/paths.server.yaml')
    parser.add_argument('--camera-model', choices=['OPENCV', 'SIMPLE_RADIAL', 'PINHOLE'], default='OPENCV')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-image-size', type=int, default=960)
    parser.add_argument('--max-features', type=int, default=4096)
    parser.add_argument('--peak-threshold', type=float, help='SIFT contrast threshold; lower finds more points on '
                        'plain or soft images (COLMAP default 0.0067)')
    parser.add_argument('--match-ratio', type=float, help='SIFT ratio test; higher keeps more matches (COLMAP default 0.8)')
    parser.add_argument('--matching', choices=['exhaustive', 'sequential'], default='exhaustive')
    parser.add_argument('--overlap', type=int, default=16)
    parser.add_argument('--loop-detection', action='store_true')
    parser.add_argument('--vocab-tree-path')
    parser.add_argument('--seed-database-run', help='Copy features/matches from a finished full camera run')
    parser.add_argument('--fixed-intrinsics-from', help='Seed component whose calibration is frozen (component_NNN)')
    parser.add_argument('--calibrate', action='store_true', help='Reconstruct once to measure the intrinsics, freeze them, '
                        'verify the matches again and reconstruct')
    parser.add_argument('--min-model-size', type=int, default=3)
    parser.add_argument('--seed-features-only', action='store_true',
                        help='Reuse only seed features; clear seed matches and run the matching options')
    parser.add_argument('--quadratic-overlap', action='store_true')
    parser.add_argument('--helper-fps', type=float, help='Add video frames at this rate where neighbouring frames match '
                        'poorly; they help tracking only and are not exported (sequential matching only)')
    parser.add_argument('--merge-shared-models', action='store_true',
                        help='Merge models that share registered frames before export, each gated on its shared '
                        '3D correspondences (re-triangulate + global BA)')
    args = parser.parse_args(argv)
    try:
        run = create_run_dir(ROOT.resolve(), args.run_id)
    except (OSError, ValueError) as exc:
        print(f'full cameras: {exc}', file=sys.stderr)
        return 2
    try:
        if min(args.threads, args.max_image_size, args.max_features, args.overlap) <= 0:
            raise ValueError('Threads, max-image-size, max-features and overlap must be positive')
        if args.min_model_size < 1:
            raise ValueError('min-model-size must be at least 1')
        if args.seed_features_only and not args.seed_database_run:
            raise ValueError('seed-features-only requires --seed-database-run')
        if args.seed_database_run and not args.seed_features_only and (args.loop_detection or args.vocab_tree_path
                                                                   or args.quadratic_overlap or args.match_ratio is not None
                                                                   or args.matching != 'exhaustive'):
            raise ValueError('A seeded attempt reuses the seed matches; new matching options are refused')
        if args.calibrate and args.seed_database_run:
            raise ValueError('A seeded attempt takes its intrinsics from --fixed-intrinsics-from, not --calibrate')
        if args.helper_fps is not None and (args.helper_fps <= 0 or args.matching != 'sequential'
                                            or args.seed_database_run and not args.seed_features_only):
            raise ValueError('Helper frames need a positive rate and sequential matching run by this attempt')
        if args.seed_database_run and args.peak_threshold is not None and args.helper_fps is None:
            raise ValueError('A seeded attempt reuses the seed features; --peak-threshold is refused')
        if args.fixed_intrinsics_from and not args.seed_database_run:
            raise ValueError('fixed-intrinsics-from requires --seed-database-run')
        if args.fixed_intrinsics_from and not re.fullmatch(r'component_\d{3}', args.fixed_intrinsics_from):
            raise ValueError('fixed-intrinsics-from must name component_NNN')
        if args.seed_database_run and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', args.seed_database_run):
            raise ValueError('seed-database-run must be a run ID within outputs')
        report = run_full(ROOT.resolve(), run, args)
        passed = report['camera_ready']
        write_json(run / 'status.json', {'stage': 'camera_full',
            'status': 'camera_passed' if passed else 'camera_rejected',
            'camera_ready': passed, 'inference_ready': False,
            'coverage_complete': report['coverage_complete'], 'partial_coverage': report['partial_coverage'],
            'accepted_union_count': report['accepted_union_count'], 'selected_frame_count': report['selected_frame_count']})
        return 0 if passed else 2
    except (Exception, KeyboardInterrupt) as exc:
        write_json(run / 'status.json', {'stage': 'camera_full', 'status': 'failed', 'reason': str(exc),
            'error_type': type(exc).__name__, 'camera_ready': False, 'inference_ready': False,
            'coverage_complete': False})
        print(f'full cameras failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
