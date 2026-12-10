#!/usr/bin/env python3
"""S06H_bridges: DA3 depth for bridge frames, the LingBot frames no accepted COLMAP group placed (.venv-inference).

Each bridge frame is undistorted with the root camera model and takes the LingBot pose carried through the nearest
placed frames. DA3-LARGE runs pose-conditioned in windows padded with placed neighbours (their refined S06H_place
poses), so the depth lands in the root world scale. A video whose frames were all placed writes an empty report and
never loads DA3. The runner holds the GPU lock and the RSS/GPU limits.
"""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))

from room_reconstruction.pipeline_layout import resolve_run_dir  # noqa: E402
from room_reconstruction.pipeline_state import workspace_path  # noqa: E402
from room_reconstruction.provenance import create_run_dir, load_yaml, sha256_file, write_json  # noqa: E402
from run_hybrid_place import load_config  # noqa: E402


def write_empty(out, plan):
    """Report of a video without bridge frames: nothing to depth, DA3 is never loaded."""
    report = dict(stage='hybrid_bridges', root=plan['root'], lingbot_to_root_scale=plan['scale'], bridges=0,
                  artifacts=[], windows=[])
    write_json(out / 'report.json', report)
    return report


def execute(out, config):
    started = time.monotonic()
    if Path(sys.prefix).resolve() != (ROOT / '.venv-inference').resolve():
        raise ValueError('Use isolated .venv-inference/bin/python')
    if 'torch' in sys.modules:
        raise ValueError('CUDA imported before resource gate')
    machine = load_yaml(workspace_path(ROOT, config['machine_config']))
    uuid = str(machine.get('compute', {}).get('gpu_selector', ''))
    if not uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        raise ValueError('Expose only the profile GPU UUID')
    import numpy as np
    from room_reconstruction.hybrid_bridges import distortion, lingbot_c2w, plan_bridges
    audit, trajectory = resolve_run_dir(ROOT, config['audit_run']), resolve_run_dir(ROOT, config['trajectory_run'])
    place = resolve_run_dir(ROOT, config['place_run'])
    depth_runs = {row['id']: resolve_run_dir(ROOT, row['depth_run']) for row in config['components']}
    predictions, manifest = trajectory / 'predictions.npz', audit / 'frame_manifest.json'
    rows = json.loads(manifest.read_text())['frames']
    with np.load(place / 'poses.npz') as poses:
        plan = plan_bridges(dict(poses), json.loads((place / 'report.json').read_text()), lingbot_c2w(predictions, rows),
                            rows, depth_runs)
    if not plan['bridges']:
        return write_empty(out, plan)
    (out / 'undistorted').mkdir()
    cameras = {row['id']: workspace_path(ROOT, Path(row['camera_component']) / 'undistorted/cameras.json').parents[1]
               for row in config['components']}
    # Root camera: distorted model from the component's cameras.json, undistorted K and size from undistorted/.
    import cv2
    component = cameras[plan['root']]
    distorted = json.loads((component / 'cameras.json').read_text())['frames'][0]
    target = json.loads((component / 'undistorted/cameras.json').read_text())
    K_dist, coefficients = distortion(distorted['camera_model'], distorted['camera_params'])
    K_undist = np.asarray(target['frames'][0]['K'], float); size = tuple(int(v) for v in target['frames'][0]['image_size'])
    maps = cv2.initUndistortRectifyMap(K_dist, coefficients, None, K_undist, size, cv2.CV_32FC1)
    images = {}
    for f in plan['bridges']:
        source = cv2.imread(str(audit / plan['rows'][f]['image_path']), cv2.IMREAD_COLOR)
        if source is None or (source.shape[1], source.shape[0]) != tuple(distorted['image_size']):
            raise ValueError('Bridge source image missing or not at the camera size: ' + f)
        path = out / 'undistorted' / f'{f}.jpg'
        if not cv2.imwrite(str(path), cv2.remap(source, *maps, cv2.INTER_LINEAR)):
            raise ValueError('Could not write undistorted bridge image: ' + f)
        images[f] = dict(path=path, K=K_undist)
    tables = {}
    for f in {p for _, placed in plan['windows'] for p in placed}:
        cid = plan['placed'][f]['component']
        if cid not in tables:
            meta = json.loads((cameras[cid] / 'undistorted/cameras.json').read_text())
            tables[cid] = (cameras[cid] / 'undistorted' / meta['image_root'], {r['frame_id']: r for r in meta['frames']})
        image_root, frames = tables[cid]
        images[f] = dict(path=image_root / frames[f]['image_name'], K=np.asarray(frames[f]['K'], float))
    poses = {f: plan['carried'][f]['c2w'] for f in plan['bridges']}
    poses.update({f: plan['placed'][f]['c2w'] for f in plan['placed']})
    # DA3 as in run_full_depth: resource guard, cached snapshot, vendored API, pose-conditioned windows.
    from room_reconstruction.depth_da3 import validate_snapshot
    from smoke_da3 import fresh_resource_guard
    from run_depth_pilot import check_budget
    resources = fresh_resource_guard(out, machine, 'resources.json')
    registry = load_yaml(ROOT / 'configs/models.yaml')
    cache = Path(machine['paths']['model_cache']); cache = cache if cache.is_absolute() else ROOT / cache
    checkpoint = validate_snapshot(cache, registry['models']['da3_large_legacy'])
    sys.path.insert(0, str(ROOT / 'vendor'))
    import torch
    from depth_anything_3 import api
    if torch.cuda.device_count() != 1 or os.environ['CUDA_VISIBLE_DEVICES'] != resources['selected_gpu']['uuid']:
        raise ValueError('Expose only the selected physical GPU UUID')
    torch.set_num_threads(4); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(min(1., 12 * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory), 0)
    model = api.DepthAnything3.from_pretrained(checkpoint['snapshot'], local_files_only=True, strict=True).eval().float().to('cuda:0')
    model.input_processor = partial(model.input_processor, num_workers=2)
    resolution = int(config['depth_resolution'])
    artifacts, windows = [], []
    for bridges, placed in plan['windows']:
        order = sorted(bridges + placed, key=lambda f: plan['times'][f])
        w2c = np.stack([np.linalg.inv(poses[f]) for f in order]).astype(np.float32)  # DA3 expects 4x4
        K = np.stack([images[f]['K'] for f in order]).astype(np.float32)
        with torch.inference_mode():
            prediction = model.inference([str(images[f]['path']) for f in order], extrinsics=w2c, intrinsics=K,
                                         align_to_input_ext_scale=True, process_res=resolution,
                                         process_res_method='upper_bound_resize', infer_gs=False, use_ray_pose=False,
                                         ref_view_strategy='first', export_dir=None)
        torch.cuda.synchronize(0)
        for li, f in enumerate(order):
            if f not in bridges:
                continue
            path = out / f'{f}.npz'
            with path.open('xb') as stream:
                np.savez_compressed(stream, depth=np.asarray(prediction.depth[li], np.float32),
                                    conf=np.asarray(prediction.conf[li], np.float32),
                                    K=np.asarray(prediction.intrinsics[li], np.float32),
                                    w2c=np.asarray(prediction.extrinsics[li], np.float32),
                                    processed_rgb=np.asarray(prediction.processed_images[li], np.uint8),
                                    carried_c2w=poses[f])
            depth = np.asarray(prediction.depth[li], float)
            artifacts.append(dict(frame_id=f, file=path.name, sha256=sha256_file(path), anchors=plan['carried'][f]['anchors'],
                                  group=plan['carried'][f].get('group'), timestamp_seconds=plan['times'][f],
                                  median_depth=float(np.median(depth[depth > 0]))))
        windows.append(dict(bridges=bridges, context=placed, memory=check_budget(torch)))
        del prediction; torch.cuda.empty_cache()
    report = dict(stage='hybrid_bridges', root=plan['root'], place_run=place.name,
                  poses_sha256=sha256_file(place / 'poses.npz'), predictions_sha256=sha256_file(predictions),
                  manifest_sha256=sha256_file(manifest), camera_model=distorted['camera_model'],
                  lingbot_to_root_scale=plan['scale'], process_res=resolution, bridges=len(plan['bridges']),
                  artifacts=artifacts, windows=windows, checkpoint=checkpoint, gpu_uuid=resources['selected_gpu']['uuid'],
                  **check_budget(torch), elapsed_seconds=round(time.monotonic() - started, 1))
    write_json(out / 'report.json', json.loads(json.dumps(report, default=float)))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--run-id', required=True)
    args = parser.parse_args(argv)
    try:
        run = create_run_dir(ROOT, args.run_id)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr); return 2
    try:
        report = execute(run, load_config(args.config))
        write_json(run / 'status.json', dict(stage='hybrid_bridges', status='complete', bridges=report['bridges']))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        write_json(run / 'status.json', dict(stage='hybrid_bridges', status='failed', reason=str(exc),
                                             error_type=type(exc).__name__))
        print(str(exc), file=sys.stderr); return 2


if __name__ == '__main__':
    raise SystemExit(main())
