#!/usr/bin/env python3
"""LingBot scaffold Phase 3: DA3 depth for bridge frames (LingBot frames no accepted COLMAP component placed).

Each bridge frame is undistorted with the root camera model and takes the LingBot pose carried through the nearest
placed frame. DA3-LARGE runs pose-conditioned in windows padded with placed neighbours (their refined Phase 2 poses),
so the depth lands in the root world scale. Writes
outputs/experiments/lingbot-scaffold/JOB/bridge-NNN/{<frame_id>.npz,undistorted/,report.json}.
Run on the server with .venv-inference/bin/python.
"""
import argparse
from functools import partial
import bisect
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))

WINDOW = 16  # run_full_depth window_size_max


def bridge_pose(lingbot_c2w_bridge, lingbot_c2w_anchor, refined_c2w_anchor, scale):
    """Carry the LingBot motion anchor -> bridge onto the anchor's refined pose; `scale` = root units per LingBot unit."""
    relative = np.linalg.inv(np.asarray(lingbot_c2w_anchor, float)) @ np.asarray(lingbot_c2w_bridge, float)
    relative[:3, 3] *= scale
    return np.asarray(refined_c2w_anchor, float) @ relative


def _rotation_log(R):
    """Axis-angle vector of a rotation matrix (NumPy only; the laptop venv has no SciPy)."""
    angle = float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if angle < 1e-12:
        return np.zeros(3)
    if np.pi - angle < 1e-6:  # R = 2kk' - I: the axis is the dominant column of (R + I) / 2
        A = (R + np.eye(3)) / 2; k = A[:, int(np.argmax(np.diag(A)))]
        return angle * k / np.linalg.norm(k)
    return angle * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(angle))


def _rotation_exp(v):
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def blend_bridge_pose(lingbot_c2w, t, previous, following, scale):
    """Bridge pose carried from the placed anchors before and after it in time ((time, LingBot c2w, refined c2w) or
    None), with the two carried poses' disagreement spread by time: a run of bridges between two placed groups then
    moves smoothly from one to the other instead of jumping where the nearest anchor switches."""
    sides = [s for s in (previous, following) if s is not None]
    carried = [bridge_pose(lingbot_c2w, lingbot, refined, scale) for _, lingbot, refined in sides]
    if len(carried) == 1:
        return carried[0]
    ta, tb = previous[0], following[0]
    w = 0.0 if tb <= ta else float(np.clip((t - ta) / (tb - ta), 0, 1))
    A, B = carried
    pose = np.eye(4)
    pose[:3, :3] = A[:3, :3] @ _rotation_exp(w * _rotation_log(A[:3, :3].T @ B[:3, :3]))
    pose[:3, 3] = (1 - w) * A[:3, 3] + w * B[:3, 3]
    return pose


def rigid_group_poses(colmap_w2c, target_c2w):
    """Root-world c2w for every frame of a demoted COLMAP group, moved as one rigid body: a trimmed Sim3 from the
    group's own camera centres to the target centres of its frames (placed pose where placed, else the carried pose)
    keeps the group's COLMAP shape, and LingBot jumps fall out as outliers (lantai3_part2: per-frame carrying scattered
    each group's depth). Needs 3 frames with a target and a well-conditioned fit (a straight walk is collinear, the
    reason Phase 2 rejected such a group); returns {} otherwise."""
    from room_reconstruction.scaffold import transform_frame, trimmed_similarity
    from scaffold_place_refine import centre
    shared = [f for f in colmap_w2c if f in target_c2w]
    if len(shared) < 3:
        return {}
    try:
        S, _, _ = trimmed_similarity(np.array([centre(colmap_w2c[f]) for f in shared]),
                                     np.array([np.asarray(target_c2w[f], float)[:3, 3] for f in shared]))
    except ValueError:
        return {}
    return {f: np.linalg.inv(transform_frame(E, S)[0]) for f, E in colmap_w2c.items()}


def bridge_windows(bridge_times, placed_times, size=WINDOW):
    """Group bridges closer than 3 x the median frame interval, split groups above size // 2, pad with the nearest
    placed frames in time. Returns (bridge indices, placed indices), each sorted by time."""
    bridge_times, placed_times = np.asarray(bridge_times, float), np.asarray(placed_times, float)
    if not len(bridge_times):
        return []
    order = np.argsort(bridge_times)
    gap = 3 * float(np.median(np.diff(np.sort(np.r_[bridge_times, placed_times]))))
    groups, current = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if bridge_times[b] - bridge_times[a] <= gap:
            current.append(b)
        else:
            groups.append(current); current = [b]
    groups.append(current)
    windows = []
    for group in groups:
        for part in np.array_split(group, int(np.ceil(len(group) / (size // 2)))):
            distance = np.min(np.abs(placed_times[:, None] - bridge_times[part][None]), axis=1)
            nearest = np.argsort(distance, kind='stable')[:size - len(part)]
            windows.append((sorted(part.tolist(), key=lambda i: bridge_times[i]),
                            sorted(nearest.tolist(), key=lambda i: placed_times[i])))
    return windows


def distortion(model, params):
    """(K of the distorted camera, OpenCV coefficients [k1, k2, p1, p2]) for a COLMAP camera model."""
    p = [float(x) for x in params]
    layouts = {'PINHOLE': lambda: (p[0], p[1], p[2], p[3], []), 'SIMPLE_PINHOLE': lambda: (p[0], p[0], p[1], p[2], []),
               'SIMPLE_RADIAL': lambda: (p[0], p[0], p[1], p[2], p[3:4]),
               'RADIAL': lambda: (p[0], p[0], p[1], p[2], p[3:5]), 'OPENCV': lambda: (p[0], p[1], p[2], p[3], p[4:8])}
    if model not in layouts:
        raise ValueError('Unsupported camera model: ' + str(model))
    fx, fy, cx, cy, coefficients = layouts[model]()
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.r_[coefficients, np.zeros(4 - len(coefficients))]


def bridge_frames(lingbot, placed, times):
    """LingBot frames that no accepted component placed, by time: frames COLMAP missed and frames only a rejected
    component holds (their own depth lives in a world that did not fit, so they are re-depthed like any gap)."""
    return sorted((f for f in lingbot if f not in placed), key=lambda f: times[f])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def next_run_dir(base, prefix):
    base.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name.split('-')[1]) for p in base.glob(prefix + '-[0-9][0-9][0-9]')]
    run = base / f'{prefix}-{max(numbers, default=0) + 1:03d}'
    run.mkdir(exist_ok=False)
    return run


def plan_bridges(job, phase2, predictions, manifest):
    """Bridge frames, their carried poses and the windows, from Phase 2 poses and the LingBot predictions."""
    from room_reconstruction.scaffold import trimmed_similarity
    from scaffold_place_refine import centre
    poses = np.load(phase2 / 'poses.npz')
    report = json.loads((phase2 / 'report.json').read_text())
    root = report['placement']['root']
    rows = json.loads(Path(manifest).read_text()); rows = rows['frames'] if isinstance(rows, dict) else rows
    by_name = {Path(r['image_path']).name: r for r in rows if r.get('image_path')}
    data = np.load(predictions, allow_pickle=True)
    lingbot = {}
    for name, E in zip(data['names'], data['extrinsic_w2c']):
        full = np.eye(4); full[:3] = np.asarray(E, float)[:3]
        lingbot[by_name[str(name)]['frame_id']] = np.linalg.inv(full)
    times = {r['frame_id']: float(r['timestamp_seconds']) for r in rows}
    ids, components = [str(x) for x in poses['frame_ids']], [str(x) for x in poses['component']]
    placed = {}
    for k, (fid, cid) in enumerate(zip(ids, components)):
        if fid not in placed or cid == root:
            full = np.eye(4); full[:3] = poses['w2c_refined'][k][:3]
            placed[fid] = dict(component=cid, c2w=np.linalg.inv(full), row=k)
    bridges = bridge_frames(lingbot, placed, times)
    shared = [f for f in placed if f in lingbot and placed[f]['component'] == root]
    S, _, _ = trimmed_similarity(np.array([centre(np.linalg.inv(placed[f]['c2w'])) for f in shared]),
                                 np.array([lingbot[f][:3, 3] for f in shared]))
    scale = 1 / float(np.cbrt(np.linalg.det(S[:3, :3])))
    placed_ids = sorted(placed, key=lambda f: times[f])
    placed_times = [times[p] for p in placed_ids]
    carried = {}
    for f in bridges:
        k = bisect.bisect_right(placed_times, times[f])
        anchors = [placed_ids[k - 1] if k > 0 else None, placed_ids[k] if k < len(placed_ids) else None]
        sides = [None if a is None else (times[a], lingbot[a], placed[a]['c2w']) for a in anchors]
        carried[f] = dict(anchors=anchors, c2w=blend_bridge_pose(lingbot[f], times[f], *sides, scale))
    # Demoted groups keep their COLMAP shape: their frames move as one rigid body (largest group first claims a frame).
    cameras = group_cameras(job, sorted(report['placement'].get('rejected', {})))
    for cid in sorted(cameras, key=lambda c: (-len(cameras[c]), c)):
        target = {f: placed[f]['c2w'] if f in placed else carried[f]['c2w'] for f in cameras[cid] if f in placed or f in carried}
        for f, pose in rigid_group_poses(cameras[cid], target).items():
            if f in carried and 'group' not in carried[f]:
                carried[f].update(c2w=pose, group=cid)
    windows = bridge_windows([times[f] for f in bridges], [times[f] for f in placed_ids])
    return dict(root=root, bridges=bridges, placed=placed, placed_ids=placed_ids, carried=carried, times=times,
                rows={r['frame_id']: r for r in rows}, scale=scale, similarity=S, lingbot=lingbot,
                windows=[([bridges[i] for i in b], [placed_ids[i] for i in p]) for b, p in windows])


def group_cameras(job, cids):
    """{cid: {frame_id: w2c (3x4) in the component's own COLMAP world}} from each component's passed S05 depth run."""
    from room_reconstruction.pipeline_layout import job_dir, resolve_run_dir
    stages = json.loads((job_dir(ROOT, job) / 'stages.json').read_text())
    cameras = {}
    for cid in cids:
        passed = [row for row in stages.get('S05_depth_' + cid, []) if row['status'] == 'passed']
        if passed:
            run = resolve_run_dir(ROOT, passed[-1]['run_id'])
            cameras[cid] = {}
            for a in json.loads((run / 'report.json').read_text())['artifacts']:
                with np.load(run / a['file']) as z:
                    cameras[cid][a['frame_id']] = np.asarray(z['w2c'], float)[:3]
    return cameras


def camera_component(job, cid):
    from room_reconstruction.pipeline_layout import job_dir, resolve_run_dir
    stages = json.loads((job_dir(ROOT, job) / 'stages.json').read_text())
    run = resolve_run_dir(ROOT, [a for a in stages['S05_depth_' + cid] if a['status'] == 'passed'][-1]['run_id'])
    return ROOT / json.loads((run / 'report.json').read_text())['camera_component']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--phase2', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    args = parser.parse_args(argv)
    started = time.monotonic()
    from room_reconstruction.resources import start_host_memory_watchdog
    start_host_memory_watchdog()  # outside the pipeline runner: same host RAM guard
    from room_reconstruction.pipeline_layout import job_dir, resolve_run_dir
    from room_reconstruction.provenance import load_yaml
    if Path(sys.prefix).resolve() != (ROOT / '.venv-inference').resolve():
        raise ValueError('Use isolated .venv-inference/bin/python')
    if 'torch' in sys.modules:
        raise ValueError('CUDA imported before resource gate')
    directory = job_dir(ROOT, args.job); job = json.loads((directory / 'job.json').read_text())
    config = load_yaml(ROOT / job['machine_config'])
    uuid = str(config.get('compute', {}).get('gpu_selector', ''))
    if not uuid.startswith('GPU-'):
        raise ValueError('Machine profile needs an explicit GPU UUID selector')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '4'
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    phase2, predictions, manifest = ROOT / args.phase2, ROOT / args.predictions, ROOT / args.manifest
    plan = plan_bridges(args.job, phase2, predictions, manifest)
    out = next_run_dir(ROOT / 'outputs/experiments/lingbot-scaffold' / args.job, 'bridge')
    (out / 'undistorted').mkdir()
    # Root camera: distorted model from the component's cameras.json, undistorted K and size from undistorted/.
    import cv2
    component = camera_component(args.job, plan['root'])
    distorted = json.loads((component / 'cameras.json').read_text())['frames'][0]
    target = json.loads((component / 'undistorted/cameras.json').read_text())
    K_dist, coefficients = distortion(distorted['camera_model'], distorted['camera_params'])
    K_undist = np.asarray(target['frames'][0]['K'], float); size = tuple(int(v) for v in target['frames'][0]['image_size'])
    maps = cv2.initUndistortRectifyMap(K_dist, coefficients, None, K_undist, size, cv2.CV_32FC1)
    audit = manifest.parent  # the S02 run that owns the manifest (a job may reuse another job's audit)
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
            comp = camera_component(args.job, cid)
            meta = json.loads((comp / 'undistorted/cameras.json').read_text())
            tables[cid] = (comp / 'undistorted' / meta['image_root'], {r['frame_id']: r for r in meta['frames']})
        image_root, frames = tables[cid]
        images[f] = dict(path=image_root / frames[f]['image_name'], K=np.asarray(frames[f]['K'], float))
    poses = {f: plan['carried'][f]['c2w'] for f in plan['bridges']}
    poses.update({f: plan['placed'][f]['c2w'] for f in plan['placed']})
    # DA3 as in run_full_depth: resource guard, cached snapshot, vendored API, pose-conditioned windows.
    from room_reconstruction.depth_da3 import validate_snapshot
    from smoke_da3 import fresh_resource_guard
    from run_depth_pilot import check_budget
    from room_reconstruction.pipeline_state import FileLock
    lock = FileLock(ROOT / 'outputs/.locks' / f'{uuid}.lock'); lock.__enter__()  # released at process exit
    resources = fresh_resource_guard(out, config, 'resources.json')
    registry = load_yaml(ROOT / 'configs/models.yaml')
    cache = Path(config['paths']['model_cache']); cache = cache if cache.is_absolute() else ROOT / cache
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
    resolution = int(job.get('processing', {}).get('depth_resolution', 504))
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
            artifacts.append(dict(frame_id=f, file=path.name, sha256=sha256(path), anchors=plan['carried'][f]['anchors'], group=plan['carried'][f].get('group'),
                                  timestamp_seconds=plan['times'][f], median_depth=float(np.median(depth[depth > 0]))))
        windows.append(dict(bridges=bridges, context=placed, memory=check_budget(torch)))
        del prediction; torch.cuda.empty_cache()
    report = dict(stage='scaffold_bridge_depth', job=args.job, root=plan['root'], phase2=str(args.phase2),
                  poses_sha256=sha256(phase2 / 'poses.npz'), predictions=str(args.predictions),
                  predictions_sha256=sha256(predictions), manifest=str(args.manifest), manifest_sha256=sha256(manifest),
                  camera_model=distorted['camera_model'], lingbot_to_root_scale=plan['scale'], process_res=resolution,
                  bridges=len(plan['bridges']), artifacts=artifacts, windows=windows, checkpoint=checkpoint,
                  gpu_uuid=resources['selected_gpu']['uuid'], **check_budget(torch),
                  elapsed_seconds=round(time.monotonic() - started, 1))
    (out / 'report.json').write_text(json.dumps(report, indent=1, default=float))
    print(out.relative_to(ROOT))


if __name__ == '__main__':
    main()
