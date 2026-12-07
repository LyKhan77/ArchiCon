#!/usr/bin/env python3
"""LingBot-Map V1 pilot on an existing job's keyframes. Experiment only; not a pipeline stage.

infer (server .venv-lingbot, authorised GPU): poses, intrinsics, depth and points -> predictions.npz.
map (CPU): top-down colour map with the same raster as S07, for side-by-side review.
Outputs are written to a new folder and never overwrite earlier results.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
CHECKPOINT = dict(repo='robbyant/lingbot-map', file='lingbot-map-long.pt',
                  revision='e8984048a940fbdfa19909f8cc0c0ad834c1ee5a', size_bytes=4632303465)
# Longest keyframe interval the OOM loop goes to. Measured on lantai2 (381 frames): 16 fits in 10 GiB and places as well
# as 8. A smaller KV window instead cut junction agreement from 73% to 7-35%, so the window stays at 64.
MAX_INTERVAL = 16


def workspace(name, *, exists=True):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or path.exists() != exists:
        raise ValueError(('Missing ' if exists else 'Refusing to overwrite ') + name)
    return path


def memory_fraction(budget_gib, total_bytes):
    """Share of the device the PyTorch allocator may reserve: the GPU budget, never more than the whole device."""
    return min(1.0, budget_gib * 1024 ** 3 / total_bytes)


def next_interval(keyframe_interval):
    """Keyframe interval after a CUDA OOM (upstream memory lever: fewer frames in the KV cache), or None when none is left."""
    return keyframe_interval * 2 if keyframe_interval < MAX_INTERVAL else None


def infer(args):
    import numpy as np
    from room_reconstruction.resources import start_host_memory_watchdog
    start_host_memory_watchdog()
    if not args.gpu.startswith('GPU-'):
        raise ValueError('GPU UUID required')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    frames, out = workspace(args.frames), workspace(args.output, exists=False)
    lock = ROOT / 'outputs/.locks' / f'{args.gpu}.lock'; lock.parent.mkdir(parents=True, exist_ok=True)
    stream = lock.open('a+')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('GPU busy: ' + str(lock))
    import torch
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, str(ROOT / 'vendor/lingbot-map'))
    import demo
    checkpoint = hf_hub_download(CHECKPOINT['repo'], CHECKPOINT['file'], revision=CHECKPOINT['revision'], local_files_only=True)
    if os.path.getsize(checkpoint) != CHECKPOINT['size_bytes']:
        raise ValueError('Checkpoint size differs from the pinned revision')
    out.mkdir(parents=True)
    from PIL import Image
    first = sorted(p for p in frames.iterdir() if p.suffix.lower() in ('.jpg', '.png'))[0]
    width, height = Image.open(first).size
    # Upstream 'crop' keeps width and centre-crops height, so portrait frames lose their top and bottom.
    # Rotating portrait frames uses the whole picture; outputs are rotated back below.
    # Measured on lantai3-pt1-loop2: rotated portrait input makes depth 3-5x less consistent between frames.
    rotated = height > width and args.preprocess == 'rotate'
    if args.preprocess == 'upright' and height > width:
        # Whole upright frame, longer side 518 and both sides multiples of the 14-pixel patch.
        import torch
        paths = sorted(str(p) for p in frames.iterdir() if p.suffix.lower() in ('.jpg', '.png'))
        size = (max(14, round(518 * width / height / 14) * 14), 518)
        images = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert('RGB').resize(size, Image.Resampling.BICUBIC)))
                              .permute(2, 0, 1).float() / 255 for p in paths])
    else:
        images, paths, _ = demo.load_images(image_folder=str(frames), rotate_clockwise_90=rotated)
    count = images.shape[0]
    # Upstream demo rule: every frame is a keyframe up to the 320-frame RoPE range, then a stride.
    # On OOM the interval doubles (upstream memory lever); every frame still gets a prediction.
    keyframe_interval = args.keyframe_interval or (1 if count <= 320 else (count + 319) // 320)
    attempts = []
    device = torch.device('cuda')
    # Budget guard, as in smoke_da3: allocations past the budget raise OOM, handled by the keyframe loop below.
    torch.cuda.set_per_process_memory_fraction(memory_fraction(args.budget_gib, torch.cuda.get_device_properties(0).total_memory), 0)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    def build(use_sdpa):
        options = argparse.Namespace(mode='streaming', image_size=518, patch_size=14, enable_3d_rope=True, max_frame_num=1024,
                                     kv_cache_sliding_window=64, num_scale_frames=8, use_sdpa=use_sdpa,
                                     camera_num_iterations=4, model_path=checkpoint)
        built = demo.load_model(options, device)
        built.aggregator = built.aggregator.to(dtype=dtype)
        return built
    # FlashInfer (upstream default, paged KV cache) when it works on this GPU; otherwise PyTorch SDPA.
    attention = 'flashinfer'
    try:
        if args.attention == 'sdpa':
            raise RuntimeError('SDPA requested')
        import flashinfer  # noqa: F401
        model = build(False)
    except Exception as exc:
        attempts.append(dict(attention='flashinfer', result='unavailable', reason=str(exc)[:300]))
        attention = 'sdpa'; model = build(True)
    while True:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); start = time.monotonic()
        try:
            # Images stay on CPU; the model moves one frame at a time.
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=dtype):
                predictions = model.inference_streaming(images, num_scale_frames=8, keyframe_interval=keyframe_interval,
                                                        output_device=torch.device('cpu'))
            break
        except torch.OutOfMemoryError:
            attempts.append(dict(attention=attention, keyframe_interval=keyframe_interval, result='cuda_oom',
                                 gpu_peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 1024**3, 2)))
            predictions = None; model.clean_kv_cache()
            if next_interval(keyframe_interval) is None:
                (out / 'report.json').write_text(json.dumps(dict(stage='lingbot_pilot_infer', status='failed', attempts=attempts), indent=2) + '\n')
                raise
            keyframe_interval = next_interval(keyframe_interval)
        except Exception as exc:
            if attention != 'flashinfer':
                raise
            attempts.append(dict(attention='flashinfer', result='failed', reason=str(exc)[:300]))
            del model; torch.cuda.empty_cache(); attention = 'sdpa'; model = build(True)
    seconds = time.monotonic() - start
    peak = torch.cuda.max_memory_reserved() / 1024**3
    predictions, images_cpu = demo.postprocess(predictions, predictions['images'])
    images_cpu = images_cpu.reshape(-1, *images_cpu.shape[-3:])  # drop the single-sequence batch axis
    rgb = (images_cpu.permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).astype(np.uint8)
    # Save every array the model returned; the map step unprojects depth when world points are absent.
    arrays = dict(images=rgb, extrinsic_w2c=predictions['extrinsic'].float().numpy(), intrinsic=predictions['intrinsic'].float().numpy())
    for key in ('depth', 'depth_conf', 'world_points', 'world_points_conf'):
        if key in predictions:
            arrays[key] = predictions[key].half().numpy()
    if rotated:
        arrays = unrotate(arrays)
    arrays['names'] = np.array([Path(p).name for p in paths])
    np.savez(out / 'predictions.npz', **arrays)
    report = dict(stage='lingbot_pilot_infer', checkpoint=CHECKPOINT, frames=args.frames, frame_count=count,
                  image_size=list(rgb.shape[1:3]), mode='streaming', keyframe_interval=keyframe_interval, oom_attempts=attempts, dtype=str(dtype),
                  attention=attention, preprocess=args.preprocess, rotated_clockwise_90=rotated, source_size=[width, height], inference_seconds=round(seconds, 1), gpu_peak_reserved_gib=round(peak, 2),
                  gpu_budget_gib=args.budget_gib, within_budget=peak <= args.budget_gib,
                  scale='arbitrary (not metric)', intrinsics='predicted', saved=sorted(arrays))
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


def unrotate(arrays):
    """Undo a 90° clockwise input rotation: images, maps, intrinsics and W2C back to the original orientation.

    Rotated pixel (u', v') = (H-1-v, u); rotated camera axes x' = -y, y' = x, z' = z.
    """
    import numpy as np
    out = {}
    for key, value in arrays.items():
        if key in ('images', 'depth', 'depth_conf', 'world_points', 'world_points_conf'):
            out[key] = np.ascontiguousarray(np.rot90(value, k=1, axes=(1, 2)))
    width_rotated = arrays['images'].shape[2]
    K = np.asarray(arrays['intrinsic'], np.float32); original = np.zeros_like(K)
    original[:, 0, 0], original[:, 1, 1] = K[:, 1, 1], K[:, 0, 0]
    original[:, 0, 2], original[:, 1, 2] = K[:, 1, 2], width_rotated - 1 - K[:, 0, 2]
    original[:, 2, 2] = 1
    out['intrinsic'] = original
    to_original = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], np.float32)
    out['extrinsic_w2c'] = to_original @ np.asarray(arrays['extrinsic_w2c'], np.float32)
    return out


def horizontal_frame(c2w, points):
    """Up from the mean camera 'down' axis (OpenCV y-down); X along the main horizontal spread; right-handed."""
    import numpy as np
    down = np.asarray(c2w)[:, :3, 1].mean(0)
    up = -down / np.linalg.norm(down)
    flat = points - np.outer(points @ up, up)
    flat = flat - flat.mean(0)
    _, vectors = np.linalg.eigh(flat.T @ flat)
    x = vectors[:, -1] - (vectors[:, -1] @ up) * up; x /= np.linalg.norm(x)
    return np.stack([x, up, np.cross(x, up)])


def unproject(depth, intrinsic, w2c):
    """World points [N,H,W,3] from per-frame depth [N,H,W(,1)], pinhole K [N,3,3] and W2C [N,3,4]."""
    import numpy as np
    depth = np.asarray(depth, np.float32).reshape(len(depth), *np.shape(depth)[1:3])
    _, height, width = depth.shape
    v, u = np.mgrid[:height, :width].astype(np.float32)
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(np.asarray(intrinsic, np.float32)).transpose(0, 2, 1)[:, None]
    camera = rays * depth[..., None]
    rotation, translation = np.asarray(w2c, np.float32)[:, :3, :3], np.asarray(w2c, np.float32)[:, :3, 3]
    return (camera - translation[:, None, None]) @ rotation[:, None]


def floor_height(heights, camera_heights):
    """Most populated height bin below the cameras, as in the S07 floor estimate."""
    import numpy as np
    camera = float(np.median(camera_heights)); span = float(np.ptp(heights))
    below = heights[heights < camera - .03 * span]
    if not len(below):
        raise ValueError('No geometry below the cameras')
    width = max(span / 100, 1e-6)
    counts, edges = np.histogram(below, bins=np.arange(below.min() - width, below.max() + 2 * width, width))
    peak = int(counts.argmax())
    return float(below[(below >= edges[peak]) & (below < edges[peak + 1])].mean())


def points_glb(positions, colors):
    """Minimal glTF 2.0 binary with one POINTS primitive (POSITION float32, COLOR_0 normalized RGBA8)."""
    import struct
    import numpy as np
    positions = np.ascontiguousarray(positions, np.float32)
    rgba = np.ascontiguousarray(np.c_[colors, np.full(len(colors), 255)], np.uint8)
    blob = positions.tobytes() + rgba.tobytes()
    gltf = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
                meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, COLOR_0=1), mode=0)])],
                buffers=[dict(byteLength=len(blob))],
                bufferViews=[dict(buffer=0, byteOffset=0, byteLength=positions.nbytes),
                             dict(buffer=0, byteOffset=positions.nbytes, byteLength=rgba.nbytes)],
                accessors=[dict(bufferView=0, componentType=5126, count=len(positions), type='VEC3',
                                min=positions.min(0).tolist(), max=positions.max(0).tolist()),
                           dict(bufferView=1, componentType=5121, normalized=True, count=len(rgba), type='VEC4')])
    text = json.dumps(gltf, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4); blob += b'\0' * (-len(blob) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    return (struct.pack('<4sII', b'glTF', 2, total) + struct.pack('<I4s', len(text), b'JSON') + text
            + struct.pack('<I4s', len(blob), b'BIN\0') + blob)


def voxel_sample(points, colors, voxel, limit):
    """One point per voxel; a seeded random subset when still above the limit."""
    import numpy as np
    keys = np.floor((points - points.min(0)) / voxel).astype(np.int64)
    keys = (keys[:, 0] * (keys[:, 1].max() + 1) + keys[:, 1]) * (keys[:, 2].max() + 1) + keys[:, 2]
    _, first = np.unique(keys, return_index=True)
    if len(first) > limit:
        first = np.sort(np.random.default_rng(0).choice(first, limit, replace=False))
    return points[first], colors[first]


def tour_files(out, model_file, bounds3, basis, c2w, data, manifest, floor, map_plan, name, source, limitations, stats):
    """tour-data.json in viewer axes (X, Y up, Z) for web/build.mjs; model_file is already written in `out`."""
    import numpy as np
    frames = {Path(f['image_path']).name: f for f in json.loads(Path(manifest).read_text())['frames']}
    axes = np.eye(4); axes[:3, :3] = basis
    height = data['images'].shape[1]
    cameras, path = [], []
    for i, frame_name in enumerate(data['names']):
        frame = frames[str(frame_name)]
        pose = axes @ c2w[i] @ np.diag([1, -1, -1, 1])
        fov = float(np.degrees(2 * np.arctan(height / (2 * float(data['intrinsic'][i][1][1])))))
        cameras.append(dict(frame_id=frame['frame_id'], time=float(frame['timestamp_seconds']), matrix=pose.tolist(),
                            position=pose[:3, 3].tolist(), vertical_fov_degrees=fov))
    cameras.sort(key=lambda camera: camera['time'])
    for i, camera in enumerate(cameras):
        path.append(dict(point=[camera['position'][0], camera['position'][2]], time=camera['time'], index=i,
                         break_before=i == 0 or camera['time'] - cameras[i - 1]['time'] > 2))
    component = dict(id='lingbot', name=name, mesh_file=model_file, bounds=[list(map(float, b)) for b in bounds3],
                     floor_y=floor, ceiling_y=float(bounds3[1][1]), cameras=cameras,
                     floorplan=dict(map_plan, segments=[], path=path), meters_per_unit=None, stats=dict(stats, viewpoints=len(cameras)))
    tour = dict(schema_version=1, title='Pilot LingBot-Map · lantai3-pt1-loop2', source=source, components=[component],
                coverage={}, limitations=limitations)
    (out / 'tour-data.json').write_text(json.dumps(tour) + '\n')


def topdown_plan(out, display, colors, cameras, floor, cut):
    """Write lingbot-topdown(-path).png with the S07 raster; return the floorplan fields for the tour."""
    import cv2
    import numpy as np
    from room_reconstruction.floorplan import topdown_raster
    below = display[:, 1] < cut
    geometry_lo, geometry_hi = np.percentile(display[below][:, [0, 2]], [.5, 99.5], axis=0)
    lo = np.minimum(geometry_lo, cameras[:, [0, 2]].min(0)); hi = np.maximum(geometry_hi, cameras[:, [0, 2]].max(0))
    factor = 1280 / float(np.max(hi - lo)); pad = 48
    size = (np.ceil((hi - lo) * factor).astype(int) + 2 * pad + 1).tolist()
    image = topdown_raster(display, colors, cut, lo, factor, pad, size)
    cv2.imwrite(str(out / 'lingbot-topdown.png'), cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA))
    trail = np.rint((cameras[:, [0, 2]] - lo) * factor + pad).astype(np.int32)
    cv2.polylines(image, [trail.reshape(-1, 1, 2)], False, (15, 98, 254, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / 'lingbot-topdown-path.png'), cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA))
    return dict(bounds=[geometry_lo.tolist(), geometry_hi.tolist()], topdown_file='lingbot-topdown.png', topdown_cut_y=cut,
                image_bounds=[(lo - pad / factor).tolist(), (lo + (np.array(size) - 1 - pad) / factor).tolist()]), size


def load_predictions(path):
    import numpy as np
    data = dict(np.load(path))
    w2c = np.tile(np.eye(4), (len(data['extrinsic_w2c']), 1, 1)); w2c[:, :3, :4] = data['extrinsic_w2c']
    return data, np.linalg.inv(w2c)


def fuse(args):
    """TSDF mesh from LingBot depth with the baseline S06 filters, integrated on the GPU (server .venv-geometry)."""
    from room_reconstruction.pipeline_state import FileLock
    from room_reconstruction.resources import start_host_memory_watchdog
    start_host_memory_watchdog()
    if not args.gpu.startswith('GPU-'):
        raise ValueError('GPU UUID required')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu  # before Open3D loads
    import numpy as np
    import open3d as o3d
    import trimesh
    from room_reconstruction.filtering import spatial_masks
    from room_reconstruction.full_surface import scene_parameters
    from room_reconstruction.meshing import integrate_mesh_gpu
    from room_reconstruction.mesh_audit import double_sided_glb
    data, c2w = load_predictions(workspace(args.predictions))
    out = workspace(args.output, exists=False)
    depth = data['depth'].astype(np.float32).reshape(data['depth'].shape[:3])
    conf = data['depth_conf'].astype(np.float32)
    nothing = np.zeros(depth.shape[1:], bool)
    # S06 defaults: drop the lowest 2% confidence and depth discontinuities above 8% of the nearer depth.
    masks = [spatial_masks(depth[i], conf[i], nothing, args.confidence_quantile, .08)['base'] for i in range(len(depth))]
    parameters = scene_parameters((depth[i][masks[i]] for i in range(len(depth))), args.voxel_divisor, 8)
    frames = ((dict(depth=depth[i], processed_rgb=data['images'][i], K=data['intrinsic'][i], w2c=data['extrinsic_w2c'][i]),
               masks[i]) for i in range(len(depth)))
    # GPU VoxelBlockGrid, not the CPU volume: a noisy CPU volume over 654 frames exhausted the shared server's RAM.
    with FileLock(ROOT / 'outputs/.locks' / f'{args.gpu}.lock'):
        mesh = integrate_mesh_gpu(frames, parameters['voxel_length'], parameters['sdf_trunc'], parameters['depth_trunc'], device='CUDA:0')
    vertices = np.asarray(mesh.vertices); colors = np.rint(np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
    basis = horizontal_frame(c2w, vertices)
    display = vertices @ basis.T
    cameras = c2w[:, :3, 3] @ basis.T
    floor = floor_height(display[:, 1], cameras[:, 1])
    cut = floor + 1.55 * (float(np.median(cameras[:, 1])) - floor)
    out.mkdir(parents=True)
    plan, size = topdown_plan(out, display, colors, cameras, floor, cut)
    mesh.vertices = o3d.utility.Vector3dVector(display)
    full = trimesh.Trimesh(vertices=display, faces=np.asarray(mesh.triangles), vertex_colors=colors, process=False)
    full.export(out / 'lingbot-mesh.glb')
    # Same lighter viewer mesh as S07: vertex clustering at 1/450 of the largest extent.
    span = float(np.max(display.max(0) - display.min(0)))
    reduced = mesh.simplify_vertex_clustering(span / 450, o3d.geometry.SimplificationContraction.Average)
    reduced.remove_degenerate_triangles(); reduced.remove_duplicated_triangles(); reduced.remove_unreferenced_vertices()
    viewer = trimesh.Trimesh(vertices=np.asarray(reduced.vertices), faces=np.asarray(reduced.triangles),
                             vertex_colors=np.rint(np.asarray(reduced.vertex_colors) * 255).astype(np.uint8), process=False)
    (out / 'lingbot-viewer.glb').write_bytes(double_sided_glb(viewer.export(file_type='glb')))
    bounds3 = np.percentile(display, [.5, 99.5], axis=0)
    stats = dict(full_vertices=len(display), full_triangles=len(full.faces), viewer_vertices=len(viewer.vertices),
                 viewer_triangles=len(viewer.faces))
    tour_files(out, 'lingbot-viewer.glb', bounds3, basis, c2w, data, workspace(args.manifest), floor, plan,
               f'{args.label} · mesh TSDF', f'{args.label} pilot, mesh TSDF ArchiCon',
               ['Pilot eksperimen: pose dan depth LingBot-Map, digabung dengan TSDF CPU ArchiCon (filter S06, tanpa deteksi orang).',
                'Skala relatif LingBot; arah atas dari rata-rata sumbu kamera.', 'Mesh viewer diringankan; mesh penuh: lingbot-mesh.glb.'],
               stats)
    report = dict(stage='lingbot_pilot_fuse', predictions=args.predictions, tsdf={k: v for k, v in parameters.items() if k != 'units'},
                  confidence_quantile=args.confidence_quantile, edge_relative=.08, people_masks=False, floor=floor, cut=cut,
                  map_size=size, **stats)
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


def make_map(args):
    import numpy as np
    from room_reconstruction.resources import start_host_memory_watchdog
    start_host_memory_watchdog()
    data, c2w = load_predictions(workspace(args.predictions))
    out = workspace(args.output, exists=False)
    step = args.pixel_stride
    if 'world_points' in data:
        points = data['world_points'][:, ::step, ::step].astype(np.float32)
        conf = data['world_points_conf'][:, ::step, ::step].astype(np.float32)
    else:
        # Point head absent: unproject depth at full resolution, then subsample (keeps K valid).
        points = unproject(data['depth'], data['intrinsic'], data['extrinsic_w2c'])[:, ::step, ::step]
        conf = data['depth_conf'][:, ::step, ::step].astype(np.float32)
    points, conf = points.reshape(-1, 3), conf.reshape(-1)
    colors = data['images'][:, ::step, ::step].reshape(-1, 3)
    # Upstream demo default visualisation threshold; the model's own confidence scale.
    keep = np.isfinite(points).all(1) & (conf > args.conf_threshold)
    points, colors = points[keep], colors[keep]
    basis = horizontal_frame(c2w, points)
    display = points @ basis.T
    cameras = c2w[:, :3, 3] @ basis.T
    floor = floor_height(display[:, 1], cameras[:, 1])
    cut = floor + 1.55 * (float(np.median(cameras[:, 1])) - floor)
    out.mkdir(parents=True)
    plan, size = topdown_plan(out, display, colors, cameras, floor, cut)
    viewer_points = None
    if args.manifest:
        bounds3 = np.percentile(display, [.5, 99.5], axis=0)
        inside = ((display >= bounds3[0]) & (display <= bounds3[1])).all(1)
        sampled, rgb = voxel_sample(display[inside], colors[inside], float(np.max(bounds3[1] - bounds3[0])) / 1500, 3_000_000)
        (out / 'lingbot-points.glb').write_bytes(points_glb(sampled, rgb))
        viewer_points = len(sampled)
        tour_files(out, 'lingbot-points.glb', bounds3, basis, c2w, data, workspace(args.manifest), floor, plan,
                   f'{args.label} · titik', f'{args.label} pilot (titik, bukan mesh)',
                   ['Pilot eksperimen: titik dari depth LingBot-Map, bukan mesh TSDF.',
                    'Skala relatif LingBot; arah atas dari rata-rata sumbu kamera.'], dict(viewer_points=viewer_points))
    report = dict(stage='lingbot_pilot_map', predictions=args.predictions, pixel_stride=step, conf_threshold=args.conf_threshold,
                  points_kept=int(keep.sum()), points_total=int(len(keep)), floor=floor, cut=cut,
                  cut_policy='floor + 1.55 x median camera height above floor (S07 rule)', image_size=size, viewer_points=viewer_points,
                  units='arbitrary LingBot scale')
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    run = sub.add_parser('infer'); run.add_argument('--frames', required=True); run.add_argument('--output', required=True)
    run.add_argument('--gpu', required=True); run.add_argument('--budget-gib', type=float, default=14)
    run.add_argument('--preprocess', choices=['crop', 'rotate', 'upright'], default='crop',
                     help='crop: upstream default; rotate: portrait turned 90 degrees; upright: whole frame resized')
    run.add_argument('--attention', choices=['auto', 'sdpa'], default='auto', help='auto: FlashInfer, SDPA fallback')
    run.add_argument('--keyframe-interval', type=int, help='start value; default follows the upstream demo rule')
    draw = sub.add_parser('map'); draw.add_argument('--predictions', required=True); draw.add_argument('--output', required=True)
    draw.add_argument('--pixel-stride', type=int, default=2); draw.add_argument('--conf-threshold', type=float, default=1.5)
    draw.add_argument('--manifest', help='S02 frame_manifest.json; also writes tour-data.json and a points GLB')
    draw.add_argument('--label', default='LingBot-Map V1', help='model name shown in the tour title')
    merge = sub.add_parser('fuse'); merge.add_argument('--predictions', required=True); merge.add_argument('--output', required=True)
    merge.add_argument('--manifest', required=True, help='S02 frame_manifest.json for frame IDs and timestamps')
    merge.add_argument('--label', default='LingBot-Map V1', help='model name shown in the tour title')
    merge.add_argument('--gpu', required=True, help='GPU UUID for the TSDF')
    merge.add_argument('--confidence-quantile', type=float, default=.02); merge.add_argument('--voxel-divisor', type=float, default=100)
    args = parser.parse_args()
    dict(infer=infer, map=make_map, fuse=fuse)[args.action](args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
