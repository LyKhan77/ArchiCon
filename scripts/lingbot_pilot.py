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


def workspace(name, *, exists=True):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or path.exists() != exists:
        raise ValueError(('Missing ' if exists else 'Refusing to overwrite ') + name)
    return path


def infer(args):
    import numpy as np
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
    images, paths, _ = demo.load_images(image_folder=str(frames))
    count = images.shape[0]
    # Upstream demo rule: every frame is a keyframe up to the 320-frame RoPE range, then a stride.
    # On OOM the interval doubles (upstream memory lever); every frame still gets a prediction.
    keyframe_interval = 1 if count <= 320 else (count + 319) // 320
    attempts = []
    options = argparse.Namespace(mode='streaming', image_size=518, patch_size=14, enable_3d_rope=True, max_frame_num=1024,
                                 kv_cache_sliding_window=64, num_scale_frames=8, use_sdpa=True,
                                 camera_num_iterations=4, model_path=checkpoint)
    device = torch.device('cuda')
    model = demo.load_model(options, device)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model.aggregator = model.aggregator.to(dtype=dtype)
    while True:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); start = time.monotonic()
        try:
            # Images stay on CPU; the model moves one frame at a time.
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=dtype):
                predictions = model.inference_streaming(images, num_scale_frames=8, keyframe_interval=keyframe_interval,
                                                        output_device=torch.device('cpu'))
            break
        except torch.OutOfMemoryError:
            attempts.append(dict(keyframe_interval=keyframe_interval, result='cuda_oom',
                                 gpu_peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 1024**3, 2)))
            predictions = None; model.clean_kv_cache()
            if keyframe_interval >= 8:
                (out / 'report.json').write_text(json.dumps(dict(stage='lingbot_pilot_infer', status='failed', attempts=attempts), indent=2) + '\n')
                raise
            keyframe_interval *= 2
    seconds = time.monotonic() - start
    peak = torch.cuda.max_memory_reserved() / 1024**3
    predictions, images_cpu = demo.postprocess(predictions, predictions['images'])
    images_cpu = images_cpu.reshape(-1, *images_cpu.shape[-3:])  # drop the single-sequence batch axis
    rgb = (images_cpu.permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).astype(np.uint8)
    # Save every array the model returned; the map step unprojects depth when world points are absent.
    arrays = dict(names=np.array([Path(p).name for p in paths]), images=rgb,
                  extrinsic_w2c=predictions['extrinsic'].float().numpy(), intrinsic=predictions['intrinsic'].float().numpy())
    for key in ('depth', 'depth_conf', 'world_points', 'world_points_conf'):
        if key in predictions:
            arrays[key] = predictions[key].half().numpy()
    np.savez(out / 'predictions.npz', **arrays)
    report = dict(stage='lingbot_pilot_infer', checkpoint=CHECKPOINT, frames=args.frames, frame_count=count,
                  image_size=list(rgb.shape[1:3]), mode='streaming', keyframe_interval=keyframe_interval, oom_attempts=attempts, dtype=str(dtype),
                  attention='sdpa', inference_seconds=round(seconds, 1), gpu_peak_reserved_gib=round(peak, 2),
                  gpu_budget_gib=args.budget_gib, within_budget=peak <= args.budget_gib,
                  scale='arbitrary (not metric)', intrinsics='predicted', saved=sorted(arrays))
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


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


def make_map(args):
    import cv2
    import numpy as np
    from room_reconstruction.floorplan import topdown_raster
    data = np.load(workspace(args.predictions))
    out = workspace(args.output, exists=False)
    w2c = np.tile(np.eye(4), (len(data['extrinsic_w2c']), 1, 1)); w2c[:, :3, :4] = data['extrinsic_w2c']
    c2w = np.linalg.inv(w2c)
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
    below = display[:, 1] < cut
    lo, hi = np.percentile(display[below][:, [0, 2]], [.5, 99.5], axis=0)
    lo = np.minimum(lo, cameras[:, [0, 2]].min(0)); hi = np.maximum(hi, cameras[:, [0, 2]].max(0))
    factor = 1280 / float(np.max(hi - lo)); pad = 48
    size = (np.ceil((hi - lo) * factor).astype(int) + 2 * pad + 1).tolist()
    image = topdown_raster(display, colors, cut, lo, factor, pad, size)
    out.mkdir(parents=True)
    cv2.imwrite(str(out / 'lingbot-topdown.png'), cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA))
    trail = np.rint((cameras[:, [0, 2]] - lo) * factor + pad).astype(np.int32)
    path = image.copy()
    cv2.polylines(path, [trail.reshape(-1, 1, 2)], False, (15, 98, 254, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / 'lingbot-topdown-path.png'), cv2.cvtColor(path, cv2.COLOR_RGBA2BGRA))
    report = dict(stage='lingbot_pilot_map', predictions=args.predictions, pixel_stride=step, conf_threshold=args.conf_threshold,
                  points_kept=int(keep.sum()), points_total=int(len(keep)), floor=floor, cut=cut,
                  cut_policy='floor + 1.55 x median camera height above floor (S07 rule)', image_size=size,
                  units='arbitrary LingBot scale')
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    run = sub.add_parser('infer'); run.add_argument('--frames', required=True); run.add_argument('--output', required=True)
    run.add_argument('--gpu', required=True); run.add_argument('--budget-gib', type=float, default=14)
    draw = sub.add_parser('map'); draw.add_argument('--predictions', required=True); draw.add_argument('--output', required=True)
    draw.add_argument('--pixel-stride', type=int, default=2); draw.add_argument('--conf-threshold', type=float, default=1.5)
    args = parser.parse_args()
    (infer if args.action == 'infer' else make_map)(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
