#!/usr/bin/env python3
"""LingBot-Map v2 pose inference on a job's frame folder, written in the v1 `predictions.npz` format.

Experiment only (3D Survey Site pilot); not a pipeline stage. Runs on the server with .venv-lingbot2 (Python 3.11,
torch 2.8.0+cu128, FlashInfer) and CUDA_HOME set to a CUDA >= 12.8 toolkit, which FlashInfer needs to JIT-compile its
SM 120 kernels. Pose only: the scaffold reads `names` and `extrinsic_w2c`, and DA3 stays the depth
source. Licence: CC BY-NC 4.0 (code and weights) and FAIR Noncommercial (DINOv3 encoder); ArchiCon is internal and
non-commercial.
"""
from pathlib import Path


def input_size(width, height, rotate=False):
    """(width, height) the stream sees: 512 x 288 for landscape, 288 x 512 for portrait, so nothing is cropped away.
    With `rotate`, portrait frames are turned 90 degrees clockwise first and go in as landscape."""
    return (288, 512) if height > width and not rotate else (512, 288)


def unrotate(arrays, rotated_width):
    """Poses and intrinsics of 90-degree clockwise rotated frames back in the portrait frame (as the v1 pilot did):
    rotated camera axes x' = -y, y' = x, z' = z; rotated pixel (u', v') = (H-1-v, u), H = rotated_width."""
    import numpy as np
    K = np.asarray(arrays['intrinsic'], float); original = np.zeros_like(K)
    original[:, 0, 0], original[:, 1, 1] = K[:, 1, 1], K[:, 0, 0]
    original[:, 0, 2], original[:, 1, 2] = K[:, 1, 2], rotated_width - 1 - K[:, 0, 2]
    original[:, 2, 2] = 1
    to_original = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    return dict(arrays, intrinsic=original.astype(np.float32),
                extrinsic_w2c=(to_original @ np.asarray(arrays['extrinsic_w2c'], float)).astype(np.float32))


def to_predictions(groups, image_paths):
    """v2 prediction groups ({raw_indices, poses_c2w, intrinsics}) as v1 arrays: one pose per input frame, by raw index.

    The first prediction of a frame wins (the prefix group and a later group may both hold it); a frame without any
    prediction raises instead of shifting the names of the frames after it."""
    import numpy as np
    c2w, K, extra = {}, {}, {}
    for group in groups:
        for i, (raw, pose, intrinsic) in enumerate(zip(np.asarray(group['raw_indices']).tolist(), group['poses_c2w'], group['intrinsics'])):
            if raw not in c2w:
                c2w[raw], K[raw] = np.asarray(pose, float), np.asarray(intrinsic, float)
                for key in ('depth', 'depth_conf', 'images'):  # full-v2 runs (--depth) keep depth and processed RGB
                    if key in group:
                        extra.setdefault(key, {})[raw] = np.asarray(group[key][i])
    missing = sorted(set(range(len(image_paths))) - set(c2w))
    if missing:
        raise ValueError(f'No v2 prediction for frame indices {missing[:10]} ({len(missing)} missing)')
    order = range(len(image_paths))
    arrays = dict(names=np.array([Path(image_paths[k]).name for k in order]),
                  extrinsic_w2c=np.stack([np.linalg.inv(c2w[k])[:3, :4] for k in order]).astype(np.float32),
                  intrinsic=np.stack([K[k] for k in order]).astype(np.float32))
    for key, values in extra.items():
        arrays[key] = np.stack([values[k] for k in order])
    return arrays


def group_indices(written, count, total):
    """Input frame indices of the next stream output: the stream returns poses in input order, so a group continues
    where the previous one ended. More poses than frames means a frame came back twice and every later name would
    shift; refuse instead."""
    import numpy as np
    if written + count > total:
        raise ValueError(f'v2 stream returned {written + count} poses for {total} frames')
    return np.arange(written, written + count)


def next_attempt(attempt):
    """Settings after a CUDA OOM: compile off first (CUDA graphs hold memory), then keyframe interval 2, then give up.
    Spec: interval 2 only where interval 1 does not fit."""
    if attempt['compile']:
        return dict(attempt, compile=False)
    if attempt['keyframe_interval'] < 2:
        return dict(attempt, keyframe_interval=2)
    return None


ROOT = Path(__file__).resolve().parents[1]


def workspace(name, *, exists=True):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or path.exists() != exists:
        raise ValueError(('Missing ' if exists else 'Refusing to overwrite ') + name)
    return path


def memory_fraction(budget_gib, total_bytes):
    """Share of the device the PyTorch allocator may reserve: the GPU budget, never more than the whole device."""
    return min(1.0, budget_gib * 1024 ** 3 / total_bytes)
REPO = 'robbyant/lingbot-map-v2-base-streaming'
REVISION = 'b089a8a9a0899aadfcff2a632effd4abe78913aa'  # 2026-12-02; load_model verifies the SHA-256 in config.json


def _array(value):
    import numpy as np
    return value.detach().float().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def infer(args):
    import fcntl
    import json
    import os
    import sys
    import time
    import numpy as np
    sys.path.insert(0, str(ROOT / 'src'))
    from room_reconstruction.resources import start_host_memory_watchdog
    start_host_memory_watchdog()  # outside the pipeline runner: same host RAM guard
    if not args.gpu.startswith('GPU-'):
        raise ValueError('GPU UUID required')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu  # before torch initialises CUDA
    frames, out = workspace(args.frames), workspace(args.output, exists=False)
    lock = ROOT / 'outputs/.locks' / f'{args.gpu}.lock'; lock.parent.mkdir(parents=True, exist_ok=True)
    stream_lock = lock.open('a+')
    try:
        fcntl.flock(stream_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('GPU busy: ' + str(lock))
    import torch
    from PIL import Image
    from lingbot_map2.models import load_model
    from lingbot_map2.utils.checkpoint import CheckpointConfig, hub_checkpoint
    from lingbot_map2.utils.load_fn import cover_resize, image_paths, uniform_keyframe_ids
    if args.depth and args.rotate:
        raise ValueError('--depth with --rotate is not supported: depth and images are not rotated back')
    checkpoint, config = hub_checkpoint(REPO, revision=REVISION, local_files_only=True)
    spec = CheckpointConfig.read(config)
    paths = image_paths(str(frames), None)
    source = Image.open(paths[0]).size
    rotated = args.rotate and source[1] > source[0]
    width, height = input_size(*source, rotate=args.rotate)
    # Spec frame limits: interval 1 up to the keyframe capacity (1024), interval 2 up to twice that, beyond: refuse.
    if len(paths) > 2 * spec.max_frames:
        raise ValueError(f'{len(paths)} frames exceed twice the v2 keyframe capacity ({spec.max_frames}); out of scope')
    torch.cuda.set_per_process_memory_fraction(memory_fraction(args.budget_gib, torch.cuda.get_device_properties(0).total_memory), 0)
    # Compile off: inductor builds a C helper against Python.h, and the server has no python3.11-dev (no sudo).
    attempt, attempts = dict(keyframe_interval=1 if len(paths) <= spec.max_frames else 2, compile=False), []
    while True:
        model = None
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            torch.manual_seed(42)
            model = load_model(checkpoint, config=config, device='cuda:0', depth=args.depth, width=width, height=height,
                               compile=attempt['compile'])
            keyframes = set(uniform_keyframe_ids(len(paths), prefix=spec.scale_frames, interval=attempt['keyframe_interval']))
            if attempt['compile'] and len(paths) > spec.scale_frames:
                model.warmup(paths[:spec.scale_frames + 2])
            groups, written = [], 0
            with model.create_stream() as stream:
                for raw, path in enumerate(paths):
                    frame = np.ascontiguousarray(np.rot90(np.asarray(Image.open(path).convert('RGB')), k=-1)) if rotated else path
                    prediction = stream.online(frame, persistent=raw in keyframes)
                    if prediction is None:
                        continue
                    count = len(prediction['poses_c2w'])
                    group = dict(raw_indices=group_indices(written, count, len(paths)),
                                 poses_c2w=_array(prediction['poses_c2w']), intrinsics=_array(prediction['intrinsics']))
                    if args.depth:  # full v2 (no DA3): keep depth, confidence and the RGB the model saw
                        group.update(depth=_array(prediction['depth']).astype(np.float16),
                                     depth_conf=_array(prediction['depth_conf']).astype(np.float16),
                                     images=np.stack([np.clip(cover_resize(np.asarray(Image.open(p).convert('RGB'), np.float32), (width, height)), 0, 255).astype(np.uint8)
                                                      for p in paths[written:written + count]]))
                    groups.append(group)
                    written += count
            seconds = time.monotonic() - start
            break
        except torch.cuda.OutOfMemoryError as exc:
            attempts.append(dict(attempt, result='cuda_oom', reason=str(exc)[:300]))
            del model
            torch.cuda.empty_cache()
            attempt = next_attempt(attempt)
            if attempt is None:
                raise
    peak = torch.cuda.max_memory_reserved() / 1024 ** 3
    arrays = to_predictions(groups, [str(p) for p in paths])
    if rotated:
        arrays = unrotate(arrays, rotated_width=width)
    out.mkdir(parents=True)
    np.savez(out / 'predictions.npz', **arrays)
    report = dict(stage='lingbot2_infer', model='lingbot-map-v2', repo=REPO, revision=REVISION, frames=args.frames,
                  frame_count=len(paths), source_size=list(source), input_size=[width, height], rotated_clockwise_90=rotated,
                  keyframe_interval=attempt['keyframe_interval'], compile=attempt['compile'], depth=args.depth, attempts=attempts,
                  inference_seconds=round(seconds, 1), frames_per_second=round(len(paths) / seconds, 2),
                  gpu_peak_reserved_gib=round(peak, 2), gpu_budget_gib=args.budget_gib, within_budget=peak <= args.budget_gib,
                  scale='arbitrary (not metric)', intrinsics='predicted, at the input size', saved=sorted(arrays))
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', required=True, help='frame folder, relative to the repository root')
    parser.add_argument('--output', required=True, help='new output directory, relative to the repository root')
    parser.add_argument('--gpu', required=True, help='GPU UUID')
    parser.add_argument('--budget-gib', type=float, default=14)
    parser.add_argument('--rotate', action='store_true', help='turn portrait frames 90 degrees clockwise to landscape')
    parser.add_argument('--depth', action='store_true', help='also keep v2 depth, confidence and processed RGB (full v2, no DA3)')
    infer(parser.parse_args(argv))


if __name__ == '__main__':
    main()
