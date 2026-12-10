#!/usr/bin/env python3
"""S02T_trajectory: LingBot-Map v1 camera path over the audited frames (server .venv-lingbot, profile GPU only).

Writes predictions.npz (names, extrinsic_w2c, intrinsic) and report.json. The runner holds the GPU lock and the host
RAM/GPU limits; this script caps the PyTorch allocator so allocator + CUDA context stay within the GPU limit. When the
keyframe ladder runs out (CUDA OOM at interval 16) the stage fails with stop=trajectory_too_long.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
# Before torch loads: the vendor loop imports torch._inductor, which warms ~20 compile processes the stage never uses
# (no torch.compile here); the runner counts their RSS as the stage's own (11 GiB against a 6 GiB limit).
os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '1'

from room_reconstruction.hybrid_trajectory import (FIRST_INTERVAL, MAX_INTERVAL, STOP_TOO_LONG,  # noqa: E402
                                                   allocator_fraction, check_prediction_names, load_frames,
                                                   next_interval, trajectory_images)
from room_reconstruction.pipeline_layout import resolve_run_dir  # noqa: E402
from room_reconstruction.provenance import create_run_dir, load_yaml, write_json  # noqa: E402

# Approved Hybrid runs (workshop, lantai3, lantai2; 2026-12-04): streaming, crop 518, KV window 64, 8 scale frames,
# 4 camera iterations, PyTorch SDPA attention, bfloat16.
OPTIONS = dict(mode='streaming', image_size=518, patch_size=14, enable_3d_rope=True, max_frame_num=1024,
               kv_cache_sliding_window=64, num_scale_frames=8, use_sdpa=True, camera_num_iterations=4)


class TrajectoryStop(ValueError):
    def __init__(self, message, report):
        super().__init__(message); self.report = report


def checkpoint_path(entry):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(entry['model_id'], entry['file'], revision=entry['revision'], local_files_only=True)
    if os.path.getsize(path) != entry['weights_bytes']:
        raise ValueError('LingBot checkpoint byte size differs from the registry')
    return path, dict(model_id=entry['model_id'], file=entry['file'], revision=entry['revision'],
                      weights_bytes=entry['weights_bytes'], sha256=entry['sha256'],
                      verification_scope='presence_and_byte_size_only')


def execute(run, args):
    if Path(sys.prefix).resolve() != (ROOT / '.venv-lingbot').resolve():
        raise ValueError('Use isolated .venv-lingbot/bin/python')
    config = load_yaml(ROOT / args.config)
    compute = config.get('compute', {})
    uuid = str(compute.get('gpu_selector', ''))
    if not uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        raise ValueError('Expose only the profile GPU UUID')
    target = float(compute.get('target_process_gpu_gib', 14))
    audit = resolve_run_dir(ROOT, args.audit_run)
    images = trajectory_images(audit, json.loads((audit / 'frame_manifest.json').read_text()))
    entry = load_yaml(ROOT / 'configs/models.yaml')['models']['lingbot_map_v1']
    path, checkpoint = checkpoint_path(entry)
    started = time.monotonic()
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / 'vendor/lingbot-map'))
    import demo
    from lingbot_map.utils.load_fn import load_and_preprocess_images
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose only the selected physical GPU UUID')
    torch.manual_seed(0)
    device = torch.device('cuda')
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    rss = {}

    def rss_log(phase):
        """Peak host RSS so far, printed at once: the stage log keeps it even when the runner kills the stage."""
        rss[phase] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)
        print(f'Peak RSS after {phase}: {rss[phase]} GiB', flush=True)
    model = demo.load_model(argparse.Namespace(**OPTIONS, model_path=path), device)
    model.aggregator = model.aggregator.to(dtype=dtype)
    # Only the path is used. Without the depth head the poses are bit-identical (lantai2, 2026-12-10), and the vendor
    # loop no longer keeps every frame's depth in host RAM.
    model.depth_head = None
    rss_log('model')
    # Same preprocessing as the approved runs (demo.load_images in crop mode), on the manifest's frames in order.
    frames = load_frames([str(p) for p in images], lambda batch: load_and_preprocess_images(
        batch, mode='crop', image_size=OPTIONS['image_size'], patch_size=OPTIONS['patch_size']), torch.empty)
    rss_log('frames')
    # Measure the CUDA context after a warm-up on the scale frames: kernels and library workspaces load lazily, and
    # nvidia-smi (the runner's 14 GiB limit) counts them outside the PyTorch allocator.
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=dtype):
        model.inference_streaming(frames[:OPTIONS['num_scale_frames']], num_scale_frames=OPTIONS['num_scale_frames'],
                                  keyframe_interval=FIRST_INTERVAL, output_device=torch.device('cpu'))
    model.clean_kv_cache(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    overhead = (total - free) - torch.cuda.memory_reserved()
    torch.cuda.set_per_process_memory_fraction(allocator_fraction(target, overhead, total), 0)
    report = dict(stage='hybrid_trajectory', audit_run=audit.name, frame_count=len(images), checkpoint=checkpoint,
                  options=OPTIONS, attention='sdpa', dtype=str(dtype), cuda_overhead_gib=round(overhead / 1024 ** 3, 3),
                  allocator_cap_gib=round(target - overhead / 1024 ** 3, 3), scale='arbitrary (not metric)', rss_gib=rss)
    interval, attempts = FIRST_INTERVAL, []
    while True:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); start = time.monotonic()
        try:
            # Frames stay on the CPU; the model moves one frame at a time and offloads each prediction.
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=dtype):
                predictions = model.inference_streaming(frames, num_scale_frames=OPTIONS['num_scale_frames'],
                                                        keyframe_interval=interval, output_device=torch.device('cpu'))
            break
        except torch.OutOfMemoryError:
            predictions = None; model.clean_kv_cache()
            attempts.append(dict(keyframe_interval=interval, result='cuda_oom',
                                 gpu_peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2)))
            if next_interval(interval) is None:
                raise TrajectoryStop(f'LingBot ran out of memory at keyframe interval {MAX_INTERVAL} '
                                     f'({len(images)} frames)', dict(report, oom_attempts=attempts))
            interval = next_interval(interval)
    seconds = time.monotonic() - start
    peak = torch.cuda.max_memory_reserved() / 1024 ** 3
    rss_log('inference')
    predictions, _ = demo.postprocess(predictions, predictions['images'])
    extrinsic, intrinsic = predictions['extrinsic'].float().numpy(), predictions['intrinsic'].float().numpy()
    del predictions, frames
    # Predictions follow the input order; a count mismatch means a frame was dropped or added.
    names = [images[k].name if k < len(images) else '' for k in range(len(extrinsic))]
    check_prediction_names(names, images)
    with (run / 'predictions.npz').open('xb') as stream:
        np.savez(stream, names=np.array(names), extrinsic_w2c=extrinsic, intrinsic=intrinsic)
    report.update(keyframe_interval=interval, oom_attempts=attempts, inference_seconds=round(seconds, 1),
                  elapsed_seconds=round(time.monotonic() - started, 1), gpu_peak_reserved_gib=round(peak, 2),
                  peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2))
    write_json(run / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-run', required=True)
    parser.add_argument('--config', required=True, help='job machine profile')
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    try:
        run = create_run_dir(ROOT, args.run_id)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr); return 2
    try:
        report = execute(run, args)
        write_json(run / 'status.json', dict(stage='hybrid_trajectory', status='complete',
                                             keyframe_interval=report['keyframe_interval']))
        return 0
    except TrajectoryStop as exc:
        write_json(run / 'report.json', exc.report)
        write_json(run / 'status.json', dict(stage='hybrid_trajectory', status='failed', stop=STOP_TOO_LONG,
                                             reason=f'ValueError: {exc}', error_type='ValueError'))
        print(str(exc), file=sys.stderr); return 2
    except (Exception, KeyboardInterrupt) as exc:
        write_json(run / 'status.json', dict(stage='hybrid_trajectory', status='failed', reason=str(exc),
                                             error_type=type(exc).__name__))
        print(str(exc), file=sys.stderr); return 2


if __name__ == '__main__':
    raise SystemExit(main())
