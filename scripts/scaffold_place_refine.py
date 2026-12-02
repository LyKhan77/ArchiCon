#!/usr/bin/env python3
"""LingBot scaffold Phase 2: place every camera component with LingBot, refine visit segments, measure revisits.

Reads the job's S05 depth runs (never writes into them) and LingBot V1 predictions. Writes
outputs/experiments/lingbot-scaffold/JOB/phase2-NNN/{report.json,poses.npz}. Run on the server with
.venv-geometry/bin/python; takes the machine profile's GPU lock and uses only that GPU UUID.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))

from room_reconstruction.depth_consistency import find_revisits, sequence_agreement  # noqa: E402
from room_reconstruction.scaffold import place_components, split_segments, transform_frame  # noqa: E402
from scaffold_scale_experiment import load_depth_run, revisit_summary  # noqa: E402


def centre(w2c):
    E = np.asarray(w2c, float)[:3]
    return -E[:, :3].T @ E[:, 3]


def lingbot_centres(predictions, manifest):
    data = np.load(predictions, allow_pickle=True)
    rows = json.loads(Path(manifest).read_text())
    rows = rows['frames'] if isinstance(rows, dict) else rows
    names = {Path(row['image_path']).name: row['frame_id'] for row in rows if row.get('image_path')}
    return {names[str(name)]: centre(E) for name, E in zip(data['names'], data['extrinsic_w2c'])}


def measure(depth, K, w2c, pairs, labels):
    cross = [(i, j) for i, j in pairs if labels[i] != labels[j]]
    return dict(sequence=sequence_agreement(depth, K, w2c, gaps=(1, 3, 10), step=3),
                revisit=revisit_summary(depth, K, w2c, pairs), cross_component_revisit=revisit_summary(depth, K, w2c, cross))


def load_components(job_directory):
    from room_reconstruction.pipeline_layout import resolve_run_dir
    stages = json.loads((job_directory / 'stages.json').read_text())
    runs = {}
    for name in sorted(stages):
        passed = [row for row in stages[name] if row['status'] == 'passed']
        if name.startswith('S05_depth_') and passed:
            runs[name[len('S05_depth_'):]] = passed[-1]['run_id']
    return {cid: (run_id, load_depth_run(resolve_run_dir(ROOT, run_id))) for cid, run_id in runs.items()}


def place(components, lingbot):
    placed = place_components(lingbot, {cid: {f: centre(E) for f, E in zip(d['frame_ids'], d['w2c'])}
                                        for cid, (_, d) in components.items()})
    rows = []
    for cid in placed['accepted']:
        d = components[cid][1]
        for k, fid in enumerate(d['frame_ids']):
            w2c, scale = transform_frame(d['w2c'][k], placed['to_root'][cid])
            rows.append((d['times'][k], fid, cid, (d['depth'][k] * scale).astype(np.float32), d['K'][k], w2c, scale))
    rows.sort(key=lambda row: (row[0], row[1]))
    frames = dict(times=np.array([r[0] for r in rows]), frame_ids=[r[1] for r in rows], labels=np.array([r[2] for r in rows]),
                  depth=np.stack([r[3] for r in rows]), K=np.stack([r[4] for r in rows]), w2c=np.stack([r[5] for r in rows]),
                  scale=np.array([r[6] for r in rows]))
    return placed, frames


def refine(frames, pairs, segments, root, device):
    """Register odometry and loop edges between segments, optimise, return per-frame w2c and the edge report."""
    from room_reconstruction.dense_refine import frames_cloud, optimise_segments, register_segments, select_loop_edges
    depth, K, w2c, labels = frames['depth'], frames['K'], frames['w2c'], frames['labels']
    valid = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    median_depth = np.nanmedian(valid.reshape(len(depth), -1), axis=1)
    errors = [r for r in [revisit_summary(depth, K, w2c, [p])['median_abs_rel'] for p in pairs] if r is not None]
    max_distance = 3 * float(np.median(errors)) * float(np.nanmedian(median_depth))
    voxel = max_distance / 4
    ids = sorted(set(segments))
    # Node 0 is the root component's first segment, so the root world (and its scale) stays fixed.
    first_root = min(s for s in ids if labels[np.flatnonzero(segments == s)[0]] == root)
    order = [first_root] + [s for s in ids if s != first_root]
    node = {s: k for k, s in enumerate(order)}
    clouds = {s: frames_cloud(depth[segments == s], K[segments == s], w2c[segments == s], voxel, device) for s in ids}
    odometry, loops = [], []
    for s in ids[:-1]:
        a, b = np.flatnonzero(segments == s), np.flatnonzero(segments == s + 1)
        if len(b) and labels[a[-1]] == labels[b[0]]:
            result = register_segments(clouds[s + 1], clouds[s], max_distance, device)
            odometry.append(dict(result, source=node[s + 1], target=node[s], loop=False))
    linked = sorted({tuple(sorted((int(segments[i]), int(segments[j])))) for i, j in pairs} - {(s, s + 1) for s in ids})
    for s, t in linked:
        if s == t:
            continue
        result = register_segments(clouds[t], clouds[s], max_distance, device)
        loops.append(dict(result, source=node[t], target=node[s], loop=True))
    kept = select_loop_edges(loops, odometry)
    corrections = optimise_segments(len(order), odometry + kept, max_distance)
    refined = np.stack([np.asarray(E, float) @ np.linalg.inv(corrections[node[int(s)]]) for E, s in zip(w2c, segments)])
    shift = [float(np.linalg.norm(c[:3, 3])) for c in corrections]
    return refined, dict(max_distance=max_distance, voxel=voxel, segments=len(ids), odometry=len(odometry),
                         loop_candidates=len(loops), loops_kept=len(kept),
                         odometry_fitness_median=float(np.median([r['fitness'] for r in odometry])) if odometry else None,
                         loop_fitness=[round(r['fitness'], 3) for r in loops],
                         correction_shift_max=max(shift), correction_shift_median=float(np.median(shift)))


def next_run_dir(base):
    base.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name.split('-')[1]) for p in base.glob('phase2-[0-9][0-9][0-9]')]
    run = base / f'phase2-{max(numbers, default=0) + 1:03d}'
    run.mkdir(exist_ok=False)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    args = parser.parse_args(argv)
    started = time.monotonic()
    from room_reconstruction.pipeline_layout import job_dir
    from room_reconstruction.pipeline_state import FileLock
    from room_reconstruction.provenance import load_yaml
    directory = job_dir(ROOT, args.job)
    job = json.loads((directory / 'job.json').read_text())
    uuid = str(load_yaml(ROOT / job['machine_config']).get('compute', {}).get('gpu_selector', ''))
    if not uuid.startswith('GPU-'):
        raise ValueError('Machine profile needs an explicit GPU UUID selector')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid  # before Open3D loads
    predictions, manifest = ROOT / args.predictions, ROOT / args.manifest
    components = load_components(directory)
    placed, frames = place(components, lingbot_centres(predictions, manifest))
    depth, K, w2c, labels = frames['depth'], frames['K'], frames['w2c'], frames['labels']
    valid = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    median_depth = np.nanmedian(valid.reshape(len(depth), -1), axis=1)
    pairs = find_revisits(K, w2c, median_depth)
    before = measure(depth, K, w2c, pairs, labels)
    segments = split_segments(np.stack([centre(E) for E in w2c]), labels, median_depth)
    refined, edges = w2c, dict(skipped='no revisit pairs')
    if pairs:
        with FileLock(ROOT / 'outputs/.locks' / f'{uuid}.lock'):
            import open3d as o3d
            device = 'CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0'
            refined, edges = refine(frames, pairs, segments, placed['root'], device)
            edges['device'] = device
    after = measure(depth, K, refined, pairs, labels)
    total = sum(len(d['frame_ids']) for _, d in components.values())
    report = dict(job=args.job, depth_runs={cid: run for cid, (run, _) in components.items()},
                  predictions=str(args.predictions), predictions_sha256=hashlib.sha256(predictions.read_bytes()).hexdigest(),
                  manifest=str(args.manifest),
                  placement=dict(root=placed['root'], accepted=placed['accepted'], rejected=placed['rejected'], fit=placed['fit']),
                  frames_placed=len(frames['frame_ids']), frames_total=total, revisit_pairs=len(pairs),
                  cross_component_pairs=sum(labels[i] != labels[j] for i, j in pairs),
                  edges=edges, before=before, after=after, elapsed_seconds=round(time.monotonic() - started, 1),
                  peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2))
    out = next_run_dir(ROOT / 'outputs/experiments/lingbot-scaffold' / args.job)
    (out / 'report.json').write_text(json.dumps(report, indent=1, default=float))
    np.savez(out / 'poses.npz', frame_ids=np.array(frames['frame_ids']), w2c_refined=refined, depth_scale=frames['scale'],
             component=labels, segment=segments)
    print(out.relative_to(ROOT))


if __name__ == '__main__':
    main()
