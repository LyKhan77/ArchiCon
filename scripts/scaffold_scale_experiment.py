#!/usr/bin/env python3
"""LingBot scaffold Phase 1: does a per-frame depth scale correction remove revisit stacking?

Reads an existing S05 depth run (never writes into it) and reports before/after agreement for temporal
neighbours and automatically found revisit pairs. Output: outputs/experiments/lingbot-scaffold/JOB/phase1-NNN/.
Run on the server with .venv-geometry/bin/python.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from room_reconstruction.depth_consistency import find_revisits, pair_agreement, sequence_agreement  # noqa: E402
from room_reconstruction.depth_scale import normalise_scales  # noqa: E402


def load_depth_run(run_dir):
    run_dir = Path(run_dir)
    rows = sorted(json.loads((run_dir / 'report.json').read_text())['artifacts'],
                  key=lambda row: (row['timestamp_seconds'], row['frame_id']))
    frames = [np.load(run_dir / row['file']) for row in rows]
    return dict(frame_ids=[row['frame_id'] for row in rows],
                times=np.array([row['timestamp_seconds'] for row in rows], float),
                depth=np.stack([np.asarray(f['depth'], float) for f in frames]),
                K=np.stack([np.asarray(f['K'], float) for f in frames]),
                w2c=np.stack([np.asarray(f['w2c'], float)[:3] for f in frames]))


def revisit_summary(depth, K, w2c, pairs):
    rows = [pair_agreement(depth[i], depth[j], K[i], K[j], w2c[i], w2c[j]) for i, j in pairs]
    rows = [row for row in rows if row['within_5pct'] is not None]
    if not rows:
        return dict(pairs=0, within_5pct=None, median_abs_rel=None)
    return dict(pairs=len(rows), within_5pct=float(np.median([r['within_5pct'] for r in rows])),
                median_abs_rel=float(np.median([r['median_abs_rel'] for r in rows])))


def measure(depth, K, w2c, pairs):
    return dict(sequence=sequence_agreement(depth, K, w2c, gaps=(1, 3, 10), step=3),
                revisit=revisit_summary(depth, K, w2c, pairs))


def experiment(data):
    depth, K, w2c = data['depth'], data['K'], data['w2c']
    valid = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    median_depth = np.nanmedian(valid.reshape(len(depth), -1), axis=1)
    pairs = find_revisits(K, w2c, median_depth)
    gap1 = [pair_agreement(depth[i], depth[i + 1], K[i], K[i + 1], w2c[i], w2c[i + 1])['pixels']
            for i in range(len(depth) - 1)]
    min_pixels = max(1, int(np.median(gap1) / 2))  # half of the job's own typical neighbour overlap
    revisit_pixels = [pair_agreement(depth[i], depth[j], K[i], K[j], w2c[i], w2c[j])['pixels'] for i, j in pairs]
    revisit_min_pixels = max(1, int(np.median(revisit_pixels) / 2)) if pairs else min_pixels  # same rule, own class
    before = measure(depth, K, w2c, pairs)
    scales, solve = normalise_scales(depth, K, w2c, pairs, min_pixels, revisit_min_pixels)
    after = measure(depth * scales[:, None, None], K, w2c, pairs)
    ids = data['frame_ids']
    return dict(frames=len(depth), min_pixels=min_pixels, revisit_min_pixels=revisit_min_pixels,
                revisit_pairs=dict(count=len(pairs), frame_ids=[[ids[i], ids[j]] for i, j in pairs]),
                reference_gap1_within_5pct=before['sequence'].get('gap1', {}).get('within_5pct'),
                before=before, after=after, solve=solve,
                scales={key: float(np.percentile(scales, q)) for key, q in
                        (('min', 0), ('p10', 10), ('median', 50), ('p90', 90), ('max', 100))})


def next_run_dir(base):
    base.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name.split('-')[1]) for p in base.glob('phase1-[0-9][0-9][0-9]')]
    run = base / f'phase1-{max(numbers, default=0) + 1:03d}'
    run.mkdir(exist_ok=False)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--stage', default='S05_depth_main')
    args = parser.parse_args(argv)
    from room_reconstruction.pipeline_layout import job_dir, resolve_run_dir
    stages = json.loads((job_dir(ROOT, args.job) / 'stages.json').read_text())
    run_id = [row for row in stages[args.stage] if row['status'] == 'passed'][-1]['run_id']
    report = dict(job=args.job, stage=args.stage, depth_run=run_id,
                  **experiment(load_depth_run(resolve_run_dir(ROOT, run_id))))
    out = next_run_dir(ROOT / 'outputs/experiments/lingbot-scaffold' / args.job)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(out.relative_to(ROOT))


if __name__ == '__main__':
    main()
