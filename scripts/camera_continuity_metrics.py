#!/usr/bin/env python3
"""Compare two full camera runs for continuity; prints JSON, writes nothing."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from room_reconstruction.camera_metrics import continuity_metrics, splits_closed
from room_reconstruction.pipeline_layout import resolve_run_dir

SPEC_PAIRS = [('component_003', 'component_004'), ('component_001', 'component_006'),
              ('component_007', 'component_000'), ('component_000', 'component_002')]


def load(root, run_id):
    run = resolve_run_dir(root, run_id)
    report = json.loads((run / 'report.json').read_text())
    if report.get('stage') != 'camera_full':
        raise ValueError(f'{run_id} is not a full camera run')
    audit = resolve_run_dir(root, report['audit_run'])
    frames = json.loads((audit / 'frame_manifest.json').read_text())['frames']
    cameras = {}
    for row in report['components']:
        path = run / row['path'] / 'cameras.json'
        cameras[row['component_id']] = json.loads(path.read_text()).get('frames', []) if path.is_file() else []
    return report, frames, cameras


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--pair', action='append', help='BASELINE_A:BASELINE_B; defaults to the spec soft splits')
    args = parser.parse_args(argv)
    root = ROOT.resolve()
    pairs = [tuple(item.split(':', 1)) for item in args.pair] if args.pair else SPEC_PAIRS
    base, base_frames, base_cameras = load(root, args.baseline)
    cand, cand_frames, cand_cameras = load(root, args.candidate)
    print(json.dumps({'baseline': continuity_metrics(base_frames, base['components'], base_cameras),
                      'candidate': continuity_metrics(cand_frames, cand['components'], cand_cameras),
                      'splits_closed': splits_closed(base['components'], cand['components'], pairs),
                      'candidate_camera_policy': cand.get('camera_policy')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
