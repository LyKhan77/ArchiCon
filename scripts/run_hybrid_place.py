#!/usr/bin/env python3
"""S06H_place: place every COLMAP camera group on the LingBot path and refine (server .venv-geometry, CUDA ICP).

Reads the stage config (hybrid-place.json), the S02T predictions, the S02 manifest and each component's S05 depth run.
Writes poses.npz and report.json. When Hybrid cannot place the video the stage fails with stop=root_fit_failed or
stop=placement_inconsistent and keeps the report as evidence. The runner holds the GPU lock and the RSS/GPU limits.
"""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from room_reconstruction.pipeline_layout import resolve_run_dir  # noqa: E402
from room_reconstruction.pipeline_state import workspace_path  # noqa: E402
from room_reconstruction.provenance import create_run_dir, sha256_file, write_json  # noqa: E402


def load_config(path):
    config = json.loads(workspace_path(ROOT, path).read_text())
    if (config.get('schema_version') != 1 or not re.fullmatch(r'[0-9a-f]{64}', str(config.get('input_sha256')))
            or not config.get('components')):
        raise ValueError('Invalid Hybrid stage config')
    return config


def check_runtime():
    if Path(sys.prefix).resolve() != (ROOT / '.venv-geometry').resolve():
        raise ValueError('Use isolated .venv-geometry/bin/python')
    if not os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-'):
        raise ValueError('Expose only the profile GPU UUID')


def execute(run, config):
    from room_reconstruction.hybrid_place import lingbot_centres, load_components, place_world
    started = time.monotonic()
    audit, trajectory = resolve_run_dir(ROOT, config['audit_run']), resolve_run_dir(ROOT, config['trajectory_run'])
    depth_runs = {row['id']: resolve_run_dir(ROOT, row['depth_run']) for row in config['components']}
    predictions, manifest = trajectory / 'predictions.npz', audit / 'frame_manifest.json'
    inputs = {str(p.relative_to(ROOT)): sha256_file(p)
              for p in [predictions, manifest] + [run_dir / 'report.json' for run_dir in depth_runs.values()]}
    import numpy as np
    import open3d as o3d
    device = 'CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0'
    components = load_components(depth_runs)
    lingbot = lingbot_centres(predictions, json.loads(manifest.read_text())['frames'])
    report, poses = place_world(components, lingbot, device)
    with (run / 'poses.npz').open('xb') as stream:
        np.savez(stream, **poses)
    report = dict(report, stage='hybrid_place', inputs=inputs, device=device,
                  elapsed_seconds=round(time.monotonic() - started, 1),
                  peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2))
    write_json(run / 'report.json', json.loads(json.dumps(report, default=float)))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--run-id', required=True)
    args = parser.parse_args(argv)
    try:
        run = create_run_dir(ROOT, args.run_id)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr); return 2
    from room_reconstruction.hybrid_place import PlacementStop
    try:
        check_runtime()
        execute(run, load_config(args.config))
        write_json(run / 'status.json', dict(stage='hybrid_place', status='complete'))
        return 0
    except PlacementStop as exc:
        write_json(run / 'report.json', json.loads(json.dumps(exc.report, default=float)))
        write_json(run / 'status.json', dict(stage='hybrid_place', status='failed', stop=exc.stop,
                                             reason=f'ValueError: {exc}', error_type='ValueError'))
        print(str(exc), file=sys.stderr); return 2
    except (Exception, KeyboardInterrupt) as exc:
        write_json(run / 'status.json', dict(stage='hybrid_place', status='failed', reason=str(exc),
                                             error_type=type(exc).__name__))
        print(str(exc), file=sys.stderr); return 2


if __name__ == '__main__':
    raise SystemExit(main())
