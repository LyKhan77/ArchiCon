#!/usr/bin/env python3
"""S06H_fuse: ownership fusion of the placed frames and the gated bridges into one world (server .venv-geometry).

Reads the stage config (hybrid-fuse.json) and the S02, S02T, S05, S06, S06R, S06H_place and S06H_bridges runs it
names. Writes world.glb, undistorted/cameras.json, render-manifest.json, component.json (the one tour component),
overview.png and report.json. The runner holds the GPU lock and the RSS/GPU limits.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))

from room_reconstruction.pipeline_layout import resolve_run_dir  # noqa: E402
from room_reconstruction.provenance import create_run_dir, write_json  # noqa: E402
from run_hybrid_place import check_runtime, load_config  # noqa: E402


def stage_runs(config):
    """Run directories fuse_world reads, by role."""
    runs = {key: resolve_run_dir(ROOT, config[key + '_run']) for key in ('audit', 'trajectory', 'place', 'bridges')}
    for row in config['components']:
        runs['depth:' + row['id']] = resolve_run_dir(ROOT, row['depth_run'])
        runs['surface:' + row['id']] = resolve_run_dir(ROOT, row['surface_run'])
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--run-id', required=True)
    args = parser.parse_args(argv)
    try:
        run = create_run_dir(ROOT, args.run_id)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr); return 2
    try:
        check_runtime()
        config = load_config(args.config)
        import open3d as o3d
        from room_reconstruction.hybrid_fuse import fuse_world
        report = fuse_world(ROOT, config, stage_runs(config), run, 'CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0')
        write_json(run / 'report.json', json.loads(json.dumps(report, default=float)))
        write_json(run / 'status.json', dict(stage='hybrid_fuse', status='complete'))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        write_json(run / 'status.json', dict(stage='hybrid_fuse', status='failed', reason=str(exc),
                                             error_type=type(exc).__name__))
        print(str(exc), file=sys.stderr); return 2


if __name__ == '__main__':
    raise SystemExit(main())
