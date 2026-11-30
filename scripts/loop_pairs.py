#!/usr/bin/env python3
"""Loop-pair evidence: long-range links a continuity camera run adds over the baseline (CPU, read-only inputs)."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from room_reconstruction.provenance import create_run_dir, sha256_file, write_json
from room_reconstruction.pipeline_layout import resolve_run_dir


def areas(camera):
    """frame_id -> area id for the accepted, non-redundant components, plus their component dirs."""
    from room_reconstruction.pipeline_steps import select_components
    selected, _ = select_components(ROOT, camera, json.loads((camera / 'report.json').read_text()), job_dir=None)
    owner, frames = {}, {}
    for row in selected:
        for frame in row['inputs']['frames']:
            owner.setdefault(frame['frame_id'], row['id'])
            frames[frame['frame_id']] = frame
    return owner, selected, frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--run-id', '--audit-run', '--baseline-run', '--continuity-run'):
        parser.add_argument(name, required=True)
    parser.add_argument('--min-gap-seconds', type=float, default=20.0)
    parser.add_argument('--max-pairs', type=int, default=8)
    args = parser.parse_args(argv)
    run = None
    try:
        import pycolmap
        from room_reconstruction.loop_pairs import coverage_diff, long_range_pairs
        run = create_run_dir(ROOT, args.run_id)
        audit, baseline_run, continuity_run = (resolve_run_dir(ROOT, r) for r in (args.audit_run, args.baseline_run, args.continuity_run))
        manifest = json.loads((audit / 'frame_manifest.json').read_text())
        times = {f['frame_id']: float(f['timestamp_seconds']) for f in manifest['frames']}
        thumbs = {f['frame_id']: f.get('thumbnail_path') for f in manifest['frames']}
        baseline, _, _ = areas(baseline_run)
        continuity, selected, frames = areas(continuity_run)
        pairs = []
        for row in selected:
            component = ROOT / row['camera_component']
            names = {f['image_name']: f['frame_id'] for f in row['inputs']['frames']}
            model = pycolmap.Reconstruction(str(component / 'primary'))
            points = {}
            for image in model.images.values():
                if image.name in names:
                    points[names[image.name]] = {p.point3D_id for p in image.points2D if p.has_point3D()}
            centers = {f: [r[3] for r in frames[f]['c2w'][:3]] for f in points}
            axes = {f: [r[2] for r in frames[f]['c2w'][:3]] for f in points}
            pairs += long_range_pairs(points, {f: times[f] for f in points}, centers, axes, baseline,
                                      min_gap=args.min_gap_seconds, limit=args.max_pairs)
        pairs = sorted(pairs, key=lambda r: -r['bucket_shared'])[:args.max_pairs]
        (run / 'thumbs').mkdir()
        for row in pairs:
            for side in ('a', 'b'):
                fid = row[side]['frame_id']; source = thumbs.get(fid)
                path = (audit / source).resolve() if source else None
                if path and path.is_relative_to(audit) and path.is_file():
                    shutil.copyfile(path, run / 'thumbs' / f'{fid}.jpg')
                    row[side]['image'] = f'thumbs/{fid}.jpg'
        write_json(run / 'loop-pairs.json', dict(schema_version=1, baseline_run=baseline_run.name, continuity_run=continuity_run.name,
                                                 pairs=pairs, coverage=coverage_diff(times, baseline, continuity)))
        inputs = [audit / 'frame_manifest.json', baseline_run / 'report.json', continuity_run / 'report.json']
        write_json(run / 'manifest.json', dict(stage='loop_pairs', input_hashes={str(p.relative_to(ROOT)): sha256_file(p) for p in inputs}))
        write_json(run / 'status.json', dict(stage='loop_pairs', status='complete', pairs=len(pairs)))
        print(json.dumps(dict(pairs=len(pairs))))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        if run is not None:
            write_json(run / 'status.json', dict(stage='loop_pairs', status='failed', reason=str(exc), error_type=type(exc).__name__))
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
