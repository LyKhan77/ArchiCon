#!/usr/bin/env python3
"""LingBot scaffold Phase 3: numeric comparison of the scaffold tour with baseline2 and v005 (lantai3-pt1-loop2).

Per tour component: stacking fraction (ray-cast doubled front-facing surfaces, limit = the job's Phase 2 ICP reach),
triangles, mean vertex RGB; per tour: top-down map coverage and median grey; per job: revisit and gap-1 agreement
from its Phase 2 report. Writes phase3-NNN/compare-NNN.json. Run on the server with .venv-geometry/bin/python.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))

RAYS_ACROSS = 52   # rays per image row, about the processed DA3 grid at stride 8 (420 / 8)
PHASE2 = {'lantai3-pt1-baseline2': ('phase2-005', 'after'), 'lantai3-pt1-loop2': ('phase2-006', 'before')}


def component_numbers(row, limit):
    import trimesh
    from room_reconstruction.floorplan import colored_scene_mesh
    from room_reconstruction.surface_stacking import stacking_fraction
    display = np.asarray(json.loads((ROOT / row['render_manifest']).read_text())['world_to_viewer'], float)
    mesh = colored_scene_mesh(trimesh.load(ROOT / row['mesh'], force='scene', process=False))
    cameras = []
    for frame in json.loads((ROOT / row['cameras']).read_text())['frames']:
        if frame.get('source', 'placed') != 'placed':
            continue  # LingBot-only path cameras have no depth of their own
        width, height = frame['image_size']
        cameras.append(dict(K=np.asarray(frame['K'], float), c2w=display @ np.asarray(frame['c2w'], float), size=(width, height)))
    stride = max(8, round(cameras[0]['size'][0] / RAYS_ACROSS))
    return dict(id=row['id'], triangles=int(len(mesh.faces)), cameras=len(cameras),
                mean_rgb=(np.asarray(mesh.visual.vertex_colors)[:, :3].mean(0) / 255).round(4).tolist(),
                stacking=stacking_fraction(np.asarray(mesh.vertices), np.asarray(mesh.faces), cameras, limit, stride))


def topdown_numbers(tour):
    import cv2
    data = json.loads((tour / 'tour-data.json').read_text())
    result = {}
    for component in data['components']:
        name = component.get('floorplan', {}).get('topdown_file')
        if not name:
            continue
        image = cv2.imread(str(tour / name), cv2.IMREAD_UNCHANGED)
        covered = image[..., 3] > 0 if image.ndim == 3 and image.shape[2] == 4 else np.ones(image.shape[:2], bool)
        grey = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)[covered]
        result[component['id']] = dict(coverage=round(float(covered.mean()), 4),
                                       median_grey=float(np.median(grey)) if len(grey) else None)
    return result


def job_numbers(job, rows, tour):
    run, side = PHASE2[job]
    report = json.loads((ROOT / 'outputs/experiments/lingbot-scaffold' / job / run / 'report.json').read_text())
    limit = report['edges']['max_distance']
    return dict(worlds=len(rows), stacking_limit=limit, phase2_run=run,
                revisit_within_5pct=report[side]['revisit']['within_5pct'],
                gap1_within_5pct=report[side]['sequence']['gap1'],
                components=[component_numbers(row, limit) for row in rows], topdown=topdown_numbers(tour))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--phase3', required=True, type=Path)
    parser.add_argument('--tour', required=True, type=Path)
    args = parser.parse_args(argv)
    from room_reconstruction.pipeline_layout import job_dir, resolve_run_dir
    from scaffold_bridge_depth import next_run_dir
    phase3, tour = ROOT / args.phase3, ROOT / args.tour
    config = json.loads((tour / 'tour-config.json').read_text())
    result = dict(scaffold=job_numbers(args.job, config['components'], tour))
    for job in ('lantai3-pt1-baseline2', 'lantai3-pt1-loop2'):
        bundle = json.loads((job_dir(ROOT, job) / 'bundle.json').read_text())
        rows = list(bundle['components'])
        architecture = (bundle.get('global_architecture') or {}).get('component')
        result[job] = job_numbers(job, rows, resolve_run_dir(ROOT, bundle['tour_run']))
        if architecture:
            result[job]['global_architecture'] = component_numbers(architecture, result[job]['stacking_limit'])
    numbers = [int(p.stem.split('-')[1]) for p in phase3.glob('compare-[0-9][0-9][0-9].json')]
    out = phase3 / f'compare-{max(numbers, default=0) + 1:03d}.json'
    with out.open('x') as stream:
        stream.write(json.dumps(result, indent=1))
    print(out.relative_to(ROOT))


if __name__ == '__main__':
    main()
