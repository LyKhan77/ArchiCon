#!/usr/bin/env python3
"""LingBot scaffold Phase 3: export the scaffold tour, one world: the scaffold component only, never a separate area.

Calls export_room_tour.execute in-process into phase3-NNN/tour-NNN/, so the experiment stays under
outputs/experiments/. The HTML is built on the laptop with web/build.mjs; `divisor_for_budget` picks the next viewer
divisor when the HTML is over 100 MB. Run on the server with .venv-geometry/bin/python.
"""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))

BUDGET = 100 * 1024 ** 2   # Decision 11: tour HTML at most 100 MB
MIN_DIVISOR, MAX_DIVISOR = 100, 2000  # export_room_tour.viewer_divisor bounds
MARGIN = .95               # aim a little under the budget


def divisor_for_budget(divisor, html_bytes, budget_bytes=BUDGET):
    """Viewer triangles grow with divisor^2 and the HTML with them: scale by sqrt(budget / size), a little under budget.

    Detail adapts both ways (Decision 11): a light HTML gets a finer viewer mesh, a heavy one a coarser mesh.
    """
    if html_bytes > budget_bytes and divisor <= MIN_DIVISOR:
        raise ValueError(f'HTML {html_bytes / 1024 ** 2:.0f} MB over budget at the minimum viewer divisor')
    return min(MAX_DIVISOR, max(MIN_DIVISOR, divisor * math.sqrt(budget_bytes / html_bytes) * MARGIN))


def tour_config(job, job_id, scaffold, bundle, divisor, breaks=(), low_detail=()):
    """export_room_tour config with the scaffold as the only component. Components that failed placement are not shown
    as separate areas: their frames were carried by the LingBot path as bridges (3D Survey Site, one world per video)."""
    return dict(title='Scaffold LingBot · ' + job_id, source=job['input_video'], scope=job.get('scope'),
                components=[scaffold], coverage=bundle.get('coverage', {}), viewer_voxel_divisor=divisor,
                limitations=['Satu dunia: semua frame video ditempatkan dalam satu koordinat; tidak ada area terpisah.',
                             'Satu pemilik per area: kunjungan ulang tidak ditumpuk kecuali terbukti sama.',
                             'Area yang hanya terlihat dari lintasan LingBot belum terverifikasi; posisinya bisa sedikit bergeser.',
                             'Ukuran adalah estimasi; kalibrasi dengan satu panjang referensi.']
                + [f'Jalur tidak pasti antara frame {b["numbers"][0]} dan {b["numbers"][1]} '
                   f'({b["times"][0]:.1f}–{b["times"][1]:.1f} s).' for b in breaks]
                + [f'Bagian {r["times"][0]:.1f}–{r["times"][1]:.1f} s tidak terekam cukup jelas: hanya jalur, tanpa geometri.'
                   for r in low_detail])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--phase3', required=True, type=Path)
    parser.add_argument('--divisor', type=float, default=450)
    args = parser.parse_args(argv)
    from room_reconstruction.pipeline_layout import job_dir
    from export_room_tour import execute
    from scaffold_bridge_depth import next_run_dir
    directory = job_dir(ROOT, args.job); job = json.loads((directory / 'job.json').read_text())
    phase3 = ROOT / args.phase3
    scaffold = json.loads((phase3 / 'component.json').read_text())
    bundle = json.loads((directory / 'bundle.json').read_text())
    fusion = json.loads((phase3 / 'report.json').read_text())
    config = tour_config(job, args.job, scaffold, bundle, args.divisor, fusion.get('path', {}).get('breaks', []),
                         fusion.get('low_detail', {}).get('ranges', []))
    run = next_run_dir(phase3, 'tour')
    (run / 'tour-config.json').write_text(json.dumps(config, indent=1))
    execute(config, run)
    print(run.relative_to(ROOT))


if __name__ == '__main__':
    main()
