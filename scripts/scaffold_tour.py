#!/usr/bin/env python3
"""LingBot scaffold Phase 3: export the scaffold tour (scaffold component + components that failed placement).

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
    separate = [row for row in bundle['components'] if row['id'] not in scaffold['source_component_ids']]
    config = dict(title='Scaffold LingBot · ' + args.job, source=job['input_video'], scope=job.get('scope'),
                  components=[scaffold] + separate, coverage=bundle.get('coverage', {}), viewer_voxel_divisor=args.divisor,
                  limitations=['Eksperimen scaffold LingBot: komponen COLMAP ditempatkan dalam satu world lewat lintasan LingBot.',
                               'Satu pemilik per area: kunjungan ulang tidak ditumpuk kecuali terbukti sama.',
                               'Komponen terpisah gagal penempatan dan tetap di koordinatnya sendiri.'])
    run = next_run_dir(phase3, 'tour')
    (run / 'tour-config.json').write_text(json.dumps(config, indent=1))
    execute(config, run)
    print(run.relative_to(ROOT))


if __name__ == '__main__':
    main()
