"""Hybrid tour: limitation lines for the one fused world and the viewer divisor that fits the HTML budget (S07).

Moved from the exp/lingbot-scaffold Phase 3 tour experiment (6d1ea7c).
"""
import math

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


SHOWN = 10  # ranges listed in the tour; the fusion report keeps all of them


def break_lines(breaks):
    """One limitation line for the path breaks: adjacent breaks merge into frame ranges, the ranges with the most breaks
    come first, and at most SHOWN are listed (lantai3_part2 had 82 breaks)."""
    ranges = []
    for b in sorted(breaks, key=lambda b: b['numbers'][0]):
        if ranges and b['numbers'][0] <= ranges[-1]['numbers'][1] + 1:
            ranges[-1].update(numbers=[ranges[-1]['numbers'][0], b['numbers'][1]], times=[ranges[-1]['times'][0], b['times'][1]],
                              count=ranges[-1]['count'] + 1)
        else:
            ranges.append(dict(numbers=list(b['numbers']), times=list(b['times']), count=1))
    if not ranges:
        return []
    if len(ranges) == 1 and ranges[0]['count'] == 1:
        r = ranges[0]
        return [f'Jalur tidak pasti antara frame {r["numbers"][0]} dan {r["numbers"][1]} ({r["times"][0]:.1f}–{r["times"][1]:.1f} s).']
    ranges.sort(key=lambda r: (-r['count'], r['numbers'][0]))
    listed = ', '.join(f'{r["numbers"][0]}–{r["numbers"][1]} ({r["times"][0]:.1f}–{r["times"][1]:.1f} s)' for r in ranges[:SHOWN])
    rest = len(ranges) - SHOWN
    return [f'Jalur tidak pasti di frame {listed}' + (f'; dan {rest} lainnya.' if rest > 0 else '.')]


def low_detail_lines(low_detail):
    """Low-detail stretches, longest first, at most SHOWN lines plus a count of the rest."""
    ordered = sorted(low_detail, key=lambda r: (-(r['times'][1] - r['times'][0]), r['times'][0]))
    lines = [f'Bagian {r["times"][0]:.1f}–{r["times"][1]:.1f} s tidak terekam cukup jelas: hanya jalur, tanpa geometri.'
             for r in ordered[:SHOWN]]
    return lines + ([f'Dan {len(ordered) - SHOWN} bagian pendek lain tanpa geometri.'] if len(ordered) > SHOWN else [])



WORLD_LINES = ['Satu dunia: semua frame video ditempatkan dalam satu koordinat; tidak ada area terpisah.',
               'Satu pemilik per area: kunjungan ulang tidak ditumpuk kecuali terbukti sama.',
               'Area yang hanya terlihat dari lintasan LingBot belum terverifikasi; posisinya bisa sedikit bergeser.',
               'Ukuran adalah estimasi; kalibrasi dengan satu panjang referensi.']


def world_limitations(fuse_report):
    """Tour limitations of the fused world: the fixed lines, then its path breaks and low-detail ranges."""
    return (WORLD_LINES + break_lines(fuse_report['path']['breaks'])
            + low_detail_lines(fuse_report['low_detail']['ranges']))
