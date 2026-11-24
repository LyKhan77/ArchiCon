"""Continuity metrics for comparing camera reconstruction attempts; read-only, no quality acceptance."""
import numpy as np


def _speed_spike(rows):
    """Largest step speed over the component's median step speed; None when unmeasurable."""
    rows = sorted(rows, key=lambda row: (row['timestamp_seconds'], row['frame_id']))
    steps = []
    for a, b in zip(rows, rows[1:]):
        dt = b['timestamp_seconds'] - a['timestamp_seconds']
        if dt > 0:
            distance = np.linalg.norm(np.asarray(b['c2w'])[:3, 3] - np.asarray(a['c2w'])[:3, 3])
            steps.append((distance / dt, a['timestamp_seconds']))
    if not steps:
        return None
    median = float(np.median([speed for speed, _ in steps]))
    if median <= 0:
        return None
    speed, at = max(steps)
    return round(speed / median, 3), float(at)


def continuity_metrics(frames, components, cameras):
    times = {row['frame_id']: row['timestamp_seconds'] for row in frames}
    accepted = [row for row in components if row['accepted']]
    largest, spike, skipped, residuals = None, None, [], {}
    for row in accepted:
        cid, stamps = row['component_id'], [times[i] for i in row['frame_ids'] if i in times]
        quality = row.get('quality') or {}
        residuals[cid] = {'median': quality.get('median_native_pixels'), 'p95': quality.get('p95_native_pixels')}
        if stamps and (largest is None or len(row['frame_ids']) > largest['frames']):
            largest = {'component_id': cid, 'frames': len(row['frame_ids']), 'start_seconds': min(stamps),
                       'end_seconds': max(stamps), 'span_seconds': round(max(stamps) - min(stamps), 3)}
        measured = _speed_spike(cameras.get(cid) or [])
        if measured is None:
            skipped.append(cid)
        elif spike is None or measured[0] > spike['ratio']:
            spike = {'component_id': cid, 'ratio': measured[0], 'at_seconds': measured[1]}
    return {'world_count': len(accepted),
            'registered_accepted': len({i for row in accepted for i in row['frame_ids']}),
            'largest_world': largest, 'residuals': residuals, 'speed_spike': spike,
            'speed_skipped': sorted(skipped),
            'speed_scope': 'Per-component max/median step speed; components are unscaled, only ratios compare'}


def splits_closed(baseline, candidate, pairs):
    """A split closes when one accepted candidate component holds frames exclusive to each side.

    Baseline models may share boundary frames, so a shared frame alone never proves a merge.
    """
    members = {row['component_id']: set(row['frame_ids']) for row in baseline}
    result = []
    for a, b in pairs:
        joined = None
        if a in members and b in members:
            only_a, only_b = members[a] - members[b], members[b] - members[a]
            joined = next((row['component_id'] for row in candidate if row['accepted']
                           and only_a & set(row['frame_ids']) and only_b & set(row['frame_ids'])), None)
        result.append({'pair': [a, b], 'closed': joined is not None, 'component_id': joined})
    return result
