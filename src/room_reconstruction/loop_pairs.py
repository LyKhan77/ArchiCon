"""Long-range loop pairs a continuity camera run adds, for the user's manual same-place check."""
from __future__ import annotations

from collections import defaultdict
import math


def _median(values):
    values = sorted(values)
    if not values:
        return 0.0
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def long_range_pairs(points, times, centers, axes, baseline, *, min_gap=20.0, bucket=5.0, limit=8):
    """Best pair per (bucket, bucket) cell among frames >= min_gap apart that share 3D points
    and were not already in the same baseline area; cells ranked by their total shared points."""
    ids = sorted(points, key=lambda f: (times[f], f))
    step = _median([math.dist(centers[a], centers[b]) for a, b in zip(ids, ids[1:])]) or 1.0
    best, total = {}, defaultdict(int)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if times[b] - times[a] < min_gap:
                continue
            if a in baseline and b in baseline and baseline[a] == baseline[b]:
                continue
            shared = len(points[a] & points[b])
            if not shared:
                continue
            key = (math.floor(times[a] / bucket), math.floor(times[b] / bucket))
            total[key] += shared
            if shared > best.get(key, (0,))[0]:
                best[key] = (shared, a, b)
    rows = []
    for key in sorted(total, key=lambda k: (-total[k], k))[:limit]:
        shared, a, b = best[key]
        dot = sum(x * y for x, y in zip(axes[a], axes[b])) / (math.hypot(*axes[a]) * math.hypot(*axes[b]))
        rows.append(dict(a=dict(frame_id=a, t=times[a]), b=dict(frame_id=b, t=times[b]), shared=shared,
                         bucket_shared=total[key], angle_degrees=math.degrees(math.acos(max(-1.0, min(1.0, dot)))),
                         distance_steps=math.dist(centers[a], centers[b]) / step))
    return rows


def coverage_diff(times, baseline, continuity):
    """Frames/areas before and after, plus time ranges registered in the baseline but not in the continuity run."""
    lost, current = [], None
    for frame in sorted(times, key=lambda f: (times[f], f)):
        missing = frame in baseline and frame not in continuity
        if missing and current is None:
            current = dict(start=times[frame], end=times[frame])
        elif missing:
            current['end'] = times[frame]
        elif current:
            lost.append(current)
            current = None
    if current:
        lost.append(current)
    return dict(baseline=dict(frames=len(baseline), areas=len(set(baseline.values()))),
                continuity=dict(frames=len(continuity), areas=len(set(continuity.values()))), lost=lost)
