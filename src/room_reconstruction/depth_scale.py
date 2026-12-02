"""Per-frame depth scale consistency: one log-scale per frame from overlapping pairs.

Each pair constraint says x_i - x_j = -m, where m is the median log ratio of frame i's reprojected
depth to frame j's own depth; scaling depth i by exp(x_i) makes the two agree. Poses are not changed.
NumPy only. Thresholds come from the constraints' own residual spread.
"""
import numpy as np

from .depth_consistency import pair_agreement

MAD_TO_SIGMA = 1.4826
SIGMAS = 3
NUMERIC_FLOOR = 1e-9  # residuals below this are rounding, not disagreement


def pair_constraints(depth, K, w2c, pairs, min_pixels):
    """Symmetric median log ratio per pair; pairs with too few compared pixels in either direction are skipped."""
    rows = []
    for i, j in pairs:
        forward = pair_agreement(depth[i], depth[j], K[i], K[j], w2c[i], w2c[j])
        backward = pair_agreement(depth[j], depth[i], K[j], K[i], w2c[j], w2c[i])
        if min(forward['pixels'], backward['pixels']) < min_pixels:
            continue
        m = (forward['median_log_ratio'] - backward['median_log_ratio']) / 2
        rows.append(dict(i=int(i), j=int(j), m=float(m), weight=int(forward['pixels'])))
    return rows


def _solve(n, rows):
    used = sorted({key for row in rows for key in (row['i'], row['j'])})
    column = {frame: index for index, frame in enumerate(used)}
    A = np.zeros((len(rows), len(used))); b = np.zeros(len(rows))
    for k, row in enumerate(rows):
        w = np.sqrt(row['weight'])
        A[k, column[row['i']]], A[k, column[row['j']]], b[k] = w, -w, -w * row['m']
    solution = np.linalg.lstsq(A, b, rcond=None)[0] if rows else np.zeros(0)
    x = np.zeros(n)
    if used:
        x[used] = solution - solution.mean()
    return x


def solve_log_scales(n, constraints):
    """Weighted least squares, one robust rejection pass (3 x 1.4826 x MAD of residuals), then a final solve."""
    rows = list(constraints)
    x = _solve(n, rows)
    if not rows:
        return x, dict(used=0, rejected=0, residual_mad=None)
    residuals = np.array([x[r['i']] - x[r['j']] + r['m'] for r in rows])
    mad = float(np.median(np.abs(residuals - np.median(residuals))))
    limit = max(SIGMAS * MAD_TO_SIGMA * mad, NUMERIC_FLOOR)
    keep = [row for row, residual in zip(rows, residuals) if abs(residual) <= limit]
    if len(keep) < len(rows):
        x = _solve(n, keep)
    return x, dict(used=len(keep), rejected=len(rows) - len(keep), residual_mad=mad)


def normalise_scales(depth, K, w2c, revisit_pairs, min_pixels):
    """Scales from neighbour pairs (i, i+1), (i, i+2) and revisit pairs; two passes (solve, re-measure, refine)."""
    depth = np.asarray(depth, float); n = len(depth)
    pairs = sorted({(i, i + g) for g in (1, 2) for i in range(n - g)} | {tuple(p) for p in revisit_pairs})
    total = np.zeros(n); passes = []
    for _ in range(2):
        scaled = depth * np.exp(total)[:, None, None]
        rows = pair_constraints(scaled, K, w2c, pairs, min_pixels)
        x, report = solve_log_scales(n, rows)
        total += x
        passes.append(dict(report, constraints=len(rows)))
    return np.exp(total), dict(pairs=len(pairs), revisit_pairs=len(revisit_pairs), passes=passes)
