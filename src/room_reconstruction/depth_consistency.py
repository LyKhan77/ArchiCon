"""Multi-view depth agreement: how well one frame's depth predicts a neighbour's depth.

Reprojects frame i's depth into frame j (nearest pixel) and compares the projected depth with frame j's own
depth. Reports agreement only; it does not prove absolute accuracy.
"""
import numpy as np


def pair_agreement(depth_i, depth_j, K_i, K_j, w2c_i, w2c_j, mask_i=None, stride=4):
    depth_i, depth_j = np.asarray(depth_i, float), np.asarray(depth_j, float)
    h, w = depth_j.shape
    v, u = np.mgrid[:depth_i.shape[0]:stride, :depth_i.shape[1]:stride]
    d = depth_i[v, u]
    ok = np.isfinite(d) & (d > 0)
    if mask_i is not None:
        ok &= np.asarray(mask_i, bool)[v, u]
    u, v, d = u[ok], v[ok], d[ok]
    E_i = np.vstack([np.asarray(w2c_i, float)[:3], [0, 0, 0, 1]])
    E_j = np.vstack([np.asarray(w2c_j, float)[:3], [0, 0, 0, 1]])
    camera = np.linalg.inv(np.asarray(K_i, float)) @ np.stack([u, v, np.ones_like(u)]).astype(float) * d
    relative = E_j @ np.linalg.inv(E_i)
    projected = relative[:3, :3] @ camera + relative[:3, 3:4]
    z = projected[2]; front = z > 1e-9
    pixels = np.asarray(K_j, float) @ projected
    with np.errstate(divide='ignore', invalid='ignore'):
        uj = np.rint(pixels[0] / pixels[2]); vj = np.rint(pixels[1] / pixels[2])
    inside = front & np.isfinite(uj) & np.isfinite(vj) & (uj >= 0) & (uj < w) & (vj >= 0) & (vj < h)
    target = depth_j[vj[inside].astype(int), uj[inside].astype(int)]
    good = np.isfinite(target) & (target > 0)
    if not good.any():
        return dict(overlap=0.0, median_abs_rel=None, within_5pct=None, median_log_ratio=None, pixels=0)
    projected_depth = z[inside][good]
    rel = (projected_depth - target[good]) / target[good]
    return dict(overlap=float(good.sum() / max(1, len(d))), median_abs_rel=float(np.median(np.abs(rel))),
                within_5pct=float((np.abs(rel) < .05).mean()),
                median_log_ratio=float(np.median(np.log(projected_depth / target[good]))), pixels=int(good.sum()))


def find_revisits(K, w2c, median_depth):
    """Pairs (i, j), i < j, where the camera returns to a place it saw before.

    Thresholds come from the frames themselves: centres within frame i's median depth (it can see the
    same surfaces), path length between them of at least twice that depth (it left and came back), and
    optical axes within frame i's horizontal field of view. One pair per i (its nearest return), then one
    pair per j (its nearest source), so a standing spot on either visit cannot dominate.
    """
    K = np.asarray(K, float); depth = np.asarray(median_depth, float)
    E = np.asarray(w2c, float)[:, :3]
    R, t = E[:, :, :3], E[:, :, 3]
    centres = -np.einsum('nji,nj->ni', R, t)
    axes = R[:, 2, :]  # camera +Z in world coordinates
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]
    distance = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    angle = np.degrees(np.arccos(np.clip(axes @ axes.T, -1, 1)))
    fov = np.degrees(2 * np.arctan(K[:, 0, 2] / K[:, 0, 0]))
    later = np.triu(np.ones(distance.shape, bool), 1)
    ok = (later & (distance <= depth[:, None]) & (path[None] - path[:, None] >= 2 * depth[:, None])
          & (angle <= fov[:, None]) & np.isfinite(distance))
    best = {}
    for i in np.flatnonzero(ok.any(1)):
        candidates = np.flatnonzero(ok[i])
        j = int(candidates[np.argmin(distance[i, candidates])])
        if j not in best or distance[i, j] < distance[best[j], j]:
            best[j] = int(i)
    return sorted((i, j) for j, i in best.items())


def sequence_agreement(depth, K, w2c, gaps=(1, 3, 10), step=3, masks=None, stride=4):
    """Median pair agreement for frames i and i+gap, sampled every `step` frames."""
    result = {}
    for gap in gaps:
        rows = [pair_agreement(depth[i], depth[i + gap], K[i], K[i + gap], w2c[i], w2c[i + gap],
                               None if masks is None else masks[i], stride)
                for i in range(0, len(depth) - gap, step)]
        rows = [row for row in rows if row['median_abs_rel'] is not None]
        if rows:
            result[f'gap{gap}'] = {key: float(np.median([row[key] for row in rows]))
                                   for key in ('overlap', 'median_abs_rel', 'within_5pct')} | dict(pairs=len(rows))
    return result
