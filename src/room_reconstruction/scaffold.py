"""LingBot scaffold: place COLMAP camera components in one world and split the trajectory into visit segments.

Each component is fitted to the continuous LingBot trajectory (Sim3 on camera centres, trimmed by MAD) and
mapped into the largest component's world. A component is accepted only when its residual is within three
times the root component's own residual; others stay separate. NumPy only.
"""
import numpy as np

from .alignment import fit_similarity

MAD_TO_SIGMA = 1.4826
SIGMAS = 3
RELATIVE_FLOOR = 1e-9  # below this, residuals are rounding


def _extent(points):
    return float(np.linalg.norm(np.ptp(np.asarray(points, float), axis=0)))


def trimmed_similarity(source, target):
    """Sim3 source->target; drop residuals above median + 3 robust sigma once and refit."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    fit = fit_similarity(source, target, proper_inputs=True)
    residual = np.linalg.norm(source @ fit[:3, :3].T + fit[:3, 3] - target, axis=1)
    spread = float(np.median(np.abs(residual - np.median(residual))))
    limit = max(np.median(residual) + SIGMAS * MAD_TO_SIGMA * spread, RELATIVE_FLOOR * max(_extent(target), 1.0))
    inliers = residual <= limit
    if not inliers.all():
        fit = fit_similarity(source[inliers], target[inliers], proper_inputs=True)
        residual = np.linalg.norm(source @ fit[:3, :3].T + fit[:3, 3] - target, axis=1)
    return fit, inliers, float(np.sqrt(np.mean(residual[inliers] ** 2)))


def place_components(lingbot, components):
    """Map each component into the root (largest) component's world through the LingBot trajectory."""
    root = max(components, key=lambda cid: (len(components[cid]), cid == 'main'))
    fits, rejected = {}, {}
    for cid, centres in components.items():
        shared = sorted(set(centres) & set(lingbot))
        try:
            source = np.array([centres[k] for k in shared]); target = np.array([lingbot[k] for k in shared])
            S, inliers, rms = trimmed_similarity(source, target)
        except ValueError as exc:
            rejected[cid] = str(exc)
            continue
        fits[cid] = dict(S=S, frames=len(shared), inliers=int(inliers.sum()), rms_rel=rms / max(_extent(target), 1e-12))
    if root not in fits:
        raise ValueError('Root component could not be fitted to the LingBot trajectory: ' + rejected[root])
    limit = max(SIGMAS * fits[root]['rms_rel'], RELATIVE_FLOOR)
    to_root, accepted, candidates = {}, [], {}
    root_inverse = np.linalg.inv(fits[root]['S'])
    for cid, fit in fits.items():
        if cid != root and fit['rms_rel'] > limit:
            rejected[cid] = 'residual'
            candidates[cid] = root_inverse @ fit['S']  # second chance: refinement may still close its junctions
            continue
        to_root[cid] = np.eye(4) if cid == root else root_inverse @ fit['S']
        accepted.append(cid)
    return dict(root=root, to_root=to_root, accepted=accepted, rejected=rejected, candidates=candidates,
                fit={cid: {k: v for k, v in fit.items() if k != 'S'} for cid, fit in fits.items()})


def transform_frame(w2c, S):
    """Apply a Sim3 to a camera: the centre maps by S, the rotation by S's rotation. Depth must be scaled by `scale`."""
    E = np.eye(4); E[:np.asarray(w2c).shape[0]] = np.asarray(w2c, float)
    c2w = np.linalg.inv(E); S = np.asarray(S, float)
    scale = float(np.cbrt(np.linalg.det(S[:3, :3])))
    moved = np.eye(4)
    moved[:3, :3] = (S[:3, :3] / scale) @ c2w[:3, :3]
    moved[:3, 3] = S[:3, :3] @ c2w[:3, 3] + S[:3, 3]
    return np.linalg.inv(moved), scale


def split_segments(centres, labels, median_depth):
    """Visit segments: one per component per path window of 2 x the median viewing depth.

    Components that take alternate frames over the same stretch get one segment each, not one per frame.
    Segment ids follow the first frame of each segment.
    """
    centres = np.asarray(centres, float); labels = np.asarray(labels)
    length = 2 * float(np.nanmedian(median_depth))
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]
    keys = list(zip((path // length).astype(int), labels))
    ids = {}
    for key in keys:
        ids.setdefault(key, len(ids))
    return np.array([ids[key] for key in keys], int)
