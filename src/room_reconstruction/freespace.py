"""Global free-space check: drop depth that other views see straight through (floaters in the walkway).

A sample from frame i is projected into every other frame j. If j observes a surface further than the sample by more
than `margin`, j has seen through the sample's position (a free vote); if j observes it within `margin`, j supports it;
if j observes something nearer, the sample is hidden from j (no vote). A sample with more free than support votes is
seen through. The S06 filter only compares nearby-in-time frames of one component; this covers every frame. NumPy.
"""
import numpy as np


def visibility_votes(points, frames, cameras, margin, relative=0.0):
    """Free and support vote counts per point; cameras: dicts with K (3x3), w2c (3x4/4x4) and depth (HxW, NaN/0 =
    unobserved). frames[i] is the index of the camera the point came from; that camera never votes on it.
    The agreement band is max(margin, relative x observed depth), since depth error grows with distance."""
    points, frames = np.asarray(points, float), np.asarray(frames)
    free, support = np.zeros(len(points), int), np.zeros(len(points), int)
    for j, camera in enumerate(cameras):
        E = np.asarray(camera['w2c'], float)[:3]
        z_points = points @ E[:, :3].T + E[:, 3]
        z = z_points[:, 2]
        ahead = (z > 0) & (frames != j)
        pixel = z_points[ahead] @ np.asarray(camera['K'], float).T
        # Pixel centres sit at integer coordinates (as in world_points): round, do not floor.
        u = np.rint(pixel[:, 0] / pixel[:, 2]).astype(np.int64); v = np.rint(pixel[:, 1] / pixel[:, 2]).astype(np.int64)
        depth = np.asarray(camera['depth'])
        inside = (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
        index = np.flatnonzero(ahead)[inside]
        observed = depth[v[inside], u[inside]]
        valid = np.isfinite(observed) & (observed > 0)
        index, observed, zi = index[valid], observed[valid], z[index[valid]]
        band = np.maximum(margin, relative * observed)
        free[index[zi < observed - band]] += 1
        support[index[np.abs(zi - observed) <= band]] += 1
    return free, support


def seen_through(free, support):
    return np.asarray(free) > np.asarray(support)
