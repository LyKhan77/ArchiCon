"""Stacked-surface measure: how often a camera ray meets a second front-facing surface just behind the first.

Doubled walls from misaligned visits face the camera twice; the back side of a wall or object faces away and is not
counted. Open3D RaycastingScene on the CPU.
"""
import numpy as np


def stacking_fraction(vertices, triangles, cameras, limit, stride=8):
    """Fraction of front-facing first hits that have a front-facing second hit within `limit` behind them.

    cameras: dicts with K (3x3), c2w (4x4, OpenCV axes, +z forward) and size (width, height), in mesh coordinates.
    """
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)), o3d.core.Tensor(np.asarray(triangles, np.uint32)))
    origins, directions = [], []
    for camera in cameras:
        width, height = camera['size']
        v, u = np.mgrid[.5:height:stride, .5:width:stride]
        rays = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 1) @ np.linalg.inv(np.asarray(camera['K'], float)).T
        c2w = np.asarray(camera['c2w'], float)
        world = rays @ c2w[:3, :3].T
        directions.append(world / np.linalg.norm(world, axis=1, keepdims=True))
        origins.append(np.broadcast_to(c2w[:3, 3], world.shape))
    origin, direction = np.concatenate(origins), np.concatenate(directions)

    def cast(start):
        hit = scene.cast_rays(o3d.core.Tensor(np.c_[start, direction].astype(np.float32)))
        t = hit['t_hit'].numpy().astype(float); normal = hit['primitive_normals'].numpy().astype(float)
        return t, np.isfinite(t) & (np.einsum('ni,ni->n', normal, direction) < 0)

    first, front = cast(origin)
    step = limit / 100  # start the second cast just past the first surface
    second, front_second = cast(origin + direction * (np.where(np.isfinite(first), first, 0) + step)[:, None])
    stacked = front & front_second & (second + step <= limit)
    hits = int(front.sum())
    return dict(rays=len(direction), front_hits=hits, stacked=int(stacked.sum()),
                fraction=float(stacked.sum() / hits) if hits else None)


def floater_fraction(vertices, triangles, cameras, margin, stride=8):
    """Per camera: the fraction of its observed pixels whose ray meets the mesh more than `margin` before the depth the
    camera itself observed there (geometry floating in front of the view, e.g. in a walkway).

    cameras: dicts with K, c2w (OpenCV, mesh coordinates) and depth (H x W z-depth; NaN/0 = unobserved).
    """
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)), o3d.core.Tensor(np.asarray(triangles, np.uint32)))
    result = []
    for camera in cameras:
        depth = np.asarray(camera['depth'], float)
        v, u = np.mgrid[stride // 2:depth.shape[0]:stride, stride // 2:depth.shape[1]:stride]
        z = depth[v, u]; seen = np.isfinite(z) & (z > 0)
        if not seen.any():
            result.append(None); continue
        rays = np.stack([u[seen] + .5, v[seen] + .5, np.ones(seen.sum())], 1) @ np.linalg.inv(np.asarray(camera['K'], float)).T
        c2w = np.asarray(camera['c2w'], float)
        world = rays @ c2w[:3, :3].T; length = np.linalg.norm(world, axis=1)
        hit = scene.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(c2w[:3, 3], world.shape), world / length[:, None]]
                                              .astype(np.float32)))['t_hit'].numpy()
        result.append(float(((z[seen] * length - hit) > margin).mean()))
    return result
