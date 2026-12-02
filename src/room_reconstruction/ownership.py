"""Visit-segment ownership in rank order: one surface per area, so revisits do not stack.

Segments are ranked by their median point quality. Going down the rank, a sample is dropped only when a sample a
higher segment already kept lies within `reach` on a surface of the same orientation, and the sample sits off that
surface by more than `tolerance` (the job's consecutive-frame agreement). So every dropped sample has a kept
replacement (no mutual masking), and a floor next to someone else's wall is never dropped for being off the wall.
NumPy/SciPy.
"""
import numpy as np

NEIGHBOURS = 8                        # points that define a local plane
ALIGNED_COS = float(np.cos(np.pi / 4))  # surfaces within 45 degrees count as the same orientation


def segment_rank(segments, quality):
    """Segment ids from best to worst median quality; ties go to the lower id."""
    segments, quality = np.asarray(segments), np.asarray(quality, float)
    ids = np.unique(segments)
    medians = [float(np.median(quality[segments == s])) for s in ids]
    return [int(s) for _, s in sorted(zip((-m for m in medians), ids))]


def local_planes(points, reference, k=NEIGHBOURS, reach=np.inf, values=None):
    """Centroid, unit normal, neighbour count (and the mean of `values` over the found neighbours) of the local plane
    of `reference` around each point."""
    from scipy.spatial import cKDTree
    k = min(k, len(reference))
    distance, index = cKDTree(reference).query(points, k=k, distance_upper_bound=reach)
    distance, index = distance.reshape(len(points), k), index.reshape(len(points), k)
    found = np.isfinite(distance)
    index = np.where(found, index, index[:, :1])  # pad misses with the nearest neighbour
    index = np.where(index >= len(reference), 0, index)
    local = np.asarray(reference)[index]
    centre = local.mean(1)
    centred = local - centre[:, None]
    normal = np.linalg.eigh(np.einsum('nki,nkj->nij', centred, centred))[1][:, :, 0]
    if values is None:
        return centre, normal, found.sum(1)
    return centre, normal, found.sum(1), np.asarray(values)[index].mean(1)


def masked_by(points, kept, reach, tolerance, agree_allowed=True, normals=None, views=None, kept_views=None):
    """True where `points` lie on a kept surface's area: within `reach` of it, same orientation, and off it by more
    than `tolerance` (or at all, when `agree_allowed` is False, as for bridge frames that only fill unowned areas).

    views / kept_views: unit vectors from each sample towards its camera. With them, a surface only counts as the same
    when both were seen from the same side; the two faces of a wall, seen from opposite rooms, are not duplicates."""
    points, kept = np.asarray(points, float), np.asarray(kept, float)
    if len(kept) < 3 or not len(points):
        return np.zeros(len(points), bool)
    if normals is None:
        _, normals, _ = local_planes(points, points)
    if views is not None and kept_views is not None:
        centre, normal, count, seen_from = local_planes(points, kept, reach=reach, values=kept_views)
        same_side = np.sign(np.einsum('ni,ni->n', np.asarray(views, float), normal)) == np.sign(np.einsum('ni,ni->n', seen_from, normal))
    else:
        centre, normal, count = local_planes(points, kept, reach=reach)
        same_side = True
    near = count >= 3
    aligned = (np.abs(np.einsum('ni,ni->n', normal, normals)) >= ALIGNED_COS) & same_side
    off = np.abs(np.einsum('ni,ni->n', points - centre, normal)) > tolerance
    return near & aligned & (off if agree_allowed else True)


def keep_in_rank_order(points, segments, quality, reach, tolerance, views=None):
    """Kept flag per sample, deciding segments from best to worst against what better segments kept."""
    points, segments = np.asarray(points, float), np.asarray(segments)
    views = None if views is None else np.asarray(views, float)
    rank = segment_rank(segments, quality)
    kept = np.zeros(len(points), bool)
    for s in rank:
        mine = np.flatnonzero(segments == s)
        _, normals, _ = local_planes(points[mine], points[mine])
        kept[mine] = ~masked_by(points[mine], points[kept], reach, tolerance, normals=normals,
                                views=None if views is None else views[mine],
                                kept_views=None if views is None else views[kept])
    return kept, rank
