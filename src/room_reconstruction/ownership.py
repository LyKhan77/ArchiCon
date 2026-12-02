"""Visit-segment ownership of a coarse 3D grid: one owner per area, so revisits do not stack.

Each cell belongs to the segment with the largest summed point quality. Another segment may integrate there only
when its points are proven to lie within the job's own consecutive-frame tolerance of the owner's points.
Cells nobody observed have no owner. Cells are dict keys `(i, j, k)` at the API; work is vectorised on int64 codes.
"""
import numpy as np

_BITS = 21
_OFFSET = 1 << (_BITS - 1)
NONE = np.iinfo(np.int64).min  # owner code of a cell nobody observed
NEIGHBOURS = 8  # points that define the owner's local plane


def cell_index(points, cell):
    return np.floor(np.asarray(points, float) / float(cell)).astype(np.int64)


def _code(cells):
    c = np.asarray(cells, np.int64).reshape(-1, 3) + _OFFSET
    if (c < 0).any() or (c >= 1 << _BITS).any():
        raise ValueError('Scene spans more than 2^21 cells per axis')
    return (c[:, 0] << (2 * _BITS)) | (c[:, 1] << _BITS) | c[:, 2]


def _decode(code):
    mask = (1 << _BITS) - 1
    return (int(code >> (2 * _BITS)) - _OFFSET, int((code >> _BITS) & mask) - _OFFSET, int(code & mask) - _OFFSET)


def assign_owners(cells, segments, quality):
    """Cell -> segment with the largest summed quality; ties go to the lower segment id."""
    codes, segments = _code(cells), np.asarray(segments, np.int64)
    pairs, inverse = np.unique(np.c_[codes, segments], axis=0, return_inverse=True)
    totals = np.zeros(len(pairs)); np.add.at(totals, inverse.ravel(), np.asarray(quality, float))
    order = np.lexsort((pairs[:, 1], -totals, pairs[:, 0]))  # per cell: highest total, then lowest segment
    first = order[np.r_[True, pairs[order, 0][1:] != pairs[order, 0][:-1]]]
    return {_decode(code): int(segment) for code, segment in pairs[first]}


def claims(cells, segments, quality):
    """Per sample: the mean quality of its segment in its cell, the strength of its claim on that area.

    A mean, not a sum: a cell its segment only grazes at an edge must not lose its claim for sampling fewer points.
    """
    codes, segments = _code(cells), np.asarray(segments, np.int64)
    _, inverse = np.unique(np.c_[codes, segments], axis=0, return_inverse=True)
    inverse = inverse.ravel()
    totals = np.zeros(inverse.max() + 1 if len(codes) else 0); np.add.at(totals, inverse, np.asarray(quality, float))
    return totals[inverse] / np.bincount(inverse)[inverse]


def conflicts(points, segments, claim, samples, sample_segments, sample_claims, reach, tolerance):
    """True where a point lies off another segment's surface (point-to-plane distance above `tolerance`) within
    `reach`, and that segment's local claim is stronger (ties go to the lower segment id).

    Cells alone leak an offset layer wherever it crosses into a cell its owner never sampled (about offset / cell of
    it); this per-point test masks such a layer whatever the grid phase.
    """
    from scipy.spatial import cKDTree
    points, segments, claim = np.asarray(points, float), np.asarray(segments, np.int64), np.asarray(claim, float)
    samples, sample_segments = np.asarray(samples, float), np.asarray(sample_segments, np.int64)
    sample_claims = np.asarray(sample_claims, float)
    hit = np.zeros(len(points), bool)
    for other in np.unique(sample_segments):
        own = np.flatnonzero(sample_segments == other)
        if len(own) < 3:
            continue
        test = np.flatnonzero((segments != other) & ~hit)
        if not len(test):
            continue
        k = min(NEIGHBOURS, len(own))
        distance, index = cKDTree(samples[own]).query(points[test], k=k, distance_upper_bound=reach)
        distance, index = distance.reshape(len(test), k), index.reshape(len(test), k)
        near = np.isfinite(distance).sum(1) >= 3
        if not near.any():
            continue
        test, index, distance = test[near], index[near], distance[near]
        found = np.isfinite(distance)
        index = np.where(found, index, index[:, :1])  # pad misses with the nearest neighbour
        local = samples[own][index]
        centred = local - local.mean(1, keepdims=True)
        normal = np.linalg.eigh(np.einsum('nki,nkj->nij', centred, centred))[1][:, :, 0]
        off = np.abs(np.einsum('ni,ni->n', points[test] - local.mean(1), normal)) > tolerance
        strength = np.where(found, sample_claims[own][index], -np.inf).max(1)
        stronger = (strength > claim[test]) | ((strength == claim[test]) & (other < segments[test]))
        hit[test[off & stronger]] = True
    return hit


def _owner_lookup(owners):
    if not owners:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    codes = _code(list(owners)); values = np.array(list(owners.values()), np.int64)
    order = np.argsort(codes)
    return codes[order], values[order]


def _owner_of(codes, table):
    keys, values = table
    result = np.full(len(codes), NONE)
    if len(keys):
        position = np.clip(np.searchsorted(keys, codes), 0, len(keys) - 1)
        hit = keys[position] == codes
        result[hit] = values[position[hit]]
    return result


def shared_cells(points, cells, segments, owners, tolerance):
    """(cell, segment) pairs where a non-owner's median distance to the owner's surface is within `tolerance`.

    The distance is point-to-plane against the owner's local plane (its NEIGHBOURS nearest points), so sampling
    density does not read as disagreement.
    """
    from scipy.spatial import cKDTree
    points, segments = np.asarray(points, float), np.asarray(segments, np.int64)
    codes = _code(cells); owner = _owner_of(codes, _owner_lookup(owners))
    result = set()
    for o in np.unique(owner):
        foreign = np.flatnonzero((owner == o) & (segments != o))
        if not len(foreign):
            continue
        own = points[segments == o]
        _, index = cKDTree(own).query(points[foreign], k=min(NEIGHBOURS, len(own)))
        local = own[np.asarray(index).reshape(len(foreign), -1)]
        centred = local - local.mean(1, keepdims=True)
        normal = np.linalg.eigh(np.einsum('nki,nkj->nij', centred, centred))[1][:, :, 0]
        distance = np.abs(np.einsum('ni,ni->n', points[foreign] - local.mean(1), normal))
        pairs, inverse = np.unique(np.c_[codes[foreign], segments[foreign]], axis=0, return_inverse=True)
        order = np.argsort(inverse.ravel(), kind='stable')
        groups = np.split(distance[order], np.cumsum(np.bincount(inverse.ravel(), minlength=len(pairs)))[:-1])
        for (code, segment), values in zip(pairs, groups):
            if np.median(values) <= tolerance:
                result.add((_decode(code), int(segment)))
    return result


def allowed(points, segment, cell, owners, shared, unowned_only=False):
    """Integration mask for `points` of `segment`: unowned cells, own cells and proven-shared cells."""
    codes = _code(cell_index(points, cell))
    owner = _owner_of(codes, _owner_lookup(owners))
    unowned = owner == NONE
    if unowned_only:
        return unowned
    mine = {code for code in (_code([key])[0] for key, s in shared if s == segment)}
    return unowned | (owner == segment) | np.isin(codes, np.fromiter(mine, np.int64, len(mine)))
