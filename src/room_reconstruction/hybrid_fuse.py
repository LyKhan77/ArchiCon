"""Hybrid fusion: ownership fusion of the placed visit segments plus gated bridge frames into one world (S06H_fuse).

Reads the placement poses, each component's S05 depth and S06 coverage masks, and the bridge DA3 depth; integrates
GPU TSDF meshes with the root S06 parameters. Moved from the exp/lingbot-scaffold Phase 3 fusion experiment
(6d1ea7c).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

SAMPLE_STRIDE = 4      # ownership samples every 4th pixel, as the Phase 2 clouds
DEFAULT_NEIGHBOURS = 8  # pipeline multiview_neighbors default, for older S06 reports that do not record it


def point_quality(depth, conf, consistency, median_conf, median_depth):
    """Confident, consistent and close points own an area: (conf / median) x consistency x (median depth / depth)."""
    return (np.asarray(conf, float) / median_conf) * consistency * (median_depth / np.asarray(depth, float))


def all_cameras(lingbot, placed, root, bridge_K, bridge_size, times, bridges):
    """One camera per LingBot frame, by time: the placed pose (root copy first, then the larger component), else the
    LingBot pose in the root world with the root intrinsics. `lingbot` holds root-world c2w for every LingBot frame."""
    counts = {}
    for row in placed:
        counts[row['component']] = counts.get(row['component'], 0) + 1
    best = {}
    for row in placed:
        rank = (row['component'] == root, counts[row['component']])
        if row['frame_id'] not in best or rank > best[row['frame_id']][0]:
            best[row['frame_id']] = (rank, row)
    records = []
    for frame_id in sorted(set(lingbot) | set(best), key=lambda f: (times[f], f)):
        if frame_id in best:
            row = dict(best[frame_id][1]); row['source'] = 'placed'
        else:
            row = dict(frame_id=frame_id, timestamp_seconds=times[frame_id], K=np.asarray(bridge_K).tolist(),
                       image_size=list(bridge_size), source='bridge' if frame_id in bridges else 'lingbot')
            row['c2w'] = lingbot[frame_id]
        row['c2w'] = np.asarray(row['c2w'], float).tolist()
        records.append(row)
    return records


def bridge_model_rows(times, ids, components, root, t, count):
    """Rows of the `count` frames nearest in time to t, one row per frame id (root copy, then the larger component)."""
    sizes = {c: components.count(c) for c in set(components)}
    best = {}
    for k in np.argsort(np.abs(np.asarray(times, float) - t), kind='stable'):
        rank = (components[k] == root, sizes[components[k]])
        if ids[k] not in best:
            if len(best) == count:
                break
            best[ids[k]] = k
        elif rank > (components[best[ids[k]]] == root, sizes[components[best[ids[k]]]]):
            best[ids[k]] = k
    return sorted(best.values(), key=lambda k: (times[k], k))


def model_neighbours(surface_report):
    """Frames nearest in time that form a bridge's model: the multiview_neighbors the root S06 run fused with."""
    return int(surface_report.get('backend', {}).get('multiview_neighbors', DEFAULT_NEIGHBOURS))


def bridge_order(bridge_times, placed_times):
    """Bridge ids nearest in time to a placed frame first, so a chain of accepted bridges grows out from the placed
    world (a bridge far from every placed frame is checked against the bridges accepted next to it)."""
    placed_times = np.asarray(placed_times, float)
    return sorted(bridge_times, key=lambda f: (float(np.min(np.abs(placed_times - bridge_times[f]))), f))


def bridge_model(times, ids, components, root, t, count, accepted):
    """A bridge's model: the `count` frames nearest in time to t among the placed frames (bridge_model_rows) and the
    bridges accepted so far ({frame_id: time}). Returns (placed rows, accepted bridge ids), each by time."""
    pool = [(abs(times[k] - t), 0, k) for k in bridge_model_rows(times, ids, components, root, t, count)]
    pool += [(abs(s - t), 1, f) for f, s in accepted.items()]
    chosen = sorted(pool, key=lambda x: (x[0], x[1], str(x[2])))[:count]
    rows = sorted((k for _, kind, k in chosen if kind == 0), key=lambda k: (times[k], k))
    return rows, sorted((f for _, kind, f in chosen if kind == 1), key=lambda f: (accepted[f], f))


def bridge_accepted(result, reference):
    from room_reconstruction.dense_refine import select_loop_edges
    return bool(select_loop_edges([result], reference))


def bridge_verdict(result, reference, low_detail=False):
    """'accepted' when the bridge registers as well as the placed frames do (bridge_accepted); 'unverified' when it
    overlaps the model too little to test (ICP fitness below the gate's own fitness bound, FITNESS_FRACTION x the median
    reference fitness), as for an area only a demoted group saw; otherwise 'rejected': it overlaps and disagrees."""
    from room_reconstruction.dense_refine import FITNESS_FRACTION
    # No correspondences at all is never a match, even when the placed frames have none either.
    if result['fitness'] > 0 and bridge_accepted(result, reference):
        return 'accepted'
    if result['fitness'] <= 0 or result['fitness'] < FITNESS_FRACTION * float(np.median([r['fitness'] for r in reference])):
        # A frame the camera stage could not register and that holds little detail (capture report rule) keeps only its
        # pose: its depth and carried pose are both guesses, and fusing them made lantai3_part2 chaotic.
        return 'low_detail' if low_detail else 'unverified'
    return 'rejected'


def fused_bridges(bridges):
    """Bridge ids whose depth is fused, in processing order: accepted ones and unverified ones (user decision
    2026-12-04: an area only a demoted group saw keeps its geometry, but only where no kept surface is)."""
    return [fid for fid, (verdict, _) in bridges.items() if verdict in ('accepted', 'unverified')]


def frames_by_source(records, bridge_rows):
    """Cameras by where their geometry comes from: placed, bridge accepted, bridge unverified, or pose only."""
    verdicts = {row['frame_id']: row['verdict'] for row in bridge_rows}
    counts = dict(placed=0, bridge_accepted=0, bridge_unverified=0, pose_only=0, low_detail=0)
    for record in records:
        verdict = verdicts.get(record['frame_id'])
        key = 'placed' if record['source'] == 'placed' else ('bridge_' + verdict if verdict in ('accepted', 'unverified')
                                                             else 'low_detail' if verdict == 'low_detail' else 'pose_only')
        counts[key] += 1
    return counts


def low_detail_ranges(times, flags):
    """Runs of consecutive cameras (tour order) whose frames keep only their pose for low detail: times and frame count."""
    ranges, start = [], None
    for k, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            ranges.append(dict(times=[round(float(times[start]), 2), round(float(times[k - 1]), 2)], frames=k - start))
            start = None
    return ranges


def registered_frames(depth_runs):
    """Frame ids any COLMAP component registered (every S05 depth run), placed or not."""
    ids = set()
    for run in depth_runs.values():
        ids |= {a['frame_id'] for a in json.loads((Path(run) / 'report.json').read_text())['artifacts']}
    return ids


def path_breaks(times, centres, speed):
    """Indices k where the camera path jumps: |c[k+1] - c[k]| beyond `speed` (the job's fastest in-group camera
    speed, Phase 2 `continuity_speed`) x (time gap + median positive frame interval), the bound the Phase 2
    continuity check uses."""
    dt = np.diff(np.asarray(times, float))
    step = np.linalg.norm(np.diff(np.asarray(centres, float), axis=0), axis=1)
    bound = speed * (dt + float(np.median(dt[dt > 0])))
    return np.flatnonzero(step > bound).tolist()


def carry_from_trusted(t, lingbot_c2w, trusted, lingbot, scale):
    """Bridge pose carried by LingBot motion from the trusted frames nearest before and after it in time (blended as in
    hybrid_bridges.blend_bridge_pose). Trusted frames are placed frames and bridges ICP has accepted, so an
    accepted bridge's correction carries over to its neighbours instead of leaving them behind (workshop: a +2 unit
    correction next to an uncorrected neighbour broke the path). `trusted`: {frame_id: (time, root c2w)}."""
    from room_reconstruction.hybrid_bridges import blend_bridge_pose
    before = max((f for f in trusted if trusted[f][0] <= t), key=lambda f: trusted[f][0], default=None)
    after = min((f for f in trusted if trusted[f][0] >= t), key=lambda f: trusted[f][0], default=None)
    sides = [None if f is None else (trusted[f][0], lingbot[f], trusted[f][1]) for f in (before, after)]
    return blend_bridge_pose(lingbot_c2w, t, *sides, scale)


def path_report(frame_ids, times, centres, speed):
    """Path summary over the cameras in tour order: the largest step with its bound, and every break (path_breaks) with
    frame ids, 1-based tour frame numbers and times, so the tour can name where the traversal is uncertain."""
    times, centres = np.asarray(times, float), np.asarray(centres, float)
    dt = np.diff(times); median_dt = float(np.median(dt[dt > 0]))
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    worst = int(np.argmax(steps))
    def entry(k):
        return dict(frames=[frame_ids[k], frame_ids[k + 1]], numbers=[k + 1, k + 2], times=[round(float(times[k]), 2), round(float(times[k + 1]), 2)],
                    step=round(float(steps[k]), 4), bound=round(speed * (dt[k] + median_dt), 4))
    return dict(continuity_speed=speed, max_step=round(float(steps[worst]), 4), bound_at_max=round(speed * (dt[worst] + median_dt), 4),
                breaks=[entry(k) for k in path_breaks(times, centres, speed)])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def full(E):
    out = np.eye(4); out[:3] = np.asarray(E, float)[:3]
    return out


def world_points(depth, K, w2c, mask):
    v, u = np.nonzero(mask)
    z = depth[v, u]
    camera = np.linalg.inv(np.asarray(K, float)) @ np.stack([u, v, np.ones(len(u))]) * z
    c2w = np.linalg.inv(full(w2c))
    return (c2w[:3, :3] @ camera + c2w[:3, 3:4]).T


class Frames:
    """Phase 2 rows with their S05 depth (scaled into the root world), S06 coverage mask and refined pose."""

    def __init__(self, poses, depth_runs, surface_runs):
        self.ids = [str(x) for x in poses['frame_ids']]
        self.components = [str(x) for x in poses['component']]
        self.segments, self.scale, self.w2c = poses['segment'], poses['depth_scale'], poses['w2c_refined']
        self.depth_runs, self.surface_runs, self.files = {}, {}, {}
        for cid in sorted(set(self.components)):
            depth_run = Path(depth_runs[cid])
            self.depth_runs[cid], self.surface_runs[cid] = depth_run, Path(surface_runs[cid])
            for artifact in json.loads((depth_run / 'report.json').read_text())['artifacts']:
                self.files[(cid, artifact.get('frame_id') or Path(artifact['file']).stem)] = depth_run / artifact['file']

    def __len__(self):
        return len(self.ids)

    def load(self, k):
        cid, fid = self.components[k], self.ids[k]
        with np.load(self.files[(cid, fid)]) as z:
            frame = dict(depth=z['depth'].astype(np.float32) * np.float32(self.scale[k]), conf=z['conf'],
                         processed_rgb=z['processed_rgb'], K=z['K'], w2c=full(self.w2c[k]))
        with np.load(self.surface_runs[cid] / 'filtered' / f'{fid}.npz') as z:
            frame['coverage'] = z['coverage_mask']
        return frame


def consistency(frames):
    """Per-row within-5% agreement with the nearest-in-time row of the same component, and the job's gap-1 error."""
    from room_reconstruction.depth_consistency import pair_agreement
    within, errors = np.full(len(frames), np.nan), []
    for cid in sorted(set(frames.components)):
        rows = [k for k in range(len(frames)) if frames.components[k] == cid]  # Phase 2 rows are sorted by time
        loaded = {}
        for a, b in zip(rows[:-1], rows[1:]):
            for k in (a, b):
                loaded.setdefault(k, frames.load(k))
            fa, fb = loaded[a], loaded[b]
            result = pair_agreement(fa['depth'], fb['depth'], fa['K'], fb['K'], fa['w2c'], fb['w2c'])
            if result['within_5pct'] is not None:
                within[a] = result['within_5pct']
                within[b] = result['within_5pct'] if np.isnan(within[b]) else within[b]
                errors.append(result['median_abs_rel'])
            loaded.pop(a)
    median = float(np.nanmedian(within))
    return np.where(np.isnan(within), median, within), float(np.median(errors))


def block_mask(shape, pixels, ok):
    """Full-resolution mask from per-sample decisions: each sample decides its SAMPLE_STRIDE block; blocks without a
    sample stay allowed."""
    grid = np.ones((-(-shape[0] // SAMPLE_STRIDE), -(-shape[1] // SAMPLE_STRIDE)), bool)
    grid[pixels[0] // SAMPLE_STRIDE, pixels[1] // SAMPLE_STRIDE] = ok
    return np.repeat(np.repeat(grid, SAMPLE_STRIDE, 0), SAMPLE_STRIDE, 1)[:shape[0], :shape[1]]


def sample_pixels(mask):
    grid = np.zeros_like(mask); grid[::SAMPLE_STRIDE, ::SAMPLE_STRIDE] = True
    return np.nonzero(grid & mask)


def collect_samples(frames, within):
    """Stride-4 samples of every row inside its coverage mask: world points, rows, pixels, segments, point quality and
    unit view vectors (towards the row's camera)."""
    points, segments, depths, confs, rows, pixels, views = [], [], [], [], [], [], []
    for k in range(len(frames)):
        frame = frames.load(k)
        v, u = sample_pixels(frame['coverage'] & np.isfinite(frame['depth']) & (frame['depth'] > 0))
        mask = np.zeros_like(frame['coverage']); mask[v, u] = True
        world = world_points(frame['depth'], frame['K'], frame['w2c'], mask)
        towards = np.linalg.inv(full(frame['w2c']))[:3, 3] - world
        points.append(world); pixels.append((v, u)); views.append(towards / np.linalg.norm(towards, axis=1, keepdims=True))
        depths.append(frame['depth'][mask]); confs.append(frame['conf'][mask])
        segments.append(np.full(mask.sum(), frames.segments[k])); rows.append(np.full(mask.sum(), k))
    points, segments, depths, confs, rows, views = map(np.concatenate, (points, segments, depths, confs, rows, views))
    median_depth, median_conf = float(np.median(depths)), float(np.median(confs))
    return dict(points=points, rows=rows, pixels=pixels, segments=segments, views=views, median_depth=median_depth,
                quality=point_quality(depths, confs, within[rows], median_conf, median_depth))


def own(samples, eligible, tolerance, reach):
    """Rank-order ownership among `eligible` samples (those free space did not remove): kept flags and a report.
    Ineligible samples are neither kept nor allowed to mask anyone, so a removed floater takes nothing with it."""
    from scipy.spatial import cKDTree
    from room_reconstruction.ownership import keep_in_rank_order
    index = np.flatnonzero(eligible)
    kept = np.zeros(len(samples['points']), bool)
    kept_eligible, rank = keep_in_rank_order(samples['points'][index], samples['segments'][index],
                                             samples['quality'][index], reach, tolerance, samples['views'][index])
    kept[index] = kept_eligible
    dropped = index[~kept_eligible]
    distance = cKDTree(samples['points'][kept]).query(samples['points'][dropped])[0] if len(dropped) else np.zeros(0)
    segments = samples['segments']
    report = dict(tolerance=tolerance, reach=reach, samples=len(kept), eligible_fraction=round(float(np.mean(eligible)), 4),
                  kept_fraction=round(float(kept.mean()), 4), rank=rank,
                  kept_per_segment={str(s): round(float(kept[segments == s].mean()), 4) for s in rank},
                  dropped_without_replacement_within_reach=int((distance > reach).sum()),
                  median_depth=samples['median_depth'])
    return kept, report


def hole_metrics(owned, control, voxel, sdf_trunc, up, sample=300000):
    """How much of the control surface the owned mesh still covers, and the top-down columns (4 voxels wide) it lost,
    so holes are measured, not only stacking."""
    from scipy.spatial import cKDTree
    c, o = np.asarray(control.vertices), np.asarray(owned.vertices)
    pick = np.random.default_rng(0).choice(len(c), min(sample, len(c)), replace=False)
    distance, _ = cKDTree(o).query(c[pick])
    x = np.cross(up, [1., 0, 0]); x /= np.linalg.norm(x); y = np.cross(up, x)
    def columns(v):
        return set(map(tuple, np.floor(np.c_[v @ x, v @ y] / (4 * voxel)).astype(int)))
    before, after = columns(c), columns(o)
    return dict(covered_within_2_voxels=round(float((distance <= 2 * voxel).mean()), 4),
                covered_within_sdf_trunc=round(float((distance <= sdf_trunc).mean()), 4),
                topdown_columns_lost=round(len(before - after) / max(len(before), 1), 4), column_size=4 * voxel)
