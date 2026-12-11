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


def carry_from_trusted(t, lingbot_c2w, trusted, lingbot, scale, unsteady=()):
    """Bridge pose carried by LingBot motion from the trusted frames nearest before and after it in time (blended as in
    hybrid_bridges.blend_bridge_pose). Trusted frames are placed frames and bridges ICP has accepted, so an
    accepted bridge's correction carries over to its neighbours instead of leaving them behind (workshop: a +2 unit
    correction next to an uncorrected neighbour broke the path). `trusted`: {frame_id: (time, root c2w)};
    `unsteady`: placed frames where the LingBot path jumps (hybrid_bridges.gap_anchors)."""
    from room_reconstruction.hybrid_bridges import blend_bridge_pose, gap_anchors
    order = sorted(trusted, key=lambda f: trusted[f][0])
    before, after = [f for f in order if trusted[f][0] <= t][::-1], [f for f in order if trusted[f][0] >= t]
    anchors = gap_anchors(before, after, {f: c2w for f, (_, c2w) in trusted.items()}, lingbot, unsteady)
    sides = [None if f is None else (trusted[f][0], lingbot[f], trusted[f][1]) for f in anchors]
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



def _create(path, text):
    with Path(path).open('x') as stream:  # attempts are immutable
        stream.write(text)


def world_component(root, out, accepted):
    """Tour component of the fused world: workspace-relative paths of its hash-bound files."""
    root, out = Path(root), Path(out)
    return dict(id='world', name='Satu dunia', source_component_ids=list(accepted),
                **{key: str((out / name).relative_to(root)) for key, name in
                   [('mesh', 'world.glb'), ('cameras', 'undistorted/cameras.json'),
                    ('render_manifest', 'render-manifest.json')]})


def fuse_world(workspace, config, runs, out, device):
    """Fuse the placed frames and the gated bridges into one world in `out`; returns the fusion report.

    `config`: hybrid-fuse.json; `runs`: directories of 'place', 'bridges', 'trajectory', 'audit' and 'depth:<cid>',
    'surface:<cid>' for every component in the config. Writes world.glb, undistorted/cameras.json,
    render-manifest.json, component.json and overview.png."""
    import gc
    import time
    import resource
    import open3d as o3d
    import trimesh
    from room_reconstruction.capture_quality import LOW_DETAIL_FRACTION
    from room_reconstruction.dense_refine import frames_cloud, identity_edge, register_segments
    from room_reconstruction.freespace import seen_through, visibility_votes
    from room_reconstruction.hybrid_bridges import lingbot_c2w, plan_bridges
    from room_reconstruction.mesh_audit import TriangleRenderer, double_sided_glb, overview_image
    from room_reconstruction.meshing import fitted_voxel_mesh, integrate_mesh_gpu
    from room_reconstruction.ownership import masked_by
    from room_reconstruction.surface_stacking import floater_fraction, stacking_fraction
    started = time.monotonic()
    workspace, out = Path(workspace), Path(out)

    def rss_log(phase):
        """Peak host RSS so far; the stage log keeps it even when the runner kills the stage."""
        print(f'Peak RSS after {phase}: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2:.2f} GiB', flush=True)
    components = {row['id']: row for row in config['components']}
    depth_runs = {cid: Path(runs['depth:' + cid]) for cid in components}
    surface_runs = {cid: Path(runs['surface:' + cid]) for cid in components}
    place, bridge_dir = Path(runs['place']), Path(runs['bridges'])
    predictions, manifest = Path(runs['trajectory']) / 'predictions.npz', Path(runs['audit']) / 'frame_manifest.json'
    manifest_rows = json.loads(manifest.read_text())['frames']
    with np.load(place / 'poses.npz') as stored:
        poses = dict(stored)
    place_report = json.loads((place / 'report.json').read_text())
    max_distance, voxel = place_report['edges']['max_distance'], place_report['edges']['voxel']
    speed = place_report.get('continuity_speed')
    if speed is None:
        raise ValueError('Placement report has no continuity_speed: no group has two frames apart in time')
    root = place_report['placement']['root']
    frames = Frames(poses, depth_runs, surface_runs)
    parameters = json.loads((surface_runs[root] / 'parameters.json').read_text())['parameters']
    tsdf = {key: parameters[key] for key in ('voxel_length', 'sdf_trunc', 'depth_trunc')}
    neighbours = model_neighbours(json.loads((surface_runs[root] / 'report.json').read_text()))
    within, gap1_error = consistency(frames)
    # A second layer within the TSDF truncation is averaged into one surface (as in control), so only layers further
    # off than sdf_trunc, up to the placement reach, are dropped; a gap-1 tolerance (~7 mm) against ~6 cm DA3 revisit
    # disagreement turned overlaps into scattered 4x4 fragments (phase3-004).
    # Free space runs first, then ownership among the samples it kept (review fix).
    samples = collect_samples(frames, within)
    plan = plan_bridges(poses, place_report, lingbot_c2w(predictions, manifest_rows), manifest_rows, depth_runs)
    times = np.array([plan['times'][f] for f in frames.ids])
    bridges, bridge_rows = {}, []
    artifacts = {a['frame_id']: a for a in json.loads((bridge_dir / 'report.json').read_text())['artifacts']}
    chain = {}  # accepted bridge id -> time: later bridges register against them too (chained model)
    trusted = {f: (plan['times'][f], row['c2w']) for f, row in plan['placed'].items() if f in plan['lingbot']}
    registered = registered_frames(depth_runs)
    detail = float(np.median([plan['rows'][f]['sharpness'] for f in registered if f in plan['rows']]))
    low_detail = {f for f in artifacts if f not in registered
                  and plan['rows'][f].get('sharpness', detail) < LOW_DETAIL_FRACTION * detail}
    for fid in bridge_order({f: plan['times'][f] for f in artifacts}, times):
        with np.load(bridge_dir / artifacts[fid]['file']) as z:
            bridge = dict(depth=z['depth'], processed_rgb=z['processed_rgb'], K=z['K'], w2c=full(z['w2c']))
        near = bridge_model_rows(times, frames.ids, frames.components, root, plan['times'][fid], neighbours)
        loaded = {k: frames.load(k) for k in near}
        def cloud(keys):
            # Lists, not stacks: components may have different DA3 grids.
            return frames_cloud([loaded[k]['depth'] for k in keys], [loaded[k]['K'] for k in keys],
                                [loaded[k]['w2c'] for k in keys], voxel, device)
        # The gate's reference stays the placed frames' own agreement; only the model gains accepted bridges.
        reference = [identity_edge(cloud([k]), cloud([j for j in near if j != k]), max_distance, device) for k in near[:2]]
        group = artifacts[fid].get('group')  # a demoted COLMAP group keeps its rigid pose (hybrid_bridges)
        if not group:
            bridge['w2c'] = np.linalg.inv(carry_from_trusted(plan['times'][fid], plan['lingbot'][fid], trusted, plan['lingbot'],
                                                             plan['scale'], plan['unsteady']))
        rows, chained = bridge_model(times, frames.ids, frames.components, root, plan['times'][fid], neighbours, chain)
        members = [loaded[k] for k in rows] + [bridges[f][1] for f in chained]
        model = frames_cloud([m['depth'] for m in members], [m['K'] for m in members], [m['w2c'] for m in members],
                             voxel, device)
        result = register_segments(frames_cloud(bridge['depth'][None], bridge['K'][None], bridge['w2c'][None], voxel, device),
                                   model, max_distance, device)
        verdict = bridge_verdict(result, reference, low_detail=fid in low_detail)
        accepted = verdict == 'accepted'
        bridge_rows.append(dict(frame_id=fid, accepted=accepted, verdict=verdict, fitness=round(result['fitness'], 3),
                                rmse=round(result['inlier_rmse'], 4), chained=chained,
                                reference_fitness=[round(r['fitness'], 3) for r in reference]))
        if accepted and not group:
            bridge['w2c'] = bridge['w2c'] @ np.linalg.inv(result['transform'])
            chain[fid] = plan['times'][fid]
            trusted[fid] = (plan['times'][fid], np.linalg.inv(bridge['w2c']))
        bridges[fid] = (verdict, bridge)  # unverified keeps its carried pose and stays out of the chain
    for fid, (verdict, bridge) in bridges.items():  # final trusted set: accepted bridges on both sides count
        if verdict != 'accepted' and not artifacts[fid].get('group'):
            bridge['w2c'] = np.linalg.inv(carry_from_trusted(plan['times'][fid], plan['lingbot'][fid], trusted,
                                                             plan['lingbot'], plan['scale'], plan['unsteady']))
    bridge_rows.sort(key=lambda row: plan['times'][row['frame_id']])
    rss_log('bridges')
    # Global free space: drop samples that more other views see through than see (walkway floaters).
    voters = []
    for k in range(len(frames)):
        frame = frames.load(k)
        voters.append(dict(K=frame['K'], w2c=frame['w2c'],
                           depth=np.where(frame['coverage'], frame['depth'], np.nan).astype(np.float32)))
    fused = fused_bridges(bridges)
    bridge_samples = {}
    for fid in fused:
        bridge = bridges[fid][1]
        keep = np.isfinite(bridge['depth']) & (bridge['depth'] > 0) & (bridge['depth'] < tsdf['depth_trunc'])
        v, u = sample_pixels(keep); probe = np.zeros_like(keep); probe[v, u] = True
        world = world_points(bridge['depth'], bridge['K'], bridge['w2c'], probe)
        towards = np.linalg.inv(full(bridge['w2c']))[:3, 3] - world
        bridge_samples[fid] = (keep, (v, u), world, towards / np.linalg.norm(towards, axis=1, keepdims=True))
        bridge['depth'] = np.where(keep, bridge['depth'], np.nan).astype(np.float32)  # one array: voter and TSDF input
        voters.append(dict(K=bridge['K'], w2c=bridge['w2c'], depth=bridge['depth']))
    # A fixed sdf_trunc band (phase3-006): floaters 2.8%, visible no-hit holes 0.5% per camera. A band growing with
    # depth (3 x revisit error, phase3-007) kept 24% floaters; the walkway layers sit within that band of other views.
    relative = 0.0
    free, support = visibility_votes(samples['points'], samples['rows'], voters, tsdf['sdf_trunc'], relative)
    through = seen_through(free, support)
    kept, owned_report = own(samples, ~through, tsdf['sdf_trunc'], max_distance)
    owned_report['gap1_tolerance'] = gap1_error * owned_report['median_depth']
    kept_samples, kept_views = samples['points'][kept], samples['views'][kept]
    decisions = {k: (samples['pixels'][k], kept[samples['rows'] == k]) for k in range(len(frames))}
    bridge_through = {}
    for n, fid in enumerate(fused):
        points = bridge_samples[fid][2]
        f, sup = visibility_votes(points, np.full(len(points), len(frames) + n), voters, tsdf['sdf_trunc'], relative)
        bridge_through[fid] = seen_through(f, sup)
    owned_report['freespace'] = dict(margin=tsdf['sdf_trunc'], relative=relative, dropped_fraction=round(float(through.mean()), 4),
                                     bridge_dropped={fid: round(float(t.mean()), 4) for fid, t in bridge_through.items()})
    rss_log('ownership')
    masked = {}
    def owned_frames():
        masked.clear()  # a retry with larger voxels counts again
        for k in range(len(frames)):
            frame = frames.load(k)
            keep = frame['coverage'] & np.isfinite(frame['depth']) & (frame['depth'] > 0)
            ok = block_mask(keep.shape, *decisions[k])[keep]
            mask = keep.copy(); mask[keep] = ok
            masked.setdefault(int(frames.segments[k]), [0, 0])
            masked[int(frames.segments[k])][0] += int(keep.sum()); masked[int(frames.segments[k])][1] += int(keep.sum() - ok.sum())
            yield frame, mask
        for fid in fused:
            bridge = bridges[fid][1]
            keep, (v, u), points, views = bridge_samples[fid]
            # Bridges come last in rank and only fill areas no kept surface covers (Decision 10).
            clear = ~masked_by(points, kept_samples, max_distance, owned_report['tolerance'], agree_allowed=False,
                               views=views, kept_views=kept_views) \
                & ~bridge_through[fid]
            mask = keep.copy(); mask[keep] = block_mask(keep.shape, (v, u), clear)[keep]
            next(row for row in bridge_rows if row['frame_id'] == fid)['integrated_pixels'] = int(mask.sum())
            yield bridge, mask
    def control_frames():
        for k in range(len(frames)):
            frame = frames.load(k)
            yield frame, frame['coverage']
    def fused_mesh(source):
        return fitted_voxel_mesh(lambda v: integrate_mesh_gpu(source(), device=device, **dict(tsdf, voxel_length=v)),
                                 tsdf['voxel_length'])
    meshes = {}
    # Only the voxels grow for a world too large for Open3D; sdf_trunc, which ownership and free space used, stays.
    meshes['owned'], tsdf['voxel_length'] = fused_mesh(owned_frames)
    rss_log('owned mesh')
    # From here on only the placed frames' depth and the bridges' poses are needed; hundreds of bridges held ~3 GiB
    # through the mesh checks and put a 654-frame video over the runner's 6 GiB host limit.
    bridge_poses = {fid: np.linalg.inv(bridge['w2c']) for fid, (_, bridge) in bridges.items()}
    voters = voters[:len(frames)]
    del samples, bridges, bridge_samples, kept, kept_samples, kept_views, decisions
    gc.collect()
    meshes['control'] = fused_mesh(control_frames)[0]
    rss_log('control mesh')
    cameras = []
    for k in range(len(frames)):
        with np.load(frames.files[(frames.components[k], frames.ids[k])]) as z:
            shape, K = z['depth'].shape, z['K']
        cameras.append(dict(K=K, c2w=np.linalg.inv(full(frames.w2c[k])), size=(shape[1], shape[0])))
    viewers = [dict(camera, depth=voter['depth']) for camera, voter in zip(cameras, voters)]
    mesh_report = {}
    for name, mesh in meshes.items():
        vertices, triangles = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
        floaters = np.array([f if f is not None else np.nan for f in
                             floater_fraction(vertices, triangles, viewers, tsdf['sdf_trunc'])])
        mesh_report[name] = dict(vertices=len(vertices), triangles=len(triangles),
                                 mean_rgb=np.asarray(mesh.vertex_colors).mean(0).round(4).tolist(),
                                 stacking=stacking_fraction(vertices, triangles, cameras, max_distance),
                                 floaters=dict(median=round(float(np.nanmedian(floaters)), 4),
                                               p90=round(float(np.nanpercentile(floaters, 90)), 4),
                                               per_camera=[round(float(f), 3) for f in floaters]))
    up = -np.mean([camera['c2w'][:3, 1] for camera in cameras], 0); up /= np.linalg.norm(up)
    mesh_report['owned']['holes'] = hole_metrics(meshes['owned'], meshes['control'], tsdf['voxel_length'],
                                                 tsdf['sdf_trunc'], up)
    del meshes['control']
    rss_log('mesh checks')
    # Tour component: GLB in the root viewer axes, root-world cameras, render manifest.
    display = np.asarray(json.loads((workspace / components[root]['render_manifest']).read_text())['world_to_viewer'], float)
    owned = meshes['owned']
    vertices = np.asarray(owned.vertices) @ display[:3, :3].T + display[:3, 3]
    surface = trimesh.Trimesh(vertices=vertices, faces=np.asarray(owned.triangles),
                              vertex_colors=np.rint(np.asarray(owned.vertex_colors) * 255).astype(np.uint8), process=False)
    with (out / 'world.glb').open('xb') as stream:
        stream.write(double_sided_glb(surface.export(file_type='glb')))
    S = plan['similarity']; to_root = np.linalg.inv(S); unit = to_root[:3, :3] / np.cbrt(np.linalg.det(to_root[:3, :3]))
    lingbot = {}
    for fid, L in plan['lingbot'].items():
        pose = np.eye(4); pose[:3, :3] = unit @ L[:3, :3]; pose[:3, 3] = to_root[:3, :3] @ L[:3, 3] + to_root[:3, 3]
        lingbot[fid] = pose
    lingbot.update(bridge_poses)
    tables = {}
    placed = []
    for k in range(len(frames)):
        cid = frames.components[k]
        if cid not in tables:
            meta = json.loads((workspace / components[cid]['cameras']).read_text())
            tables[cid] = {r['frame_id']: r for r in meta['frames']}
        placed.append(dict(tables[cid][frames.ids[k]], component=cid, c2w=np.linalg.inv(full(frames.w2c[k]))))
    root_table = next(iter(tables[root].values()))
    records = all_cameras(lingbot, placed, root, root_table['K'], root_table['image_size'], plan['times'], set(bridge_poses))
    # One traversal: steps beyond the job's own camera motion are reported and named in the tour, not hidden (user
    # decision 2026-12-04: flag and deliver; where the LingBot path itself jumps there is nothing to correct it with).
    pose_only_low_detail = {row['frame_id'] for row in bridge_rows if row['verdict'] == 'low_detail'}
    low_detail_report = dict(sharpness_limit=round(LOW_DETAIL_FRACTION * detail, 1), frames=len(pose_only_low_detail),
                             ranges=low_detail_ranges([plan['times'][r['frame_id']] for r in records],
                                                      [r['frame_id'] in pose_only_low_detail for r in records]))
    path = path_report([r['frame_id'] for r in records], [plan['times'][r['frame_id']] for r in records],
                       [np.asarray(r['c2w'])[:3, 3] for r in records], speed)
    (out / 'undistorted').mkdir()
    camera_file = out / 'undistorted/cameras.json'
    _create(camera_file, json.dumps(dict(schema_version=1, pose_convention='OpenCV c2w; +x right, +y down, +z forward',
                                           world=f'Relative root camera world: {root}', frames=records)))
    inputs = {str(p.relative_to(workspace)): sha256(p) for p in [place / 'poses.npz', place / 'report.json', predictions,
                                                                 manifest, bridge_dir / 'report.json']}
    _create(out / 'render-manifest.json', json.dumps(dict(
        stage='hybrid_fusion', world_to_viewer=display.tolist(),
        input_and_source_hashes={str(camera_file.relative_to(workspace)): sha256(camera_file)}, upstream_hashes=inputs,
        artifacts=[dict(file='world.glb', sha256=sha256(out / 'world.glb'))])))
    accepted_components = place_report['placement']['accepted']
    _create(out / 'component.json', json.dumps(world_component(workspace, out, accepted_components), indent=1))
    baseline = {}
    for cid in accepted_components:
        surface_report = json.loads((surface_runs[cid] / 'report.json').read_text())
        baseline[cid] = surface_report['meshes']['coverage'].get('triangle_count')
    root_mesh = o3d.io.read_triangle_mesh(str(surface_runs[root] / 'coverage.ply'))
    # Share of fused depth pixels that come from unverified bridges: the TSDF keeps no per-triangle provenance.
    unverified_pixels = sum(r.get('integrated_pixels', 0) for r in bridge_rows if r['verdict'] == 'unverified')
    integrated_pixels = sum(v[0] - v[1] for v in masked.values()) + sum(r.get('integrated_pixels', 0) for r in bridge_rows)
    report = dict(stage='hybrid_fusion', root=root, inputs=inputs, tsdf=dict(tsdf, root_voxel_length=parameters['voxel_length']), gap1_median_abs_rel=gap1_error,
                  ownership=dict(owned_report, masked_pixels_per_segment={str(k): dict(kept_candidates=v[0], masked=v[1],
                                                                                        fraction=round(v[1] / max(v[0], 1), 4))
                                                                          for k, v in sorted(masked.items())}),
                  bridges=bridge_rows, model_neighbours=neighbours, bridges_accepted=sum(r['accepted'] for r in bridge_rows),
                  bridges_unverified=sum(r['verdict'] == 'unverified' for r in bridge_rows),
                  frames_by_source=frames_by_source(records, bridge_rows), path=path, low_detail=low_detail_report,
                  rigid_group_frames={g: sum(a.get('group') == g for a in artifacts.values()) for g in sorted({a['group'] for a in artifacts.values() if a.get('group')})},
                  unverified=dict(frames=[r['frame_id'] for r in bridge_rows if r['verdict'] == 'unverified'],
                                  integrated_pixel_share=round(unverified_pixels / max(1, integrated_pixels), 4)),
                  meshes=mesh_report,
                  stacking_limit=max_distance, baseline_coverage_triangles=baseline,
                  baseline_root_mean_rgb=np.asarray(root_mesh.vertex_colors).mean(0).round(4).tolist(),
                  cameras=dict(total=len(records), **{s: sum(r['source'] == s for r in records) for s in ('placed', 'bridge', 'lingbot')}),
                  device=device)
    rss_log('world.glb')
    # Review render of the fused mesh, as S06R renders each component, with the fusion inputs released first.
    del voters, viewers, meshes, root_mesh
    gc.collect()
    renderer = TriangleRenderer(np.asarray(owned.vertices), np.asarray(owned.triangles), np.asarray(owned.vertex_colors))
    world_bounds = np.array([np.asarray(owned.vertices).min(0), np.asarray(owned.vertices).max(0)])
    overview_image(renderer, world_bounds, display).save(out / 'overview.png')
    report.update(elapsed_seconds=round(time.monotonic() - started, 1),
                  peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2))
    return report
