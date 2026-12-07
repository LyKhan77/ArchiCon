#!/usr/bin/env python3
"""LingBot scaffold Phase 2: place camera groups with LingBot, refine visit segments, measure revisits.

Components that share validated cameras (the job's own shared-camera alignment) are one rigid group, placed once.

Reads the job's S05 depth runs (never writes into them) and LingBot V1 predictions. Writes
outputs/experiments/lingbot-scaffold/JOB/phase2-NNN/{report.json,poses.npz}. Run on the server with
.venv-geometry/bin/python; takes the machine profile's GPU lock and uses only that GPU UUID.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))

from room_reconstruction.depth_consistency import find_revisits, pair_agreement, sequence_agreement  # noqa: E402
from room_reconstruction.scaffold import camera_groups, place_components, split_segments, transform_frame  # noqa: E402
from scaffold_scale_experiment import load_depth_run, revisit_summary  # noqa: E402

JUNCTION_FRACTION = .5  # where components meet, depth agrees at least half as often as between consecutive frames


def placement_consistent(after):
    """Run-level gate on the refined placement: components meet as consistently as the job's own frame-to-frame depth.

    Each component's Sim3 gate is relative to the root fit, so a LingBot run that fits COLMAP worse everywhere loosens
    it; this gate catches that (lantai3 at keyframe interval 16: junction agreement 17% against 96% between frames).
    """
    junction = after['junction']
    if not junction['pairs']:
        return True
    return junction['within_5pct'] >= JUNCTION_FRACTION * after['sequence']['gap1']['within_5pct']


def max_group_speed(times, motion, labels):
    """Fastest camera speed between time-adjacent frames of the same group (`motion`: unrefined placement centres),
    in world units per second; None when no group has two frames apart in time."""
    t, labels = np.asarray(times, float), np.asarray(labels)
    dt = np.diff(t)
    moved = np.linalg.norm(np.diff(np.asarray(motion, float), axis=0), axis=1)
    inside = (labels[:-1] == labels[1:]) & (dt > 0)
    return float(np.max(moved[inside] / dt[inside])) if inside.any() else None


def discontinuous_groups(times, motion, centres, labels, root):
    """Non-root groups the camera would have to jump to: frames adjacent in time across groups lie farther apart than
    the fastest camera motion inside any group (`motion`, the unrefined placement) covers in their time gap plus one
    median frame interval. Catches misplacement where no depth overlap is left to show it."""
    labels, dt = np.asarray(labels), np.diff(np.asarray(times, float))
    speed = max_group_speed(times, motion, labels)
    if speed is None:
        return []
    reach = speed * (dt + float(np.median(dt[dt > 0])))
    jump = np.linalg.norm(np.diff(np.asarray(centres, float), axis=0), axis=1)
    broken = set()
    for k in np.flatnonzero((labels[:-1] != labels[1:]) & (jump > reach)):
        broken |= {str(labels[k]), str(labels[k + 1])} - {root}
    return sorted(broken)


def centre(w2c):
    E = np.asarray(w2c, float)[:3]
    return -E[:, :3].T @ E[:, 3]


def lingbot_centres(predictions, manifest):
    data = np.load(predictions, allow_pickle=True)
    rows = json.loads(Path(manifest).read_text())
    rows = rows['frames'] if isinstance(rows, dict) else rows
    names = {Path(row['image_path']).name: row['frame_id'] for row in rows if row.get('image_path')}
    return {names[str(name)]: centre(E) for name, E in zip(data['names'], data['extrinsic_w2c'])}


def measure(depth, K, w2c, pairs, labels):
    cross = [(i, j) for i, j in pairs if labels[i] != labels[j]]
    return dict(sequence=sequence_agreement(depth, K, w2c, gaps=(1, 3, 10), step=3),
                revisit=revisit_summary(depth, K, w2c, pairs), cross_component_revisit=revisit_summary(depth, K, w2c, cross),
                junction=revisit_summary(depth, K, w2c, junction_pairs(labels)))


def load_components(job_directory):
    from room_reconstruction.pipeline_layout import resolve_run_dir
    stages = json.loads((job_directory / 'stages.json').read_text())
    runs = {}
    for name in sorted(stages):
        passed = [row for row in stages[name] if row['status'] == 'passed']
        if name.startswith('S05_depth_') and passed:
            runs[name[len('S05_depth_'):]] = passed[-1]['run_id']
    return {cid: (run_id, load_depth_run(resolve_run_dir(ROOT, run_id))) for cid, run_id in runs.items()}


def to_grid(depth, K, shape):
    """Nearest-neighbour resample of a depth map onto `shape` (H, W) with matching pixel-centre intrinsics."""
    depth, K = np.asarray(depth), np.asarray(K, float)
    if depth.shape == tuple(shape):
        return depth, K
    sy, sx = shape[0] / depth.shape[0], shape[1] / depth.shape[1]
    rows = np.minimum((np.arange(shape[0]) / sy).astype(int), depth.shape[0] - 1)
    cols = np.minimum((np.arange(shape[1]) / sx).astype(int), depth.shape[1] - 1)
    scaled = K.copy()
    scaled[0, 0], scaled[0, 2] = K[0, 0] * sx, (K[0, 2] + .5) * sx - .5
    scaled[1, 1], scaled[1, 2] = K[1, 1] * sy, (K[1, 2] + .5) * sy - .5
    return depth[np.ix_(rows, cols)], scaled


def shared_camera_groups(components):
    """Camera groups (scaffold.camera_groups) of the S05 depth runs' own cameras."""
    return camera_groups({cid: [dict(frame_id=f, timestamp_seconds=float(t),
                                     c2w=np.linalg.inv(np.vstack([np.asarray(E, float)[:3], [0, 0, 0, 1]])))
                                for f, t, E in zip(d['frame_ids'], d['times'], d['w2c'])]
                          for cid, (_, d) in components.items()})


def place(components, lingbot, groups, include=(), overrides=None, exclude=()):
    """Accepted components, plus the members of the second-chance groups in `include`, less the groups in `exclude`,
    mapped into the root world (a candidate group's placement may be corrected by `overrides`, e.g. from global
    registration).

    Frames are labelled by camera group, one rigid body for refinement; `component` keeps the depth run of each frame.
    """
    placed = place_components(lingbot, {cid: {f: centre(E) for f, E in zip(d['frame_ids'], d['w2c'])}
                                        for cid, (_, d) in components.items()}, groups)
    rows = []
    for cid in placed['accepted'] + [c for c in placed['candidates'] if placed['group'][c] in include]:
        d, group = components[cid][1], placed['group'][cid]
        if group in exclude:
            continue
        matrix = placed['to_root'][cid] if cid in placed['to_root'] else (overrides or {}).get(group, np.eye(4)) @ placed['candidates'][cid]
        grid = components[placed['root']][1]['depth'].shape[1:]  # a component may have its own DA3 grid
        for k, fid in enumerate(d['frame_ids']):
            w2c, scale = transform_frame(d['w2c'][k], matrix)
            depth, K = to_grid(d['depth'][k], d['K'][k], grid)
            rows.append((d['times'][k], fid, group, cid, (depth * scale).astype(np.float32), K, w2c, scale))
    rows.sort(key=lambda row: (row[0], row[1]))
    frames = dict(times=np.array([r[0] for r in rows]), frame_ids=[r[1] for r in rows], labels=np.array([r[2] for r in rows]),
                  component=np.array([r[3] for r in rows]), depth=np.stack([r[4] for r in rows]),
                  K=np.stack([r[5] for r in rows]), w2c=np.stack([r[6] for r in rows]), scale=np.array([r[7] for r in rows]))
    return placed, frames


def global_placement(components, lingbot, groups, candidates, device):
    """Re-place each candidate group by global registration (FPFH + RANSAC, then ICP) of its cloud against the accepted
    frames around it. Returns {group: correction in the root world} and diagnostics."""
    from room_reconstruction.dense_refine import frames_cloud, global_register
    _, base = place(components, lingbot, groups)
    depth, K, w2c = base['depth'], base['K'], base['w2c']
    valid = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    median_depth = np.nanmedian(valid.reshape(len(depth), -1), axis=1)
    pairs = find_revisits(K, w2c, median_depth)
    errors = [r for r in [revisit_summary(depth, K, w2c, [p])['median_abs_rel'] for p in pairs] if r is not None]
    max_distance = 3 * float(np.median(errors)) * float(np.nanmedian(median_depth))
    matrices, report = {}, {}
    for cid in candidates:
        placed, frames = place(components, lingbot, groups, [cid])
        mine = frames['labels'] == cid
        # Accepted frames recorded just before and after the candidate (a window of its own duration): the place it
        # physically joins. A building-wide target lets RANSAC lock onto a look-alike room (repetitive interiors).
        start, end = float(frames['times'][mine].min()), float(frames['times'][mine].max())
        window = max(end - start, float(np.median(np.diff(np.sort(base['times'])))))
        near = (base['times'] >= start - window) & (base['times'] <= end + window)
        if near.sum() < 3:
            report[cid] = dict(skipped='no accepted frames around'); continue
        result = global_register(frames_cloud(frames['depth'][mine], frames['K'][mine], frames['w2c'][mine], max_distance / 2, device),
                                 frames_cloud(depth[near], K[near], w2c[near], max_distance / 2, device),
                                 max_distance / 2, max_distance, device)
        matrices[cid] = np.asarray(result['transform'], float)
        report[cid] = dict(coarse_fitness=round(result['coarse_fitness'], 3), fitness=round(result['fitness'], 3),
                           rmse=round(result['inlier_rmse'], 4), shift=round(float(np.linalg.norm(result['transform'][:3, 3])), 3),
                           target_frames=int(near.sum()), voxel=max_distance / 2)
    return matrices, report


def candidate_verdicts(frames, w2c, labels, candidates):
    """A second-chance candidate is accepted when its time-adjacent junctions with other components agree at least as
    well as the junctions between already accepted components (else the job's revisit-free gap-1 level)."""
    labels = np.asarray(labels)
    adjacent = junction_pairs(labels)
    data = dict(frames, w2c=w2c)
    def score(pairs):
        return agreement(data, w2c, pairs)[0] if pairs else None
    reference = score([(i, j) for i, j in adjacent if labels[i] not in candidates and labels[j] not in candidates])
    if reference is None:
        reference = score([(k, k + 1) for k in range(len(labels) - 1) if labels[k] == labels[k + 1]])
    verdicts = {}
    for cid in candidates:
        mine = score([(i, j) for i, j in adjacent if cid in (labels[i], labels[j])])
        verdicts[cid] = dict(junction=mine, reference=reference, pairs=sum(cid in (labels[i], labels[j]) for i, j in adjacent),
                             accepted=bool(mine is not None and reference is not None and mine >= reference))
    return verdicts


def worst_junction_group(frames, w2c, labels, root):
    """The non-root group whose time-adjacent junctions agree least (within-5% depth agreement); None when no non-root
    group has a junction with overlapping depth. Demoting it to bridges keeps one world when the run-level gate fails."""
    labels = np.asarray(labels)
    adjacent = junction_pairs(labels)
    data = dict(frames, w2c=w2c)
    scores = {}
    for group in sorted(set(labels.tolist()) - {root}):
        score = agreement(data, w2c, [(i, j) for i, j in adjacent if group in (labels[i], labels[j])])[0]
        if score is not None:
            scores[group] = score
    return min(scores, key=lambda g: (scores[g], g)) if scores else None


def edges_without_revisits(placed, frames):
    """Distance scale when the placed frames hold no revisit pairs (lantai3_part2 at interval 16: only the root and one
    group stay placed): the root group's LingBot Sim3 residual in root units, the offset a frame carried by LingBot may
    have. Fusion uses it for bridge ICP and the ownership reach, as it uses 3 x the revisit error otherwise."""
    from room_reconstruction.scaffold import _extent
    root, labels = placed['root'], np.asarray(frames['labels'])
    distance = placed['fit'][root]['rms_rel'] * _extent([centre(E) for E, label in zip(frames['w2c'], labels) if label == root])
    return dict(skipped='no revisit pairs', max_distance=distance, voxel=distance / 4,
                distance_source='root LingBot fit residual (no revisit pairs)')


def plan_edges(segments, labels, pairs):
    """Segment pairs to connect: odometry (successive segments of one component), junctions (frames adjacent in time
    from different components) and loops (revisit pairs not already linked)."""
    segments, labels = np.asarray(segments), np.asarray(labels)
    order = {}
    for s, label in zip(segments, labels):
        order.setdefault(str(label), [])
        if int(s) not in order[str(label)]:
            order[str(label)].append(int(s))
    odometry = sorted(pair for ids in order.values() for pair in zip(ids, ids[1:]))
    junctions = sorted({tuple(sorted((int(segments[k]), int(segments[k + 1])))) for k in range(len(segments) - 1)
                        if labels[k] != labels[k + 1]})
    loops = sorted({tuple(sorted((int(segments[i]), int(segments[j])))) for i, j in pairs}
                   - set(odometry) - set(junctions) - {(s, s) for s in map(int, segments)})
    return odometry, junctions, loops


OVERLAP_KEPT = .5  # a move may not lose more than half of the pixels its pairs share


def agreement(frames, w2c, pairs):
    """Median within-5% agreement over `pairs` and the total pixels they share (None, 0 when nothing overlaps)."""
    rows = [pair_agreement(frames['depth'][i], frames['depth'][j], frames['K'][i], frames['K'][j], w2c[i], w2c[j])
            for i, j in pairs]
    rows = [r for r in rows if r['within_5pct'] is not None]
    return (float(np.median([r['within_5pct'] for r in rows])) if rows else None), sum(r['pixels'] for r in rows)


def improves(before, after):
    """`after` agrees better than `before` and keeps at least half of its overlap."""
    return (before[0] is not None and after[0] is not None and after[0] > before[0]
            and after[1] >= OVERLAP_KEPT * before[1])


def raises_agreement(frames, segments, a, b, transform, pairs):
    """True when moving segment b by `transform` (b points onto a) raises the depth agreement of `pairs`."""
    w2c = frames['w2c']
    moved = np.array(w2c, float)
    for k in np.flatnonzero(np.asarray(segments) == b):
        E = np.eye(4); E[:moved.shape[1]] = moved[k]
        moved[k] = (E @ np.linalg.inv(transform))[:moved.shape[1]]
    return improves(agreement(frames, w2c, pairs), agreement(frames, moved, pairs))


def floor_odometry(odometry):
    """Odometry edges without overlap keep COLMAP's relative pose at the median information of overlapping ones,
    and stay out of the fitness/RMSE reference that ICP edges are gated against."""
    reference = [r for r in odometry if r['fitness'] > 0]
    if not reference:
        return odometry, reference
    floor = np.median([np.asarray(r['information'], float) for r in reference], axis=0)
    return [r if r['fitness'] > 0 else dict(r, information=floor) for r in odometry], reference


def best_corrections(frames, segments, node, pairs, options):
    """Apply each (name, corrections) option to the cameras; keep the one whose `pairs` agree best (first on ties)."""
    w2c = np.asarray(frames['w2c'], float); best = None
    _, shared = agreement(frames, w2c, pairs)
    for name, corrections in options:
        refined = []
        for E, s in zip(w2c, segments):
            full = np.eye(4); full[:w2c.shape[1]] = E
            refined.append((full @ np.linalg.inv(corrections[node[int(s)]]))[:w2c.shape[1]])
        refined = np.stack(refined)
        score, pixels = agreement(frames, refined, pairs)
        score = -1.0 if score is None or pixels < OVERLAP_KEPT * shared else score
        if best is None or score > best[0]:
            best = (score, refined, name)
    return best[1], best[2]


def junction_pairs(labels):
    """Frames adjacent in time that belong to different components."""
    return [(k, k + 1) for k in range(len(labels) - 1) if labels[k] != labels[k + 1]]


def refine(frames, pairs, segments, root, device):
    """Keep COLMAP odometry inside a component, register junctions and loops with ICP, optimise; per-frame w2c."""
    from room_reconstruction.dense_refine import (frames_cloud, identity_edge, optimise_segments, register_segments,
                                                  select_loop_edges)
    depth, K, w2c, labels = frames['depth'], frames['K'], frames['w2c'], frames['labels']
    valid = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    median_depth = np.nanmedian(valid.reshape(len(depth), -1), axis=1)
    def distance(frame_pairs):  # 3 x the median relative depth error of the pairs an edge kind serves, in metres
        errors = [r for r in [revisit_summary(depth, K, w2c, [p])['median_abs_rel'] for p in frame_pairs] if r is not None]
        return 3 * float(np.median(errors)) * float(np.nanmedian(median_depth)) if errors else None
    max_distance = distance(pairs)
    adjacent = junction_pairs(labels)
    junction_distance = distance(adjacent) or max_distance
    voxel = max_distance / 4
    ids = sorted(set(int(s) for s in segments))
    # Node 0 is the root component's first segment, so the root world (and its scale) stays fixed.
    first_root = min(s for s in ids if labels[np.flatnonzero(segments == s)[0]] == root)
    order = [first_root] + [s for s in ids if s != first_root]
    node = {s: k for k, s in enumerate(order)}
    clouds = {s: frames_cloud(depth[segments == s], K[segments == s], w2c[segments == s], voxel, device) for s in ids}
    planned_odometry, planned_junctions, loop_pairs = plan_edges(segments, labels, pairs)
    odometry, reference = floor_odometry([dict(identity_edge(clouds[b], clouds[a], max_distance, device), source=node[b],
                                               target=node[a], loop=False) for a, b in planned_odometry])
    def registered(segment_pairs, frame_pairs, reach):
        rows = []
        for a, b in segment_pairs:
            result = register_segments(clouds[b], clouds[a], reach, device, score_distance=max_distance)
            served = [(i, j) for i, j in frame_pairs if {int(segments[i]), int(segments[j])} == {a, b}]
            rows.append(dict(result, source=node[b], target=node[a], loop=True,
                             raises=raises_agreement(frames, segments, a, b, result['transform'], served)))
        return rows
    junctions = registered(planned_junctions, adjacent, junction_distance)
    loops = registered(loop_pairs, pairs, max_distance)
    # An ICP edge is kept when it overlaps as well as the job's odometry and raises the agreement of its own pairs.
    kept_junctions = [r for r in select_loop_edges(junctions, reference) if r['raises']]
    kept_loops = [r for r in select_loop_edges(loops, reference) if r['raises']]
    # Loops are used only when the optimised graph as a whole raises revisit agreement over the graph without them.
    options = [('without_loops', optimise_segments(len(order), odometry + kept_junctions, max_distance))]
    if kept_loops:
        options.append(('with_loops', optimise_segments(len(order), odometry + kept_junctions + kept_loops, max_distance)))
    refined, chosen = best_corrections(frames, segments, node, pairs, options)
    corrections = dict(options)[chosen]
    shift = [float(np.linalg.norm(c[:3, 3])) for c in corrections]
    moved = [k for k, c in enumerate(corrections) if not np.allclose(c, np.eye(4))]
    def stats(rows):
        return [dict(source=order[r['source']], target=order[r['target']], fitness=round(r['fitness'], 3),
                     rmse=round(r['inlier_rmse'], 4), raises=r['raises']) for r in rows]
    return refined, dict(graph=chosen, max_distance=max_distance, junction_distance=junction_distance, voxel=voxel, segments=len(ids), odometry=len(odometry),
                         junction_candidates=len(junctions), junctions_kept=len(kept_junctions),
                         loop_candidates=len(loops), loops_kept=len(kept_loops),
                         odometry_without_overlap=len(odometry) - len(reference),
                         odometry_fitness_median=float(np.median([r['fitness'] for r in reference])) if reference else None,
                         odometry_rmse_median=float(np.median([r['inlier_rmse'] for r in reference])) if reference else None,
                         junction_edges=stats(junctions), loop_edges=stats(loops), segments_moved=len(moved),
                         correction_shift_max=max(shift), correction_shift_median=float(np.median(shift)))


def next_run_dir(base):
    base.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name.split('-')[1]) for p in base.glob('phase2-[0-9][0-9][0-9]')]
    run = base / f'phase2-{max(numbers, default=0) + 1:03d}'
    run.mkdir(exist_ok=False)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    args = parser.parse_args(argv)
    started = time.monotonic()
    from room_reconstruction.resources import start_host_memory_watchdog
    start_host_memory_watchdog()  # outside the pipeline runner: same host RAM guard
    from room_reconstruction.pipeline_layout import job_dir
    from room_reconstruction.pipeline_state import FileLock
    from room_reconstruction.provenance import load_yaml
    directory = job_dir(ROOT, args.job)
    job = json.loads((directory / 'job.json').read_text())
    uuid = str(load_yaml(ROOT / job['machine_config']).get('compute', {}).get('gpu_selector', ''))
    if not uuid.startswith('GPU-'):
        raise ValueError('Machine profile needs an explicit GPU UUID selector')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid  # before Open3D loads
    predictions, manifest = ROOT / args.predictions, ROOT / args.manifest
    components = load_components(directory)
    lingbot = lingbot_centres(predictions, manifest)
    groups = shared_camera_groups(components)  # components sharing validated cameras are placed as one body

    def run(include, overrides=None, exclude=()):
        placed, frames = place(components, lingbot, groups, include, overrides, exclude)
        depth, K, w2c, labels = frames['depth'], frames['K'], frames['w2c'], frames['labels']
        valid = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
        median_depth = np.nanmedian(valid.reshape(len(depth), -1), axis=1)
        pairs = find_revisits(K, w2c, median_depth)
        before = measure(depth, K, w2c, pairs, labels)
        segments = split_segments(np.stack([centre(E) for E in w2c]), labels, median_depth)
        refined, edges = w2c, edges_without_revisits(placed, frames)
        if pairs:  # revisits set the ICP distance
            with FileLock(ROOT / 'outputs/.locks' / f'{uuid}.lock'):
                import open3d as o3d
                device = 'CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0'
                refined, edges = refine(frames, pairs, segments, placed['root'], device)
                edges['device'] = device
        return placed, frames, pairs, before, segments, refined, edges

    # Second chance: residual-rejected components join the refinement; those whose junctions do not reach the
    # accepted components' junction agreement are dropped and the run is repeated without them.
    initial = place_components(lingbot, {cid: {f: centre(E) for f, E in zip(d['frame_ids'], d['w2c'])}
                                          for cid, (_, d) in components.items()}, groups)
    candidates = sorted({initial['group'][cid] for cid in initial['candidates']})
    overrides, registration = {}, {}
    if candidates:  # LingBot misplaces a rejected component by more than ICP reaches: register it globally first
        with FileLock(ROOT / 'outputs/.locks' / f'{uuid}.lock'):
            import open3d as o3d
            overrides, registration = global_placement(components, lingbot, groups, candidates,
                                                       'CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0')
    placed, frames, pairs, before, segments, refined, edges = run(candidates, overrides)
    verdicts = candidate_verdicts(frames, refined, frames['labels'], candidates) if candidates else {}
    for cid in verdicts:
        verdicts[cid]['global'] = registration.get(cid)
    passed = [c for c in candidates if verdicts[c]['accepted']]
    if passed != candidates:
        placed, frames, pairs, before, segments, refined, edges = run(passed, overrides)
    # Continuity: a group the camera would have to jump to stays separate, and the rest is refined again without it.
    broken = []
    while found := discontinuous_groups(frames['times'], [centre(E) for E in frames['w2c']], [centre(E) for E in refined],
                                        frames['labels'], placed['root']):
        broken += found
        placed, frames, pairs, before, segments, refined, edges = run(passed, overrides, broken)
    labels = frames['labels']
    after = measure(frames['depth'], frames['K'], refined, pairs, labels)
    # Never separate: when the run-level gate fails, the group whose junctions agree least becomes bridges (its frames
    # are carried by the LingBot path) and placement reruns. The root alone has no junctions, so this ends in one world.
    demoted = []
    while not placement_consistent(after) and (worst := worst_junction_group(frames, refined, labels, placed['root'])):
        demoted.append(worst)
        placed, frames, pairs, before, segments, refined, edges = run(passed, overrides, broken + demoted)
        labels = frames['labels']
        after = measure(frames['depth'], frames['K'], refined, pairs, labels)
    accepted = [c for c in placed['accepted'] + [c for c in placed['candidates'] if placed['group'][c] in passed]
                if placed['group'][c] not in broken + demoted]
    rejected = {c: r for c, r in placed['rejected'].items() if placed['group'][c] not in passed}
    rejected.update({c: 'discontinuous' for c, g in placed['group'].items() if g in broken})
    rejected.update({c: 'junction' for c, g in placed['group'].items() if g in demoted})
    total = sum(len(d['frame_ids']) for _, d in components.values())
    report = dict(job=args.job, depth_runs={cid: run_id for cid, (run_id, _) in components.items()},
                  predictions=str(args.predictions), predictions_sha256=hashlib.sha256(predictions.read_bytes()).hexdigest(),
                  manifest=str(args.manifest),
                  placement=dict(root=placed['root'], accepted=accepted, rejected=rejected, groups=placed['group'], fit=placed['fit'],
                                 second_chance=verdicts),
                  frames_placed=len(frames['frame_ids']), frames_total=total, revisit_pairs=len(pairs),
                  cross_component_pairs=sum(labels[i] != labels[j] for i, j in pairs),
                  edges=edges, before=before, after=after, placement_consistent=placement_consistent(after),
                  continuity_speed=max_group_speed(frames['times'], [centre(E) for E in frames['w2c']], labels), elapsed_seconds=round(time.monotonic() - started, 1),
                  peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2))
    out = next_run_dir(ROOT / 'outputs/experiments/lingbot-scaffold' / args.job)
    (out / 'report.json').write_text(json.dumps(report, indent=1, default=float))
    if not report['placement_consistent']:  # report kept as evidence; no poses, so no later stage can use them
        raise SystemExit(f'Placement inconsistent: junction agreement {after["junction"]["within_5pct"]:.1%} '
                         f'below {JUNCTION_FRACTION:.0%} of consecutive frames ({after["sequence"]["gap1"]["within_5pct"]:.1%}); see {out.relative_to(ROOT)}')
    np.savez(out / 'poses.npz', frame_ids=np.array(frames['frame_ids']), w2c_refined=refined, depth_scale=frames['scale'],
             component=frames['component'], segment=segments)
    print(out.relative_to(ROOT))


if __name__ == '__main__':
    main()
