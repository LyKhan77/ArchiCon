"""Hybrid bridges: frames no accepted COLMAP group placed, carried along the LingBot-Map v1 path (S06H_bridges).

A bridge takes the LingBot motion from the nearest placed frames on both sides; a demoted COLMAP group moves as one
rigid body. Moved from the exp/lingbot-scaffold Phase 3 bridge experiment (6d1ea7c).
"""
import bisect
import itertools
import json
from pathlib import Path

import numpy as np

from room_reconstruction.hybrid_place import centre
from room_reconstruction.scaffold import MAD_TO_SIGMA, SIGMAS, transform_frame, trimmed_similarity


WINDOW = 16  # run_full_depth window_size_max


def bridge_pose(lingbot_c2w_bridge, lingbot_c2w_anchor, refined_c2w_anchor, scale):
    """Carry the LingBot motion anchor -> bridge onto the anchor's refined pose; `scale` = root units per LingBot unit."""
    relative = np.linalg.inv(np.asarray(lingbot_c2w_anchor, float)) @ np.asarray(lingbot_c2w_bridge, float)
    relative[:3, 3] *= scale
    return np.asarray(refined_c2w_anchor, float) @ relative


def _rotation_log(R):
    """Axis-angle vector of a rotation matrix (NumPy only; the laptop venv has no SciPy)."""
    angle = float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if angle < 1e-12:
        return np.zeros(3)
    if np.pi - angle < 1e-6:  # R = 2kk' - I: the axis is the dominant column of (R + I) / 2
        A = (R + np.eye(3)) / 2; k = A[:, int(np.argmax(np.diag(A)))]
        return angle * k / np.linalg.norm(k)
    return angle * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(angle))


def _rotation_exp(v):
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def blend_bridge_pose(lingbot_c2w, t, previous, following, scale):
    """Bridge pose carried from the placed anchors before and after it in time ((time, LingBot c2w, refined c2w) or
    None), with the two carried poses' disagreement spread by time: a run of bridges between two placed groups then
    moves smoothly from one to the other instead of jumping where the nearest anchor switches."""
    sides = [s for s in (previous, following) if s is not None]
    carried = [bridge_pose(lingbot_c2w, lingbot, refined, scale) for _, lingbot, refined in sides]
    if len(carried) == 1:
        return carried[0]
    ta, tb = previous[0], following[0]
    w = 0.0 if tb <= ta else float(np.clip((t - ta) / (tb - ta), 0, 1))
    A, B = carried
    pose = np.eye(4)
    pose[:3, :3] = A[:3, :3] @ _rotation_exp(w * _rotation_log(A[:3, :3].T @ B[:3, :3]))
    pose[:3, 3] = (1 - w) * A[:3, 3] + w * B[:3, 3]
    return pose


def turn_disagreement(lingbot, poses, a, b):
    """Angle in degrees between LingBot's rotation and the placed cameras' (`poses`: {frame_id: c2w}) from a to b."""
    relative = lambda A, B: np.asarray(A, float)[:3, :3].T @ np.asarray(B, float)[:3, :3]
    R = relative(lingbot[a], lingbot[b]).T @ relative(poses[a], poses[b])
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def unsteady_frames(order, placed, lingbot):
    """Placed frames where the LingBot path jumps: it turns between two neighbouring frames of one component unlike
    COLMAP does, beyond median + 3 robust sigma of the job's own neighbours. `order`: every frame by time."""
    pairs = [(a, b) for a, b in zip(order, order[1:]) if a in placed and b in placed
             and placed[a]['component'] == placed[b]['component']]
    if not pairs:
        return set()
    poses = {f: row['c2w'] for f, row in placed.items()}
    turn = np.array([turn_disagreement(lingbot, poses, a, b) for a, b in pairs])
    limit = np.median(turn) + SIGMAS * MAD_TO_SIGMA * np.median(np.abs(turn - np.median(turn)))
    return {f for pair, t in zip(pairs, turn) if t > limit for f in pair}


def gap_anchors(before, after, poses, lingbot, unsteady):
    """(placed frame before a gap, placed frame after it) its bridges are carried from; None where a side has none.

    Normally the nearest ones. One LingBot pose that is turned wrong there swings the whole gap (lantai3_part2: a frame
    88 degrees off moved 98 s of recording by up to 13 units), so each side may use its nearest steady frame instead
    when that makes the two sides agree better on the LingBot turn across the gap. `before`/`after`: nearest first;
    `poses`: {frame_id: c2w}."""
    if not before or not after:
        return (before or [None])[0], (after or [None])[0]
    sides = [(side[0], next((f for f in side if f not in unsteady), side[0])) for side in (before, after)]
    return min(itertools.product(*sides), key=lambda pair: turn_disagreement(lingbot, poses, *pair))


def rigid_group_poses(colmap_w2c, target_c2w):
    """Root-world c2w for every frame of a demoted COLMAP group, moved as one rigid body: a trimmed Sim3 from the
    group's own camera centres to the target centres of its frames (placed pose where placed, else the carried pose)
    keeps the group's COLMAP shape, and LingBot jumps fall out as outliers (lantai3_part2: per-frame carrying scattered
    each group's depth). Needs 3 frames with a target and a well-conditioned fit (a straight walk is collinear, the
    reason Phase 2 rejected such a group); returns {} otherwise."""
    shared = [f for f in colmap_w2c if f in target_c2w]
    if len(shared) < 3:
        return {}
    try:
        S, _, _ = trimmed_similarity(np.array([centre(colmap_w2c[f]) for f in shared]),
                                     np.array([np.asarray(target_c2w[f], float)[:3, 3] for f in shared]))
    except ValueError:
        return {}
    return {f: np.linalg.inv(transform_frame(E, S)[0]) for f, E in colmap_w2c.items()}


def bridge_windows(bridge_times, placed_times, size=WINDOW):
    """Group bridges closer than 3 x the median frame interval, split groups above size // 2, pad with the nearest
    placed frames in time. Returns (bridge indices, placed indices), each sorted by time."""
    bridge_times, placed_times = np.asarray(bridge_times, float), np.asarray(placed_times, float)
    if not len(bridge_times):
        return []
    order = np.argsort(bridge_times)
    gap = 3 * float(np.median(np.diff(np.sort(np.r_[bridge_times, placed_times]))))
    groups, current = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if bridge_times[b] - bridge_times[a] <= gap:
            current.append(b)
        else:
            groups.append(current); current = [b]
    groups.append(current)
    windows = []
    for group in groups:
        for part in np.array_split(group, int(np.ceil(len(group) / (size // 2)))):
            distance = np.min(np.abs(placed_times[:, None] - bridge_times[part][None]), axis=1)
            nearest = np.argsort(distance, kind='stable')[:size - len(part)]
            windows.append((sorted(part.tolist(), key=lambda i: bridge_times[i]),
                            sorted(nearest.tolist(), key=lambda i: placed_times[i])))
    return windows


def distortion(model, params):
    """(K of the distorted camera, OpenCV coefficients [k1, k2, p1, p2]) for a COLMAP camera model."""
    p = [float(x) for x in params]
    layouts = {'PINHOLE': lambda: (p[0], p[1], p[2], p[3], []), 'SIMPLE_PINHOLE': lambda: (p[0], p[0], p[1], p[2], []),
               'SIMPLE_RADIAL': lambda: (p[0], p[0], p[1], p[2], p[3:4]),
               'RADIAL': lambda: (p[0], p[0], p[1], p[2], p[3:5]), 'OPENCV': lambda: (p[0], p[1], p[2], p[3], p[4:8])}
    if model not in layouts:
        raise ValueError('Unsupported camera model: ' + str(model))
    fx, fy, cx, cy, coefficients = layouts[model]()
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.r_[coefficients, np.zeros(4 - len(coefficients))]


def bridge_frames(lingbot, placed, times):
    """LingBot frames that no accepted component placed, by time: frames COLMAP missed and frames only a rejected
    component holds (their own depth lives in a world that did not fit, so they are re-depthed like any gap)."""
    return sorted((f for f in lingbot if f not in placed), key=lambda f: times[f])


def lingbot_c2w(predictions, manifest_rows):
    """{frame_id: 4x4 LingBot c2w} from the trajectory predictions, named by the audited image file name."""
    by_name = {Path(r['image_path']).name: r['frame_id'] for r in manifest_rows if r.get('image_path')}
    data = np.load(predictions, allow_pickle=True)
    lingbot = {}
    for name, E in zip(data['names'], data['extrinsic_w2c']):
        full = np.eye(4); full[:3] = np.asarray(E, float)[:3]
        lingbot[by_name[str(name)]] = np.linalg.inv(full)
    return lingbot


def plan_bridges(poses, place_report, lingbot, manifest_rows, depth_runs):
    """Bridge frames, their carried poses and the windows, from the placement poses and the LingBot path.

    `poses`: the loaded placement poses.npz; `lingbot`: lingbot_c2w(); `depth_runs`: {cid: S05 depth run dir}."""
    root = place_report['placement']['root']
    rows = manifest_rows
    times = {r['frame_id']: float(r['timestamp_seconds']) for r in rows}
    ids, components = [str(x) for x in poses['frame_ids']], [str(x) for x in poses['component']]
    placed = {}
    for k, (fid, cid) in enumerate(zip(ids, components)):
        if fid not in placed or cid == root:
            full = np.eye(4); full[:3] = poses['w2c_refined'][k][:3]
            placed[fid] = dict(component=cid, c2w=np.linalg.inv(full), row=k)
    bridges = bridge_frames(lingbot, placed, times)
    shared = [f for f in placed if f in lingbot and placed[f]['component'] == root]
    S, _, _ = trimmed_similarity(np.array([centre(np.linalg.inv(placed[f]['c2w'])) for f in shared]),
                                 np.array([lingbot[f][:3, 3] for f in shared]))
    scale = 1 / float(np.cbrt(np.linalg.det(S[:3, :3])))
    placed_ids = sorted(placed, key=lambda f: times[f])
    placed_times = [times[p] for p in placed_ids]
    unsteady = unsteady_frames(sorted(lingbot, key=lambda f: times[f]), placed, lingbot)
    poses_c2w = {f: row['c2w'] for f, row in placed.items()}
    carried, gaps = {}, {}
    for f in bridges:
        k = bisect.bisect_right(placed_times, times[f])
        if k not in gaps:
            gaps[k] = list(gap_anchors(placed_ids[:k][::-1], placed_ids[k:], poses_c2w, lingbot, unsteady))
        anchors = gaps[k]
        sides = [None if a is None else (times[a], lingbot[a], placed[a]['c2w']) for a in anchors]
        carried[f] = dict(anchors=anchors, c2w=blend_bridge_pose(lingbot[f], times[f], *sides, scale))
    # Demoted groups keep their COLMAP shape: their frames move as one rigid body (largest group first claims a frame).
    cameras = group_cameras(depth_runs, sorted(place_report['placement'].get('rejected', {})))
    for cid in sorted(cameras, key=lambda c: (-len(cameras[c]), c)):
        target = {f: placed[f]['c2w'] if f in placed else carried[f]['c2w'] for f in cameras[cid] if f in placed or f in carried}
        for f, pose in rigid_group_poses(cameras[cid], target).items():
            if f in carried and 'group' not in carried[f]:
                carried[f].update(c2w=pose, group=cid)
    windows = bridge_windows([times[f] for f in bridges], [times[f] for f in placed_ids])
    return dict(root=root, bridges=bridges, placed=placed, placed_ids=placed_ids, carried=carried, times=times,
                rows={r['frame_id']: r for r in rows}, scale=scale, similarity=S, lingbot=lingbot, unsteady=unsteady,
                windows=[([bridges[i] for i in b], [placed_ids[i] for i in p]) for b, p in windows])


def group_cameras(depth_runs, cids):
    """{cid: {frame_id: w2c (3x4) in the component's own COLMAP world}} from each component's S05 depth run."""
    cameras = {}
    for cid in cids:
        if cid in depth_runs:
            run = Path(depth_runs[cid])
            cameras[cid] = {}
            for a in json.loads((run / 'report.json').read_text())['artifacts']:
                with np.load(run / a['file']) as z:
                    cameras[cid][a['frame_id']] = np.asarray(z['w2c'], float)[:3]
    return cameras
