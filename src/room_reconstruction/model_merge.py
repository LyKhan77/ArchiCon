"""Merge COLMAP models that share registered images into one model before depth.

Only the largest model's linked group is merged; every other model stays a separate
component. Shared images keep the root pose; absorbed images get Sim(3)-transformed
poses, then all points are re-triangulated from the database and bundle-adjusted once.
"""
import math

import numpy as np

from .alignment import _residuals, fit_similarity, transform_points
from .poses import observation_residuals

# Every tolerance is derived from the models' own observation noise; the only constants are
# math or statistical rules (Umeyama needs 3 points, 3-sigma MAD trimming, one standard deviation).
MIN_POINTS = 3
THRESHOLDS = {'rule': 'median_aligned_px <= p95_own_px', 'inlier_rule': 'median + 3 * 1.4826 * MAD',
              'error_growth_rule': 'merged_mean_px <= input_mean_px + input_std_px'}


def _poses(model, ids):
    """OpenCV camera-to-world 4x4 poses from COLMAP cam_from_world."""
    poses = []
    for i in ids:
        cam = np.asarray(model.images[i].cam_from_world().matrix(), dtype=float)
        pose = np.eye(4)
        pose[:3, :3] = cam[:, :3].T
        pose[:3, 3] = -cam[:, :3].T @ cam[:, 3]
        poses.append(pose)
    return np.array(poses)


def _observations(target, source, common):
    """{(source_point3D_id, target_point3D_id): [(target_image_id, source_image_id, keypoint index)]}.

    Both models come from one database, so a shared image has the same keypoint list in each.
    """
    tracks = {}
    for a, b in common:
        for k, (mine, theirs) in enumerate(zip(target.images[a].points2D, source.images[b].points2D)):
            if mine.has_point3D() and theirs.has_point3D():
                tracks.setdefault((int(theirs.point3D_id), int(mine.point3D_id)), []).append((a, b, k))
    return tracks


def correspondences(target, source, common):
    """Unique (source_point3D_id, target_point3D_id) pairs observed by shared keypoints, sorted."""
    return sorted(_observations(target, source, common))


def robust_similarity(source, target):
    """Least-median-of-squares seed, then Umeyama on 3-sigma MAD inliers until stable; returns (4x4, mask).

    LMedS tolerates up to half the correspondences being wrong with no distance threshold; the
    trial count follows from that breakdown point and 99.9 % confidence for a 3-point sample.
    """
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    rng = np.random.default_rng(0)
    trials = math.ceil(math.log(1 - 0.999) / math.log(1 - 0.5 ** MIN_POINTS))
    matrix, best = None, math.inf
    for _ in range(trials):
        pick = rng.choice(len(source), MIN_POINTS, replace=False)
        try:
            candidate = fit_similarity(source[pick], target[pick])
        except (ValueError, np.linalg.LinAlgError):
            continue
        median = float(np.median(np.linalg.norm(transform_points(source, candidate) - target, axis=1)))
        if median < best:
            matrix, best = candidate, median
    if matrix is None:
        raise ValueError('No well-conditioned three-point sample')
    mask = None
    for _ in range(len(source)):
        residual = np.linalg.norm(transform_points(source, matrix) - target, axis=1)
        median = np.median(residual)
        inliers = residual <= median + 3 * 1.4826 * np.median(np.abs(residual - median))
        if mask is not None and (inliers == mask).all():
            break
        if inliers.sum() < MIN_POINTS:
            raise ValueError('Fewer than three inlier correspondences')
        mask = inliers
        matrix = fit_similarity(source[mask], target[mask])
    return matrix, mask


def _pixel_error(model, image_id, xyz, keypoint):
    """Reprojection error of xyz at a keypoint; inf when behind the camera or not projectable."""
    image = model.images[image_id]
    w2c = np.asarray(image.cam_from_world().matrix(), dtype=float)
    point = w2c[:, :3] @ xyz + w2c[:, 3]
    if not np.isfinite(point).all() or point[2] <= 0:
        return math.inf
    pixel = model.cameras[image.camera_id].img_from_cam(point)
    if pixel is None or not np.isfinite(pixel).all():
        return math.inf
    return float(np.linalg.norm(np.asarray(pixel, dtype=float) - image.points2D[keypoint].xy))


def _gate(target, source, common):
    """Return (4x4 source-to-target similarity, evidence) or (None, evidence with reason)."""
    tracks = _observations(target, source, common)
    pairs = sorted(tracks)
    held_out, fit = pairs[2::3], [pair for i, pair in enumerate(pairs) if i % 3 != 2]
    evidence = {'correspondences': len(pairs), 'fit': len(fit), 'held_out': len(held_out)}
    if len(fit) < MIN_POINTS or len(held_out) < MIN_POINTS:
        return None, {'reason': 'too_few_correspondences', **evidence}
    try:
        matrix, mask = robust_similarity([source.points3D[s].xyz for s, _ in fit],
                                         [target.points3D[t].xyz for _, t in fit])
    except (ValueError, np.linalg.LinAlgError) as exc:
        return None, {'reason': 'sim3_failed', 'detail': str(exc), **evidence}
    aligned, own = [], []
    for s, t in held_out:
        moved = transform_points([source.points3D[s].xyz], matrix)[0]
        for a, b, k in tracks[(s, t)]:
            # Same target images and keypoints for both: the target's own error is the noise band.
            # A poor source model must not widen the tolerance, so its own error is not pooled in.
            aligned.append(_pixel_error(target, a, moved, k))
            own.append(_pixel_error(target, a, target.points3D[t].xyz, k))
    own = [value for value in own if math.isfinite(value)]
    if not own:
        return None, {'reason': 'reprojection_residual', 'detail': 'No finite own reprojection error', **evidence}
    evidence.update(inliers=int(mask.sum()), median_aligned_px=float(np.median(aligned)),
                    p95_own_px=float(np.percentile(own, 95)))
    try:  # Diagnostics only: shared-camera pose agreement is not a gate.
        ids = [a for a, _ in common], [b for _, b in common]
        target_poses = _poses(target, ids[0])
        extent = float(np.linalg.norm(np.ptp(target_poses[:, :3, 3], axis=0)))
        if extent > 1e-12:
            residuals = _residuals(_poses(source, ids[1]), target_poses, matrix, extent)
            evidence.update(center_max_relative=residuals['center_max_relative'],
                            orientation_max_degrees=residuals['orientation_max_degrees'])
    except (ValueError, np.linalg.LinAlgError):
        pass
    if not evidence['median_aligned_px'] <= evidence['p95_own_px']:
        return None, {'reason': 'reprojection_residual', **evidence}
    return matrix, evidence


def _absorb(p, merged, source):
    have = {merged.images[i].name for i in merged.reg_image_ids()}
    added = 0
    for image_id in source.reg_image_ids():
        image = source.images[image_id]
        if image.name in have:
            continue
        new = p.Image(name=image.name, points2D=image.points2D, camera_id=image.camera_id, image_id=image.image_id)
        for index in range(new.num_points2D()):
            new.reset_point3D_for_point2D(index)
        merged.add_image_with_trivial_frame(new)
        merged.frame(new.image_id).rig_from_world = image.cam_from_world()
        merged.register_frame(new.image_id)
        added += 1
    return added


def merge_shared_models(p, models, database, images, output, threads, frozen_intrinsics):
    """Return (models, report); the merged model keeps the root's model_id and absorbed ids are removed."""
    report = {'merged': False, 'root_model_id': None, 'absorbed': [], 'kept_separate': [],
              'thresholds': dict(THRESHOLDS),
              'reprojection_error_px': {'before': {}, 'limit': None, 'after': None},
              'registered_images': None, 'points3D': None}
    if len(models) < 2:
        return models, report
    root_id = min(models, key=lambda k: (-len(models[k].reg_image_ids()), int(k)))
    report['root_model_id'] = int(root_id)
    merged, pending = models[root_id], [k for k in models if k != root_id]
    # Absorbed images lose their 3D points until re-triangulation, so each candidate is gated against
    # the member (root or an already-transformed absorbed model) it shares the most 3D correspondences with.
    members = [merged]
    while pending:
        shared = {k: merged.find_common_reg_image_ids(models[k]) for k in pending}
        best = min(pending, key=lambda k: (-len(shared[k]), int(k)))
        if not shared[best]:
            report['kept_separate'] += [{'model_id': int(k), 'shared_images': 0, 'reason': 'too_few_correspondences'}
                                        for k in sorted(pending, key=int)]
            break
        pending.remove(best)
        source = models[best]
        links = [(member, member.find_common_reg_image_ids(source)) for member in members]
        member, common = max(links, key=lambda item: len(_observations(item[0], source, item[1])))
        matrix, evidence = _gate(member, source, common)
        if matrix is None:
            # The rejected model is never transformed, so it is exported in its own local frame.
            report['kept_separate'].append({'model_id': int(best), 'shared_images': len(shared[best]), **evidence})
            continue
        source.transform(p.Sim3d(matrix[:3, :4]))
        members.append(source)
        report['absorbed'].append({'model_id': int(best), 'shared_images': len(shared[best]),
                                   'scale': float(np.cbrt(np.linalg.det(matrix[:3, :3]))), **evidence,
                                   'added_images': _absorb(p, merged, source)})
    if not report['absorbed']:
        return models, report
    # The limit comes from the models actually merged (a similarity keeps their reprojection errors).
    inputs = [root_id] + [k for k in models if int(k) in {row['model_id'] for row in report['absorbed']}]
    before = {int(k): np.asarray(observation_residuals(models[k]), dtype=float) for k in inputs}
    pooled = np.concatenate(list(before.values()))
    report['reprojection_error_px'].update(
        before={k: {'mean': float(v.mean()), 'std': float(v.std())} for k, v in before.items()},
        limit=float(pooled.mean() + pooled.std()))
    options = p.IncrementalPipelineOptions()
    options.num_threads = threads
    ba = p.BundleAdjustmentOptions()
    if frozen_intrinsics:
        options.ba_refine_focal_length = options.ba_refine_principal_point = options.ba_refine_extra_params = False
        ba.refine_focal_length = ba.refine_principal_point = ba.refine_extra_params = False
    result = p.triangulate_points(merged, database, images, output, clear_points=True, options=options,
                                  refine_intrinsics=False)
    p.bundle_adjustment(result, ba)
    report.update(merged=True, registered_images=int(result.num_reg_images()), points3D=int(result.num_points3D()))
    after = float(np.mean(observation_residuals(result)))
    report['reprojection_error_px']['after'] = after
    limit = report['reprojection_error_px']['limit']
    if not np.isfinite(after) or after > limit:
        raise ValueError(f'Merged model reprojection error {after:.3f} px exceeds '
                         f'input mean + std ({limit:.3f} px)')
    absorbed = {row['model_id'] for row in report['absorbed']}
    out = {k: m for k, m in models.items() if int(k) not in absorbed}
    out[root_id] = result
    return out, report
