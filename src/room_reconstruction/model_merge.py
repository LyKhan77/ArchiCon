"""Merge COLMAP models that share registered images into one model before depth.

Only the largest model's linked group is merged; every other model stays a separate
component. Shared images keep the root pose; absorbed images get Sim(3)-transformed
poses, then all points are re-triangulated from the database and bundle-adjusted once.
"""
import numpy as np

from .alignment import _residuals, fit_similarity

# Same gate as S06G (alignment.evaluate_edge): conditioning, positive scale, residuals
# relative to the shared target trajectory extent, centre <= 2 %, orientation <= 3 deg.
MIN_SHARED_IMAGES = 6
MAX_CENTER_RELATIVE = 0.02
MAX_ORIENTATION_DEGREES = 3.0
# A merge whose global BA error exceeds the worst input model by this factor fails the attempt.
MAX_ERROR_GROWTH = 1.5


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


def _gate(source, target):
    """Return (4x4 source-to-target similarity, None) or (None, rejection row fields)."""
    try:
        matrix = fit_similarity(source[:, :3, 3], target[:, :3, 3])
        extent = float(np.linalg.norm(np.ptp(target[:, :3, 3], axis=0)))
        if extent <= 1e-12:
            raise ValueError('No shared trajectory extent')
        residuals = _residuals(source, target, matrix, extent)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return None, {'reason': 'sim3_failed', 'detail': str(exc)}
    if not np.isfinite(list(residuals.values())).all():
        return None, {'reason': 'sim3_failed', 'detail': 'Non-finite residuals'}
    if residuals['center_max_relative'] > MAX_CENTER_RELATIVE:
        return None, {'reason': 'center_residual', **residuals}
    if residuals['orientation_max_degrees'] > MAX_ORIENTATION_DEGREES:
        return None, {'reason': 'orientation_residual', **residuals}
    return matrix, residuals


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
              'thresholds': {'min_shared_images': MIN_SHARED_IMAGES, 'center_max_relative': MAX_CENTER_RELATIVE,
                             'orientation_max_degrees': MAX_ORIENTATION_DEGREES, 'error_growth_max': MAX_ERROR_GROWTH},
              'reprojection_error_px': {'before': {int(k): float(m.compute_mean_reprojection_error())
                                                   for k, m in models.items()}, 'after': None},
              'registered_images': None, 'points3D': None}
    if len(models) < 2:
        return models, report
    root_id = min(models, key=lambda k: (-len(models[k].reg_image_ids()), int(k)))
    report['root_model_id'] = int(root_id)
    merged, pending = models[root_id], [k for k in models if k != root_id]
    while pending:
        shared = {k: merged.find_common_reg_image_ids(models[k]) for k in pending}
        best = min(pending, key=lambda k: (-len(shared[k]), int(k)))
        common = shared[best]
        if len(common) < MIN_SHARED_IMAGES:
            report['kept_separate'] += [{'model_id': int(k), 'reason': 'too_few_shared',
                                         'shared_images': len(shared[k])} for k in sorted(pending, key=int)]
            break
        pending.remove(best)
        source = models[best]
        matrix, evidence = _gate(_poses(source, [b for _, b in common]), _poses(merged, [a for a, _ in common]))
        if matrix is None:
            # The rejected model is never transformed, so it is exported in its own local frame.
            report['kept_separate'].append({'model_id': int(best), 'shared_images': len(common), **evidence})
            continue
        source.transform(p.Sim3d(matrix[:3, :4]))
        report['absorbed'].append({'model_id': int(best), 'shared_images': len(common),
                                   'scale': float(np.cbrt(np.linalg.det(matrix[:3, :3]))), **evidence,
                                   'added_images': _absorb(p, merged, source)})
    if not report['absorbed']:
        return models, report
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
    after = float(result.compute_mean_reprojection_error())
    report['reprojection_error_px']['after'] = after
    worst = max(report['reprojection_error_px']['before'].values())
    if not np.isfinite(after) or after > MAX_ERROR_GROWTH * worst:
        raise ValueError(f'Merged model reprojection error {after:.3f} px exceeds '
                         f'{MAX_ERROR_GROWTH}x the worst input model ({worst:.3f} px)')
    absorbed = {row['model_id'] for row in report['absorbed']}
    out = {k: m for k, m in models.items() if int(k) not in absorbed}
    out[root_id] = result
    return out, report
