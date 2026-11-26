"""Merge COLMAP models that share registered images into one model before depth.

Only the largest model's linked group is merged; every other model stays a separate
component. Shared images keep the root pose; absorbed images get Sim(3)-transformed
poses, then all points are re-triangulated from the database and bundle-adjusted once.
"""
import numpy as np

# Same values as the S06G shared-camera alignment gate.
MIN_SHARED_IMAGES = 6
MAX_CENTER_RELATIVE = 0.02


def _centres(model, ids):
    return np.array([model.images[i].projection_center() for i in ids], dtype=float)


def _extent(model):
    centres = _centres(model, model.reg_image_ids())
    return float(np.linalg.norm(centres.max(axis=0) - centres.min(axis=0)))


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
              'thresholds': {'min_shared_images': MIN_SHARED_IMAGES, 'center_max_relative': MAX_CENTER_RELATIVE},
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
        target = _centres(merged, [a for a, _ in common])
        sim = p.estimate_sim3d(_centres(source, [b for _, b in common]), target)
        if sim is None:
            report['kept_separate'].append({'model_id': int(best), 'reason': 'sim3_failed', 'shared_images': len(common)})
            continue
        source.transform(sim)
        residual = float(np.linalg.norm(_centres(source, [b for _, b in common]) - target, axis=1).max())
        relative = residual / max(_extent(merged), 1e-12)
        if relative > MAX_CENTER_RELATIVE:
            # ponytail: transformed source is discarded, never exported; re-load from disk if it must be reused.
            report['kept_separate'].append({'model_id': int(best), 'reason': 'center_residual',
                                            'shared_images': len(common), 'center_residual_max_relative': relative})
            continue
        report['absorbed'].append({'model_id': int(best), 'shared_images': len(common),
                                   'scale': float(np.ravel(sim.scale)[0]), 'center_residual_max_relative': relative,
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
    report['reprojection_error_px']['after'] = float(result.compute_mean_reprojection_error())
    absorbed = {row['model_id'] for row in report['absorbed']}
    out = {k: m for k, m in models.items() if int(k) not in absorbed}
    out[root_id] = result
    return out, report
