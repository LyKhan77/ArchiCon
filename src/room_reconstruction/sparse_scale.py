"""Depth scale per frame from the camera stage's own 3D points.

DA3 takes the scale of a window of frames from the camera motion in it. Where the camera hardly moves that scale is
undefined, and single frames came out 0.25 to 30 times off (lantai3_part2; smaller errors in every video): their
surfaces float in the room. The COLMAP points a frame sees give the scale back.
"""
import numpy as np

from .scaffold import MAD_TO_SIGMA, SIGMAS

MIN_POINTS = 10  # below this a median and its spread say nothing


def frame_points(model, frames):
    """{frame_id: (N, 3) world points} of a COLMAP reconstruction for camera rows with image_name and frame_id."""
    ids = {row['image_name']: row['frame_id'] for row in frames}
    points = {}
    for image_id in model.reg_image_ids():
        image = model.images[image_id]
        if image.name in ids:
            points[ids[image.name]] = np.array([model.points3D[p.point3D_id].xyz for p in image.points2D
                                                if p.has_point3D()], float).reshape(-1, 3)
    return points


def frame_scale(depth, K, w2c, points):
    """How many times too large `depth` (H x W) is against the world points the frame sees; 1.0 when the difference
    stays within 3 standard errors of their median or fewer than MIN_POINTS points can tell."""
    camera = np.asarray(points, float) @ np.asarray(w2c, float)[:3, :3].T + np.asarray(w2c, float)[:3, 3]
    camera = camera[camera[:, 2] > 0]
    pixel = np.rint((camera @ np.asarray(K, float).T)[:, :2] / camera[:, 2:]).astype(int)
    inside = ((pixel >= 0) & (pixel < depth.shape[::-1])).all(1)
    ratio = np.asarray(depth, float)[pixel[inside, 1], pixel[inside, 0]] / camera[inside, 2]
    log = np.log(ratio[np.isfinite(ratio) & (ratio > 0)])
    if len(log) < MIN_POINTS:
        return 1.
    middle = float(np.median(log))
    error = np.sqrt(np.pi / 2) * MAD_TO_SIGMA * float(np.median(np.abs(log - middle))) / np.sqrt(len(log))
    return float(np.exp(middle)) if abs(middle) > SIGMAS * error else 1.
