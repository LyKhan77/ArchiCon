"""Frames COLMAP placed where the camera cannot have been.

A few false matches can tie a stretch of video to the rest at the wrong place or scale (lantai2: 40 frames at ten times
their size). The fit residuals stay small, but the camera would have to race through the stretch.
"""
import numpy as np

from .scaffold import MAD_TO_SIGMA, SIGMAS


def misplaced(times, centres):
    """Flag per frame (in time order): every step to a neighbouring frame is faster than median + 3 robust sigma of the
    component's own camera speed. Steps over more than 3 median intervals are gaps in the tracking and do not count."""
    times = np.asarray(times, float)
    interval = np.diff(times)
    if len(interval) < 3:
        return np.zeros(len(times), bool)
    step = np.linalg.norm(np.diff(np.asarray(centres, float), axis=0), axis=1)
    speed = step / np.maximum(interval, 1e-3)
    counts = interval <= 3 * np.median(interval)
    middle = np.median(speed[counts])
    limit = middle + SIGMAS * MAD_TO_SIGMA * np.median(np.abs(speed[counts] - middle))
    fast, steady = counts & (speed > limit), counts & (speed <= limit)
    return (np.r_[False, fast] | np.r_[fast, False]) & ~(np.r_[False, steady] | np.r_[steady, False])


def drop_misplaced(model, times):
    """Deregister the misplaced frames of a COLMAP model; `times`: {image name: seconds}. Returns their names."""
    images = sorted((model.images[i] for i in model.reg_image_ids()), key=lambda image: times[image.name])
    flags = misplaced([times[image.name] for image in images], [image.projection_center() for image in images])
    dropped = [image for image, bad in zip(images, flags) if bad]
    for image in dropped:
        model.deregister_frame(image.frame_id)
    return [image.name for image in dropped]
