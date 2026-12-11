"""Helper frames: extra video frames that keep camera tracking connected where neighbouring audited frames share too
few points (plain walls, soft focus). They take part in matching and mapping only; every model drops them before it is
exported, so the rest of the pipeline keeps working on the audited frames alone.
"""
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess

MARK = '_helper'  # in the image name: sorts right after its keyframe, the order sequential matching needs


def _read(database, query):
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)) as connection:
        return connection.execute(query).fetchall()


def weak_pairs(database, names, minimum):
    """Indices k where names[k] and names[k + 1] (image names by time) share fewer than `minimum` verified matches."""
    ids = dict(_read(database, 'SELECT name, image_id FROM images'))
    matches = dict(_read(database, 'SELECT pair_id, rows FROM two_view_geometries'))
    def shared(a, b):
        low, high = sorted((ids[a], ids[b]))
        return matches.get(low * 2147483647 + high) or 0  # COLMAP pair id
    return [k for k in range(len(names) - 1) if shared(names[k], names[k + 1]) < minimum]


def shared_camera(database):
    """Id of the database's only camera; helpers are frames of the same recording."""
    (row,) = _read(database, 'SELECT camera_id FROM cameras')
    return row[0]


def extract_helpers(video, frames, weak, fps, images):
    """Write video frames at about `fps` between frames[k] and frames[k + 1] for every k in `weak`; their names."""
    names = []
    for k in weak:
        keyframe, (start, end) = Path(frames[k]['image_path']), (frames[j]['timestamp_seconds'] for j in (k, k + 1))
        count = int((end - start) * fps)
        for n in range(1, count + 1):
            name = f'{keyframe.stem}{MARK}{n:02}{keyframe.suffix}'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', f'{start + (end - start) * n / (count + 1):.6f}',
                            '-i', str(video), '-map', '0:v:0', '-frames:v', '1', '-q:v', '2', str(Path(images) / name)],
                           check=True, capture_output=True, timeout=120)
            if not (Path(images) / name).is_file():
                raise ValueError(f'Could not read helper frame {name} from the video')
            names.append(name)
    return names


def drop_helpers(models, minimum):
    """The models with every helper frame deregistered; models left with fewer than `minimum` frames go."""
    for model in models.values():
        for image_id in list(model.reg_image_ids()):
            if MARK in model.images[image_id].name:
                model.deregister_frame(model.images[image_id].frame_id)
    return {model_id: model for model_id, model in models.items() if len(model.reg_image_ids()) >= minimum}
