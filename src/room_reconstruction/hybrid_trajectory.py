"""Hybrid trajectory: LingBot-Map v1 camera path over the audited frames (S02T_trajectory).

The path only joins COLMAP components; geometry stays COLMAP + DA3. Memory decides the longest video: the keyframe
interval starts at 8 and doubles once on a CUDA OOM; past 16 the job stops with a re-recording hint.
"""
from pathlib import Path

FIRST_INTERVAL = 8
# Longest keyframe interval. Measured on lantai2 (381 frames): 16 places as well as 8; a smaller KV window instead cut
# junction agreement from 73% to 7-35%, so the window stays at 64 and the interval is the only memory lever.
MAX_INTERVAL = 16
STOP_TOO_LONG = 'trajectory_too_long'


def next_interval(interval):
    """Keyframe interval after a CUDA OOM, or None when none is left."""
    return interval * 2 if interval < MAX_INTERVAL else None


def allocator_fraction(target_gib, overhead_bytes, total_bytes):
    """Share of the device the PyTorch allocator may reserve so that allocator + CUDA context stay at `target_gib`,
    the runner's nvidia-smi limit."""
    room = target_gib * 1024 ** 3 - overhead_bytes
    if room <= 0:
        raise ValueError('CUDA context alone reaches the GPU budget')
    return min(1.0, room / total_bytes)


def trajectory_images(audit_dir, manifest):
    """The audited frame images in manifest order; every file inside the audit run, present and named once."""
    audit_dir = Path(audit_dir).resolve()
    images, names = [], set()
    for row in manifest['frames']:
        if not row.get('image_path'):
            continue
        path = (audit_dir / row['image_path']).resolve()
        if not path.is_relative_to(audit_dir):
            raise ValueError('Frame image escapes the audit run: ' + row['image_path'])
        if not path.is_file():
            raise ValueError('Audited frame image missing: ' + row['image_path'])
        if path.name in names:
            raise ValueError('Duplicate frame image name: ' + path.name)
        names.add(path.name)
        images.append(path)
    if not images:
        raise ValueError('Audit run has no frame images')
    return images


BATCH = 16  # the vendor loader's own thread count


def load_frames(paths, load, empty):
    """All preprocessed frames in one tensor, loaded BATCH at a time: `load(paths)` returns a batch, `empty(shape)` an
    array. The vendor loader keeps every uncropped frame alive until it stacks them, about 3x the final tensor; at once
    that put a 654-frame video over the runner's 6 GiB host limit."""
    frames = None
    for start in range(0, len(paths), BATCH):
        part = load(paths[start:start + BATCH])
        if frames is None:
            frames = empty((len(paths), *part.shape[1:]))
        if tuple(part.shape[1:]) != tuple(frames.shape[1:]):  # the vendor would pad; one video has one size
            raise ValueError('Audited frames differ in size')
        frames[start:start + len(part)] = part
    return frames


def check_prediction_names(names, images):
    if [str(n) for n in names] != [p.name for p in images]:
        raise ValueError('LingBot predictions do not match the audited frames')
