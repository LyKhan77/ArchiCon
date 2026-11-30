"""Recorded facts for the demo video: read-only from finished jobs, nothing recomputed."""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import re
import subprocess

from .pipeline_layout import job_dir, resolve_run_dir
from .pipeline_state import workspace_path
from .provenance import load_yaml, sha256_file

INTRO = 'ArchiCon mengubah video ruangan biasa menjadi model 3D, denah draft dan tour HTML offline.'
PANE = dict(x=96, y=60, w=540, h=960)
REUSED_NOTE, E3_NOTE = 'dari run sebelumnya', 'run E3'


def load_config(path: Path) -> dict:
    config = load_yaml(Path(path))
    jobs = config.get('jobs') if isinstance(config, dict) else None
    if config.get('schema_version') != 1 or not isinstance(jobs, list) or not jobs:
        raise ValueError('Demo config needs schema_version 1 and at least one job')
    for job in jobs:
        split = job.get('split') if isinstance(job, dict) else None
        if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', str(job.get('job_id', ''))) or not job.get('video')
                or not isinstance(split, dict) or not all(isinstance(split.get(k), (int, float)) for k in ('start', 'end', 'speed'))):
            raise ValueError('Each demo job needs job_id, video and split {start, end, speed}')
    return config


def video_duration(path: Path) -> float:
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', str(path)],
                            capture_output=True, text=True, check=True, timeout=60)
    return float(json.loads(result.stdout)['format']['duration'])


def _quaternion(m):
    """[x, y, z, w] of the 3x3 rotation in a camera-to-viewer matrix."""
    r = [[float(v) for v in row[:3]] for row in m[:3]]
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        s = 2 * math.sqrt(1 + trace)
        q = [(r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, s / 4]
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = 2 * math.sqrt(1 + r[0][0] - r[1][1] - r[2][2])
        q = [s / 4, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s, (r[2][1] - r[1][2]) / s]
    elif r[1][1] > r[2][2]:
        s = 2 * math.sqrt(1 + r[1][1] - r[0][0] - r[2][2])
        q = [(r[0][1] + r[1][0]) / s, s / 4, (r[1][2] + r[2][1]) / s, (r[0][2] - r[2][0]) / s]
    else:
        s = 2 * math.sqrt(1 + r[2][2] - r[0][0] - r[1][1])
        q = [(r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, s / 4, (r[1][0] - r[0][1]) / s]
    return [x + 0.0 for x in q]


def _seconds(root, run_id, logs_dir):
    report = resolve_run_dir(root, run_id) / 'report.json'
    if report.is_file():
        elapsed = json.loads(report.read_text()).get('elapsed_seconds')
        if isinstance(elapsed, (int, float)):
            return float(elapsed)
    log = Path(logs_dir) / run_id / 'progress.log' if logs_dir else None
    if log and log.is_file():
        stamps = [datetime.fromisoformat(line.split(' ', 1)[0]) for line in log.read_text().splitlines() if line.strip()]
        if len(stamps) >= 2:
            return (stamps[-1] - stamps[0]).total_seconds()
    return None


def job_facts(root: Path, job: dict, logs_dir: Path | None) -> dict:
    root = Path(root).resolve(); job_id = job['job_id']
    directory = job_dir(root, job_id)
    record = json.loads((directory / 'job.json').read_text())
    bundle = json.loads((directory / 'bundle.json').read_text())
    video = workspace_path(root, job['video'])
    if sha256_file(video) != record['input_sha256']:
        raise ValueError(f'Demo video SHA differs from job {job_id} input')
    duration = video_duration(video)
    split = job['split']
    if not (0 <= split['start'] < split['end'] <= duration) or not split['speed'] > 0:
        raise ValueError(f'Split span outside the {job_id} recording or speed not positive')
    manifest = json.loads((resolve_run_dir(root, bundle['audit_run']) / 'frame_manifest.json').read_text())
    times = {f['frame_id']: float(f['timestamp_seconds']) for f in manifest['frames']}
    tour = resolve_run_dir(root, bundle['tour_run'])
    recorded = {a['file']: a['sha256'] for a in json.loads((tour / 'manifest.json').read_text())['artifacts']}
    def checked(name):
        path = workspace_path(root, tour / name)
        if recorded.get(name) != sha256_file(path):
            raise ValueError(f'Tour file SHA differs from its S07 manifest: {name}')
        return path
    components = json.loads(checked('tour-data.json').read_text())['components']
    component = components[0]
    cameras = [dict(t=times[c['frame_id']], position=[float(v) for v in c['position']],
                    quaternion=_quaternion(c['matrix']), fov=float(c['vertical_fov_degrees']))
               for c in component['cameras']]
    mesh = checked(component['mesh_file'])
    row = bundle['components'][0]
    runs = [('audit', bundle['audit_run']), ('kamera', bundle['camera_run']), ('sambung area', bundle['camera_run']),
            ('depth', row['depth_run']), ('TSDF', row['surface_run']), ('mesh', row['render_run']),
            ('tour', bundle['tour_run'])]
    stages = []
    for name, run_id in runs:
        reused = not run_id.startswith(job_id + '_')
        note = ' · '.join(n for n, on in ((E3_NOTE, '_E3_' in run_id), (REUSED_NOTE, reused)) if on) or None
        # The merge runs inside the camera attempt; its time is shown once, on the camera row.
        seconds = None if name == 'sambung area' else _seconds(root, run_id, logs_dir)
        stages.append(dict(name=name, run_id=run_id, reused=reused, note=note, seconds=seconds))
    delivery = json.loads(workspace_path(root, f'end_product/{job_id}/v001/manifest.json').read_text())
    return dict(job_id=job_id, video=str(video.relative_to(root)), video_duration=duration, frames=len(manifest['frames']),
                coverage=dict(attempted=bundle['coverage']['attempted'], processed=bundle['coverage']['processed']), areas=len(components),
                cameras=cameras, mesh=str(mesh.relative_to(root)), outputs=[a['file'] for a in delivery['artifacts']],
                stages=stages, split=dict(split))


def build_demo_data(root: Path, config: dict, logs_dir: Path | None) -> dict:
    return dict(schema_version=1, fps=30, size=[1920, 1080], pane=dict(PANE), intro=INTRO,
                jobs=[job_facts(root, job, logs_dir) for job in config['jobs']])
