"""Continuity camera attempt and the manual loop check that gates it before depth.

Server side: choose_camera runs inside run_server. Laptop side: the controller fetches
evidence and records the user's decision; resume replays the cached stages.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from .pipeline_state import AwaitingLoopCheck, WaitingResources, atomic_json
from .provenance import sha256_file

DECISION_FILE = 'loop-check-decision.json'
STATE_FILE = 'loop-check.json'
DECISIONS = ('approved', 'rejected')


def _state(job_dir, status, **values):
    atomic_json(Path(job_dir) / STATE_FILE, dict(status=status, **values))


def accepted_areas(root, camera):
    """Accepted, non-redundant camera areas with their registered frames, as run_server would select them.

    Extreme trajectory outliers are dropped from the frame list instead of quarantined: this only
    counts areas and reads poses, it never feeds depth. Ids follow select_components (main, component_NNN).
    """
    from .full_take import trajectory_outliers
    root, camera = Path(root).resolve(), Path(camera).resolve()
    report = json.loads((camera / 'report.json').read_text())
    candidates = []
    for row in report.get('components', []):
        directory = (camera / row['path']).resolve()
        if row.get('accepted') is not True or not directory.is_relative_to(camera):
            continue
        frames = json.loads((directory / 'undistorted/cameras.json').read_text())['frames']
        excluded = {r['frame_id'] for r in trajectory_outliers(frames)}
        frames = sorted((f for f in frames if f['frame_id'] not in excluded), key=lambda f: (f['timestamp_seconds'], f['frame_id']))
        candidates.append((str(directory.relative_to(root)), frames))
    candidates.sort(key=lambda item: (-len(item[1]), item[0]))
    used, areas = set(), []
    for relative, frames in candidates:
        ids = {f['frame_id'] for f in frames}
        if ids <= used:
            continue
        index = len(areas)
        areas.append(dict(id='main' if index == 0 else f'component_{index:03d}', camera_component=relative, frames=frames))
        used |= ids
    return areas


def overlapping_areas(areas):
    """[id_a, id_b] pairs of areas that share a registered frame: S06G would stack their TSDFs."""
    frames = [(area['id'], {f['frame_id'] for f in area['frames']}) for area in areas]
    return [[a, b] for i, (a, mine) in enumerate(frames) for b, theirs in frames[i + 1:] if mine & theirs]


def continuity_params(audit, camera, config, settings):
    return dict(audit_run=audit.name, config=config, threads=4, matching='sequential',
                overlap=settings.get('overlap', 32), quadratic_overlap=True, loop_detection=True,
                vocab_tree_path=settings.get('vocab_tree_path', 'models/colmap/vocab_tree_faiss_flickr100K_words256K.bin'),
                seed_database_run=camera.name, seed_features_only=True,
                fixed_intrinsics_from=settings.get('fixed_intrinsics_from', 'component_000'),
                min_model_size=settings.get('min_model_size', 10), merge_shared_models=True)


def choose_camera(root, job_dir, job, audit, camera, runner, common, config):
    """Return the camera run depth should use, or raise AwaitingLoopCheck until the user decides."""
    from .pipeline_steps import _json, _validate_camera, stage_command
    root, job_dir = Path(root).resolve(), Path(job_dir).resolve()
    settings = (job.get('processing') or {}).get('continuity') or {}
    if settings.get('enabled') is not True:
        return camera
    if len(accepted_areas(root, camera)) <= 1:
        return camera
    base = dict(baseline_run=camera.name)
    try:
        params = continuity_params(audit, camera, config, settings)
        continuity = runner.run('S03_continuity', [audit, root / config, camera], params,
                                stage_command(root, 'camera', **params), expected=('report.json', 'manifest.json'), **common)
        _validate_camera(root, continuity, audit, job['input_sha256'])
        overlaps = overlapping_areas(accepted_areas(root, continuity))
    except WaitingResources:
        raise
    except Exception as exc:  # The baseline stays valid; a failed experiment never blocks the job.
        _state(job_dir, 'continuity_failed', reason=f'{type(exc).__name__}: {exc}', **base)
        return camera
    if overlaps:  # Unmerged overlapping areas give double surfaces; separate wings may proceed.
        _state(job_dir, 'continuity_overlap_unmerged', overlaps=overlaps, continuity_run=continuity.name, **base)
        return camera
    params = dict(audit_run=audit.name, baseline_run=camera.name, continuity_run=continuity.name,
                  min_gap_seconds=settings.get('min_gap_seconds', 20), max_pairs=settings.get('max_pairs', 8))
    pairs_run = runner.run('S03L_loop_pairs', [audit, camera, continuity], params,
                           stage_command(root, 'loop_pairs', **params), expected=('loop-pairs.json',), **common)
    evidence = pairs_run / 'loop-pairs.json'
    binding = dict(base, continuity_run=continuity.name, pairs_run=pairs_run.name, loop_pairs_sha256=sha256_file(evidence))
    if not _json(evidence).get('pairs'):
        _state(job_dir, 'no_new_links', **binding)
        return camera
    decision_path = job_dir / DECISION_FILE
    decision = _json(decision_path) if decision_path.is_file() else None
    # The decision is bound to the evidence content: a rerun that reproduces the same pair list
    # (same SHA-256) keeps it; different evidence waits for a new user check.
    if decision and decision.get('loop_pairs_sha256') == binding['loop_pairs_sha256']:
        if decision.get('decision') not in DECISIONS:
            raise ValueError('Loop-check decision must be approved or rejected')
        _state(job_dir, 'decided', decision=decision['decision'], **binding)
        return continuity if decision['decision'] == 'approved' else camera
    _state(job_dir, 'awaiting', **binding)
    raise AwaitingLoopCheck(pairs_run.name)


def record_loop_decision(root, job, decision):
    """Write the user's decision once, bound to the fetched pairs run and its SHA."""
    from .pipeline_layout import job_dir
    if decision not in DECISIONS:
        raise ValueError('Keputusan cek loop harus approved atau rejected')
    directory = job_dir(root, job['job_id'])
    state_path = directory / 'qa/loop-check' / STATE_FILE
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    target = directory / DECISION_FILE
    if target.is_file():
        saved = json.loads(target.read_text())
        if saved.get('loop_pairs_sha256') != state.get('loop_pairs_sha256') and state.get('status') == 'awaiting':
            # Decision for older evidence: keep it beside the job, then record the new one.
            kept = directory / f"loop-check-decision.superseded-{str(saved.get('loop_pairs_sha256', 'unknown'))[:12]}.json"
            with kept.open('x') as stream:
                json.dump(saved, stream)
            target.unlink()
        elif saved.get('decision') == decision:
            return saved
        else:
            raise ValueError('Keputusan cek loop sudah tersimpan')
    if state.get('status') != 'awaiting':
        raise ValueError('Job tidak sedang menunggu cek loop')
    evidence = directory / 'qa/loop-check/loop-pairs.json'
    if not evidence.is_file() or sha256_file(evidence) != state.get('loop_pairs_sha256'):
        raise ValueError('Bukti cek loop lokal tidak cocok dengan server')
    payload = dict(schema_version=1, decision=decision, pairs_run=state['pairs_run'],
                   loop_pairs_sha256=state['loop_pairs_sha256'], decided_at=datetime.now(timezone.utc).isoformat())
    with target.open('x') as stream:  # Exclusive: a decision is never changed.
        json.dump(payload, stream)
    return payload
