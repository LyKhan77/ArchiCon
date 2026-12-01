"""Free server space on a finished job without touching what a delivery or later stage reads.

Only the latest passed attempt of each stage is considered, and only its recorded artifacts:
- depth window predictions (`window_*/` in `S05_depth_*`): S06 reads the per-frame files only;
- PLY meshes with a same-stem GLB (`S06_surface_*`): only the already-passed S06R reads them;
- identical files across attempts are hardlinked after a fresh re-hash (lossless).
A compacted stage no longer matches its recorded artifacts, so StageRunner recomputes it.
"""
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .pipeline_layout import job_dir, resolve_run_dir
from .pipeline_state import FileLock
from .provenance import sha256_file


def _attempts(root, directory):
    """[(stage, run directory, {name: sha256})] for the latest passed record of every stage."""
    stages = json.loads((directory / 'stages.json').read_text())
    out = []
    for stage, records in sorted(stages.items()):
        record = next((r for r in reversed(records) if r.get('status') == 'passed'), None)
        if record:
            out.append((stage, resolve_run_dir(root, record['run_id']), record.get('artifacts', {})))
    return out


def plan_compaction(root, job_id):
    """Return {'removed', 'linked', 'bytes'}; paths are relative to root. Changes nothing."""
    root = Path(root).resolve(); directory = job_dir(root, job_id)
    removed, candidates = [], {}
    for stage, run, artifacts in _attempts(root, directory):
        for name, digest in sorted(artifacts.items()):
            path = run / name
            if not path.is_file():
                continue
            kind = None
            if stage.startswith('S05_depth_') and Path(name).parts[0].startswith('window_') and len(Path(name).parts) > 1:
                kind = 'depth_windows'
            elif stage.startswith('S06_surface_') and path.suffix == '.ply' and path.with_suffix('.glb').is_file():
                kind = 'ply_twin'
            row = dict(path=str(path.relative_to(root)), size_bytes=path.stat().st_size, sha256=digest)
            if kind:
                removed.append(dict(row, kind=kind))
            else:
                candidates.setdefault((digest, row['size_bytes']), []).append(path)
    linked = []
    for (digest, size), paths in sorted(candidates.items()):
        if len(paths) < 2 or len({p.stat().st_ino for p in paths}) < 2:
            continue
        same = sorted(p for p in paths if sha256_file(p) == digest)
        if len(same) < 2 or len({p.stat().st_ino for p in same}) < 2:
            continue
        keep = same[0]
        others = [p for p in same[1:] if p.stat().st_ino != keep.stat().st_ino]
        linked.append(dict(sha256=digest, size_bytes=size, keep=str(keep.relative_to(root)),
                           paths=[str(p.relative_to(root)) for p in [keep, *others]]))
    sizes = {kind: sum(r['size_bytes'] for r in removed if r['kind'] == kind) for kind in ('depth_windows', 'ply_twin')}
    sizes['linked'] = sum(g['size_bytes'] * (len(g['paths']) - 1) for g in linked)
    sizes['total'] = sum(sizes.values())
    return dict(removed=removed, linked=linked, bytes=sizes)


def apply_compaction(root, job_id):
    """Apply the plan under the job's worker lock; write compaction/compaction-NNN.json when anything changed."""
    root = Path(root).resolve(); directory = job_dir(root, job_id)
    with FileLock(directory / 'worker.lock'):
        plan = plan_compaction(root, job_id)
        if plan['bytes']['total'] == 0:
            return dict(plan, record=None)
        for group in plan['linked']:
            keep = root / group['keep']
            for name in group['paths'][1:]:
                path = root / name; temporary = path.with_name(path.name + '.compact-tmp')
                os.link(keep, temporary); os.replace(temporary, path)
        windows = set()
        for row in plan['removed']:
            path = root / row['path']
            if row['kind'] == 'depth_windows':
                windows.add(path.parent)
            else:
                path.unlink()
        for window in sorted(windows, key=lambda p: -len(p.parts)):
            shutil.rmtree(window)
        record = dict(plan, created_at=datetime.now(timezone.utc).isoformat())
        folder = directory / 'compaction'; folder.mkdir(exist_ok=True)
        number = 1
        while True:
            path = folder / f'compaction-{number:03d}.json'
            try:
                with path.open('x') as stream:
                    json.dump(record, stream, indent=2); stream.write('\n')
                break
            except FileExistsError:
                number += 1
        return dict(record, record=path.name, record_path=str(path.relative_to(root)))
