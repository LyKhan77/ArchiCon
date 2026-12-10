"""Hybrid stages inside run_server: the S02T LingBot trajectory, then S06H place, bridges and fuse into one world.

When Hybrid cannot run for a video the job stops with a readable reason and re-recording guidance (HybridStop); it
never falls back to a delivery of separate areas.
"""
from pathlib import Path

from .pipeline_layout import job_asset
from .provenance import sha256_file

CAPTURE_HINT = 'Lihat laporan Kualitas Rekaman di dashboard untuk bagian yang blur atau minim detail.'
STOPS = {
    'trajectory_too_long': 'Video terlalu panjang untuk satu lintasan LingBot: memori GPU habis pada interval keyframe 16. '
                           'Rekam ulang dalam beberapa take yang lebih pendek.',
    'root_fit_failed': 'Kamera COLMAP tidak bisa ditempatkan pada lintasan LingBot. '
                       'Rekam ulang dengan gerakan lebih pelan di area bertekstur.',
    'placement_inconsistent': 'Area video tidak bisa disatukan menjadi satu dunia tanpa lapisan bertumpuk. '
                              'Rekam ulang dengan gerakan lebih pelan di area bertekstur.',
}
NO_COMPONENT = 'Tidak ada area kamera yang valid. Rekam ulang dengan gerakan lebih pelan di area bertekstur. '
FUSE_OUTPUTS = ('world.glb', 'undistorted/cameras.json', 'render-manifest.json', 'component.json', 'overview.png',
                'report.json')


class HybridStop(ValueError):
    """Hybrid cannot run for this video: the reason names the cause and the capture report."""


def _steps():
    from . import pipeline_steps  # pipeline_steps imports this module by name
    return pipeline_steps


def _run_stage(runner, stage, inputs, params, command, **options):
    from .pipeline_state import StageExecutionError
    try:
        return runner.run(stage, inputs, params, command, **options)
    except StageExecutionError as exc:
        stop = exc.stage_status.get('stop')
        if stop in STOPS:
            raise HybridStop(STOPS[stop] + ' ' + CAPTURE_HINT) from exc
        raise


def check_trajectory(run, audit):
    steps = _steps()
    steps._status(run, 'hybrid_trajectory', 'complete')
    if steps._json(run / 'report.json').get('audit_run') != audit.name:
        raise ValueError('Trajectory audit provenance mismatch')


def trajectory_stage(root, job_dir, audit, machine_config, runner, common):
    """S02T_trajectory on the GPU; a video too long for one LingBot path stops the job."""
    steps = _steps()
    params = dict(audit_run=audit.name, config=machine_config)
    run = _run_stage(runner, 'S02T_trajectory', [audit, root / machine_config, root / 'configs/models.yaml'], params,
                     steps.stage_command(root, 'trajectory', **params), gpu=True,
                     expected=('predictions.npz', 'report.json'), **common)
    check_trajectory(run, audit)
    return run


def world_coverage(audit_ids, placed_ids, bridge_rows):
    """Frames with geometry in the world: placed frames and fused (accepted or unverified) bridges."""
    fused = {row['frame_id'] for row in bridge_rows if row['verdict'] in ('accepted', 'unverified')}
    processed = (set(placed_ids) | fused) & set(audit_ids)
    return dict(attempted=len(audit_ids), processed=len(processed), gaps=[f for f in audit_ids if f not in processed],
                full_room_reconstruction_complete=False)


def world_artifacts(root, info):
    """Verify the fused world is the hash-bound output of its runs; return the files the bundle must carry."""
    steps = _steps()
    runs = {key: steps._run(root, info[key]) for key in ('place_run', 'bridges_run', 'fuse_run')}
    fuse = runs['fuse_run']
    component = steps._json(fuse / 'component.json')
    if component != info['component'] or component.get('id') != 'world':
        raise ValueError('World component differs from its fuse run')
    mesh, cameras, manifest = (steps._local(root, component[key], outputs=True) for key in ('mesh', 'cameras', 'render_manifest'))
    if not all(path.is_relative_to(fuse) and path.is_file() for path in (mesh, cameras, manifest)):
        raise ValueError('World component files must be in its fuse run')
    render = steps._json(manifest)
    if [a['sha256'] for a in render.get('artifacts', []) if a['file'] == mesh.name] != [sha256_file(mesh)]:
        raise ValueError('World mesh SHA mismatch')
    if [v for k, v in render.get('input_and_source_hashes', {}).items() if k.endswith('/undistorted/cameras.json')] \
            != [sha256_file(cameras)]:
        raise ValueError('World camera SHA mismatch')
    steps._output_hashes(root, steps._json(fuse / 'report.json')['inputs'])
    return ([mesh, cameras, manifest, fuse / 'component.json', fuse / 'overview.png']
            + [run / name for run in runs.values() for name in ('report.json', 'status.json')])


def _placement_matches(steps, place, components):
    report = steps._json(place / 'report.json')
    return report.get('depth_runs') == {row['id']: row['depth_run'] for row in components}


def hybrid_world(root, job_dir, job, audit, trajectory, components, runner, common, reuse):
    """S06H_place, S06H_bridges and S06H_fuse on the GPU, skipping each stage `reuse` names; returns the world info."""
    steps = _steps()
    machine_config = str(steps._local(root, job['machine_config']).relative_to(root))
    depth = [steps._run(root, row['depth_run']) for row in components]
    predictions, manifest = trajectory / 'predictions.npz', audit / 'frame_manifest.json'
    base = dict(schema_version=1, input_sha256=job['input_sha256'], audit_run=audit.name, trajectory_run=trajectory.name)
    reuse = dict(reuse or {})
    if reuse.get('place_run') and not _placement_matches(steps, steps._run(root, reuse['place_run']), components):
        reuse = {}  # the components changed (a refinement lost one): the world is built again from the survivors

    def stage(name, key, config_name, config, inputs, expected):
        if reuse.get(key):
            run = steps._run(root, reuse[key])
        else:
            path = job_asset(root, job_dir, 'config', config_name)
            steps._write(path, config)
            params = dict(config=str(path.relative_to(root)))
            run = _run_stage(runner, name, [path, *inputs], params, steps.stage_command(root, key[:-4], **params),
                             gpu=True, expected=expected, **common)
        steps._status(run, 'hybrid_' + key[:-4], 'complete')
        return run

    rows = [dict(id=row['id'], camera_component=row['camera_component'], depth_run=row['depth_run']) for row in components]
    place = stage('S06H_place', 'place_run', 'hybrid-place.json', dict(base, components=rows),
                  [predictions, manifest, *depth], ('poses.npz', 'report.json'))
    if not _placement_matches(steps, place, components):
        raise ValueError('Placement depth runs differ from the job components')
    cameras = [steps._local(root, row['camera_component'], outputs=True) for row in components]
    bridges = stage('S06H_bridges', 'bridges_run', 'hybrid-bridges.json',
                    dict(base, place_run=place.name, machine_config=machine_config, components=rows,
                         depth_resolution=int(job.get('processing', {}).get('depth_resolution', 504))),
                    [place, predictions, audit, *depth, *cameras, root / 'configs/models.yaml', root / machine_config],
                    ('report.json',))
    fuse_rows = [dict(row, surface_run=full['surface_run'], render_manifest=full['render_manifest'], cameras=full['cameras'])
                 for row, full in zip(rows, components)]
    files = [steps._local(root, row[key], outputs=True) for row in components for key in ('render_manifest', 'cameras')]
    fuse = stage('S06H_fuse', 'fuse_run', 'hybrid-fuse.json',
                 dict(base, place_run=place.name, bridges_run=bridges.name, components=fuse_rows),
                 [place, bridges, predictions, manifest, *depth, *(steps._run(root, row['surface_run']) for row in components),
                  *files], FUSE_OUTPUTS)
    report, place_report = steps._json(fuse / 'report.json'), steps._json(place / 'report.json')
    placed = {row['frame_id'] for row in steps._json(fuse / 'undistorted/cameras.json')['frames'] if row.get('source') == 'placed'}
    owned = report['meshes']['owned']
    info = dict(place_run=place.name, bridges_run=bridges.name, fuse_run=fuse.name,
                component=steps._json(fuse / 'component.json'),
                report=str((fuse / 'report.json').relative_to(root)), overview=str((fuse / 'overview.png').relative_to(root)),
                coverage=world_coverage([f['frame_id'] for f in steps._json(manifest)['frames']], placed, report['bridges']),
                qa=dict(path_breaks=len(report['path']['breaks']), low_detail_frames=report['low_detail']['frames'],
                        unverified_share=report['unverified']['integrated_pixel_share'],
                        stacking=owned['stacking'].get('fraction'), floaters_p90=owned['floaters']['p90'],
                        demoted=sorted(c for c, r in place_report['placement']['rejected'].items() if r == 'junction')))
    world_artifacts(root, info)
    return info
