"""Verified, versioned products; PART1 and reconstruction artifacts stay immutable."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

from .hybrid_tour import BUDGET
from .pipeline_state import atomic_json,workspace_path
from .provenance import sha256_file
from .pipeline_layout import resolve_run_dir,validate_job_id


def verify_bundle(root,bundle,*,input_sha256):
    if bundle.get('schema_version')!=1 or bundle.get('input_sha256')!=input_sha256:raise ValueError('Bundle video identity differs')
    names=[]
    for item in bundle['artifacts']:
        path=workspace_path(root,item['file'])
        if sha256_file(path)!=item['sha256'] or path.stat().st_size!=item['size_bytes']:raise ValueError('Bundle artifact checksum differs: '+item['file'])
        names.append(item['file'])
    if len(set(names))!=len(names):raise ValueError('Duplicate bundle artifacts')
    global_info = bundle.get('global_architecture')
    if global_info:
        references = [global_info['alignment']]
        if global_info.get('component'):
            references.extend(global_info['component'][key] for key in ('mesh', 'cameras', 'render_manifest'))
        if any(name not in names or not Path(name).parts or Path(name).parts[0] != 'outputs' for name in references):
            raise ValueError('Global artifact reference is not in verified output inventory')
    world = bundle.get('hybrid')
    if world:
        references = [world['component'][key] for key in ('mesh', 'cameras', 'render_manifest')] + [world['report']]
        if any(name not in names or not Path(name).parts or Path(name).parts[0] != 'outputs' for name in references):
            raise ValueError('World artifact reference is not in verified output inventory')
    return bundle


def _copy(source,destination):
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    digest=sha256_file(source)
    with Path(source).open('rb') as reader,destination.open('xb') as writer:shutil.copyfileobj(reader,writer,8*1024**2)
    if sha256_file(destination)!=digest:raise RuntimeError('Delivery transfer checksum differs')


def make_delivery(root,job_dir,bundle,*,delivery_root='end_product'):
    validate_job_id(bundle['job_id'])
    root=Path(root).resolve();base=workspace_path(root,delivery_root,must_exist=False)/bundle['job_id']
    if not base.resolve().is_relative_to(root/'end_product') or base.resolve().is_relative_to(root/'end_product/part1'):
        raise ValueError('Delivery must remain in end_product outside immutable PART1')
    base.mkdir(parents=True,exist_ok=True);number=1
    while (base/f'v{number:03d}').exists():number+=1
    delivery=base/f'v{number:03d}';delivery.mkdir()
    export=resolve_run_dir(root,bundle['tour_run']);data=json.loads((export/'tour-data.json').read_text())
    def denah(identifier,info):
        name=info['floorplan'].get('svg_file')
        if name and (export/name).is_file():_copy(workspace_path(export,name),delivery/'denah'/f'{identifier}.svg')
        image=export/(identifier+'-floorplan.png')
        if image.is_file():_copy(image,delivery/'denah'/f'{identifier}.png')
        topdown=export/(identifier+'-topdown.png')
        if topdown.is_file():_copy(topdown,delivery/'denah'/f'{identifier}-topdown.png')
    world=bundle.get('hybrid')
    if world:
        # One fused world: per-component meshes and denah stay in their stage attempts as evidence.
        info=next((x for x in data['components'] if x['id']=='world'),None)
        if info is None:raise ValueError('Fused world missing from tour')
        _copy(workspace_path(root,world['component']['mesh']),delivery/'mesh/world.glb')
        denah('world',info)
        _copy(workspace_path(root,world['report']),delivery/'reports/hybrid-fusion.json')
    for component in ([] if world else bundle['components']):
        identifier=component['id']
        if '/' in identifier or '\\' in identifier or identifier in ('.','..'):raise ValueError('Unsafe component ID')
        _copy(workspace_path(root,component['mesh']),delivery/'mesh'/f'{identifier}.glb')
        info=next((x for x in data['components'] if x['id']==identifier), None)
        if info is None:
            grouped = bundle.get('global_architecture', {}).get('aligned_components', [])
            if identifier not in grouped: raise ValueError('Local component missing from tour and global group')
            continue
        denah(identifier,info)
    global_info = bundle.get('global_architecture')
    if global_info:
        _copy(workspace_path(root, global_info['alignment']), delivery/'reports/global-alignment.json')
        if global_info.get('component'):
            _copy(workspace_path(root, global_info['component']['mesh']), delivery/'mesh/architecture.glb')
            for extension in ('svg', 'png'):
                plan = export/('architecture-floorplan.'+extension)
                if plan.is_file(): _copy(plan, delivery/'denah'/('architecture.'+extension))
            topdown = export/'architecture-topdown.png'
            if topdown.is_file(): _copy(topdown, delivery/'denah/architecture-topdown.png')
    (delivery/'room_tour').mkdir()
    result=subprocess.run(['node',str(root/'web/build.mjs'),'--data',str(export/'tour-data.json'),
                           '--output',str(delivery/'room_tour/index.html')],cwd=root,capture_output=True,text=True,check=False)
    # Parent directory is intentionally created explicitly; builder refuses output overwrite.
    if result.returncode:raise RuntimeError('HTML packaging failed: '+result.stderr[-1800:])
    size=(delivery/'room_tour/index.html').stat().st_size if world else 0
    if size>BUDGET:raise RuntimeError(f'HTML room tour melebihi 100 MB: {size/1024**2:.0f} MB')
    atomic_json(delivery/'reports/coverage.json',dict(bundle['coverage'],scope=bundle.get('scope')))
    atomic_json(delivery/'reports/component-failures.json',bundle.get('failed_components',[]))
    atomic_json(delivery/'calibration.json',dict(schema_version=1,scale_status='relative',components=[]))
    return delivery


def review_packet(root,job_dir,bundle,delivery,round_number=0,candidates=None):
    root=Path(root).resolve();world=bundle.get('hybrid');qa=([world['overview']] if world else [])+list(bundle.get('qa',[]))
    # Include product views after source/render evidence; all paths must be actual bundle or QA outputs.
    for path in delivery.rglob('*.png'):qa.append(str(path.relative_to(root)))
    qa=list(dict.fromkeys(qa))
    for path in qa:workspace_path(root,path)
    joined=('One world joined along the LingBot path; path breaks and low-detail ranges are named in the tour.' if world
            else 'Separate components are not spatially aligned.')
    packet=dict(schema_version=1,job_id=bundle['job_id'],scope=bundle.get('scope'),review_round=round_number,
      component_ids=['world'] if world else [x['id'] for x in bundle['components']],coverage=bundle['coverage'],scale_status='relative',
      failed_components=bundle.get('failed_components',[]),component_evidence=bundle.get('qa_component_evidence',{}),
      evidence=qa,delivery=str(delivery.relative_to(root)),candidate_ids=['baseline',*(candidates or {}).keys()],candidates=candidates or {},
      limitations=['Relative units; no measured reference.',joined,
                  'Temporal/frame coverage is not complete interior surface coverage.','Mild holes tolerated; missing observed areas must be reported.'])
    if world:packet['hybrid_qa']=world['qa']
    return packet


def finalize_delivery(root,delivery,bundle,review,review_dir,*,pending=False):
    root=Path(root).resolve();delivery=Path(delivery)
    if (delivery/'manifest.json').exists():raise FileExistsError('Delivery version already finalized')
    state='pending' if pending else 'unavailable';quality='unassessed'
    if review is not None:
        state={'accept':'passed','refine':'refine_requested','needs_capture':'needs_capture','needs_human_review':'needs_human_review'}[review['decision']]
        quality=review['quality_status']
        atomic_json(delivery/'reports/agent-review.json',review)
        if review_dir and (Path(review_dir)/'agent-review.md').is_file():_copy(Path(review_dir)/'agent-review.md',delivery/'reports/agent-review.md')
    scope=bundle.get('scope') or dict(kind='full_traversal',name=None)
    scope_label={'full_traversal':'Full traversal','single_room':'Single room','connected_area':'Connected area'}.get(scope.get('kind'),scope.get('kind','Unknown'))
    if scope.get('name'): scope_label += ' — '+scope['name']
    summary=('# Hasil rekonstruksi '+bundle['job_id']+'\n\n'
      f'Scope: {scope_label}.\n\nBuka [room tour](room_tour/index.html) di browser; HTML offline.\n\n'
      'Mesh detail: `mesh/`. Denah draft: `denah/`. Cakupan/review: `reports/`.\n\n'
      f'Review: {state}. Kualitas: {quality}. Skala: relatif; belum ada ukuran nyata.\n\n'
      +('Satu dunia: semua area video disatukan sepanjang lintasan LingBot. Batas dan bagian tanpa geometri: '
        '`reports/hybrid-fusion.json` dan daftar keterbatasan di HTML. ' if bundle.get('hybrid') else 'Komponen tetap terpisah. ')
      +'Denah irisan belum merupakan denah arsitektur final; furnitur dapat muncul sebagai garis. '
      'Kalibrasi ukuran pada HTML memerlukan jarak nyata dan tidak menjamin distorsi geometri telah tervalidasi.\n')
    if bundle.get('global_architecture'):
        info = bundle['global_architecture']
        summary += ('\nAlignment global: '+info['status']+'. Bukti: `reports/global-alignment.json`. '
                    'Fallback: '+', '.join(info['fallback_components'])+'.\n')
        if info.get('component'):
            summary += ('Kandidat gabungan: `mesh/architecture.glb`, denah `denah/architecture.*` dan pilihan Arsitektur gabungan pada HTML. '
                        'Triangle diamati digabung; belum global TSDF, pemulihan lubang, survei meter atau validasi kualitas.\n')
    with (delivery/'README.md').open('x') as stream:stream.write(summary)
    artifacts=[dict(file=str(p.relative_to(delivery)),sha256=sha256_file(p),size_bytes=p.stat().st_size)
               for p in sorted(delivery.rglob('*')) if p.is_file()]
    manifest=dict(schema_version=1,job_id=bundle['job_id'],scope=scope,execution_status='completed',review_status=state,
                  quality_status=quality,scale_status='relative',full_room_reconstruction_complete=False,
                  coverage=bundle['coverage'],failed_components=bundle.get('failed_components',[]),artifacts=artifacts)
    if bundle.get('global_architecture'):
        info = bundle['global_architecture']
        manifest['global_architecture'] = {key: info[key] for key in ('status', 'aligned_components', 'fallback_components')}
    if bundle.get('hybrid'):manifest['hybrid']=bundle['hybrid']['qa']
    with (delivery/'manifest.json').open('x') as stream:json.dump(manifest,stream,indent=2,allow_nan=False)
    atomic_json(delivery.parent/'latest.json',dict(delivery=delivery.name,review_status=state,quality_status=quality))
    return manifest


def clone_delivery(root,source,job_id,*,delivery_root=None):
    """Attach a manual review to exactly the reviewed product bytes in a new version."""
    validate_job_id(job_id)
    root=Path(root).resolve();source=Path(source).resolve()
    if not source.is_relative_to(root/'end_product') or source.is_relative_to(root/'end_product/part1'):raise ValueError('Product source escapes allowed products')
    base=(workspace_path(root,delivery_root,must_exist=False) if delivery_root else source.parent.parent)/job_id
    if not base.resolve().is_relative_to(root/'end_product') or base.resolve().is_relative_to(root/'end_product/part1'):raise ValueError('Product target escapes allowed products')
    number=1
    while (base/f'v{number:03d}').exists():number+=1
    destination=base/f'v{number:03d}';destination.mkdir(parents=True)
    for path in sorted(source.rglob('*')):
        relative=path.relative_to(source)
        if not path.is_file() or str(relative) in ('README.md','manifest.json','reports/agent-review.json','reports/agent-review.md'):continue
        _copy(path,destination/relative)
    return destination
