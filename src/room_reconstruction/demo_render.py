"""Render the demo MP4 locally: build the composition page, capture frames, overlay the source video."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess

from .demo_data import build_demo_data, load_config
from .pipeline_layout import resolve_run_dir
from .provenance import load_yaml

CHUNK_FRAMES = 300
CLI = ['npm', 'exec', '--yes', '--package', '@playwright/cli@0.1.22', '--', 'playwright-cli']


def overlay_filter(jobs: list[dict], scenes: dict, pane: dict, fps: int) -> str:
    """ffmpeg filter_complex: input 0 is the frame sequence, input i+1 is job i's source video."""
    parts, last = [], '0:v'
    w, h = pane['w'], pane['h']
    for n, scene in enumerate(s for s in scenes['scenes'] if s['id'] == 'split'):
        split = jobs[scene['job']]['split']
        t0, t1 = scene['start'] / fps, scene['end'] / fps
        parts.append(f"[{scene['job'] + 1}:v]trim=start={split['start']:.3f}:end={split['end']:.3f},"
                     f"setpts=(PTS-STARTPTS)/{float(split['speed'])}+{t0:.3f}/TB,fps={fps},"
                     f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x262626,"
                     f"setsar=1[v{n}]")
        parts.append(f"[{last}][v{n}]overlay={pane['x']}:{pane['y']}:enable='between(t,{t0:.3f},{t1:.3f})'[o{n}]")
        last = f'o{n}'
    parts.append(f'[{last}]null[out]')
    return ';'.join(parts)


def fetch_progress_logs(root: Path, run_ids: list[str], dest: Path, transport: dict) -> None:
    """Read-only copy of each run's progress.log from the server; a missing log fails that rsync only (macOS openrsync has no --ignore-missing-args)."""
    root = Path(root).resolve()
    for run_id in dict.fromkeys(run_ids):
        relative = resolve_run_dir(root, run_id).relative_to(root)
        target = Path(dest) / run_id / 'progress.log'
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['rsync', '-az',
                        f"{transport['ssh_target']}:{transport['project_root']}/{relative}/progress.log", str(target)],
                       check=False, capture_output=True, timeout=60)


def _cli(session, *args, timeout=600):
    result = subprocess.run(CLI + [f'-s={session}', *args], capture_output=True, text=True, timeout=timeout, check=True)
    return result.stdout


def capture_frames(page: Path, frames_dir: Path, limit: int | None) -> dict:
    """Screenshot every frame of the page; returns the page's scene timeline."""
    frames_dir.mkdir(parents=True)
    config = page.parent / 'playwright.json'
    config.write_text(json.dumps(dict(allowUnrestrictedFileAccess=True, outputDir=str(page.parent), browser=dict(
        contextOptions=dict(viewport=dict(width=1920, height=1080), deviceScaleFactor=1)))))
    session = 'demo_' + datetime.now(timezone.utc).strftime('%H%M%S')
    try:
        _cli(session, 'open', '--config', str(config), page.as_uri())
        ready = '''async page => { await page.waitForFunction(() => window.__DEMO_READY__ || window.__DEMO_ERROR__, null, {timeout: 300000});
          await page.evaluate(() => document.fonts.ready);
          return await page.evaluate(() => ({error: window.__DEMO_ERROR__ || null, timeline: window.__DEMO_TIMELINE__,
            layout: window.__DEMO_READY__ ? window.__DEMO_LAYOUT__() : []})); }'''
        match = re.search(r'### Result\s*\n([^\n]+)', _cli(session, 'run-code', ready))
        state = json.loads(match.group(1)) if match else {'error': 'no result from page'}
        if state['error']:
            raise RuntimeError('Demo page failed: ' + state['error'])
        if state['layout']:
            raise RuntimeError('Demo text layout overlaps or leaves the frame: ' + '; '.join(state['layout'][:8]))
        timeline = state['timeline']
        total = timeline['total'] if limit is None else min(timeline['total'], limit)
        for start in range(0, total, CHUNK_FRAMES):
            end = min(total, start + CHUNK_FRAMES)
            script = f'''async page => {{ for (let f = {start}; f < {end}; f += 1) {{
              await page.evaluate((n) => window.seek(n), f);
              await page.screenshot({{path: {json.dumps(str(frames_dir))} + '/' + String(f).padStart(5, '0') + '.png'}});
            }} return {end}; }}'''
            done = re.search(r'### Result\s*\n([^\n]+)', _cli(session, 'run-code', script))
            if not done or done.group(1).strip() != str(end):
                raise RuntimeError(f'Frame capture chunk {start}-{end} returned no result')
        found = len(list(frames_dir.glob('*.png')))
        if found != total:
            raise RuntimeError(f'Captured {found} frames, expected {total}')
        return dict(timeline, captured=total)
    finally:
        try:
            _cli(session, 'close', timeout=60)
        except subprocess.SubprocessError:
            pass


def render(root: Path, config_path: Path, out_path: Path, *, fetch_logs: bool, max_seconds: float | None) -> Path:
    root = Path(root).resolve(); demo = root / 'outputs/demo'
    out = Path(out_path).resolve()
    if not out.is_relative_to(demo) or out.suffix != '.mp4':
        raise ValueError('Demo output must be an .mp4 under outputs/demo')
    if out.exists():
        raise FileExistsError(f'Demo output already exists: {out.relative_to(root)}')
    config = load_config(config_path)
    logs = demo / 'logs'
    if fetch_logs:
        profile = load_yaml(root / 'configs/paths.local.yaml')['server']
        bundles = [json.loads((root / 'outputs/jobs' / job['job_id'] / 'bundle.json').read_text()) for job in config['jobs']]
        runs = [b[k] for b in bundles for k in ('audit_run', 'camera_run', 'tour_run')]
        runs += [c[k] for b in bundles for c in b['components'] for k in ('depth_run', 'surface_run', 'render_run')]
        fetch_progress_logs(root, runs, logs, profile)
    data = build_demo_data(root, config, logs)
    work = demo / ('build-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'))
    work.mkdir(parents=True)
    (work / 'demo-data.json').write_text(json.dumps(data))
    subprocess.run(['node', str(root / 'web/demo/build.mjs'), '--data', str(work / 'demo-data.json'),
                    '--output', str(work / 'index.html')], check=True, timeout=300)
    limit = None if max_seconds is None else round(max_seconds * data['fps'])
    timeline = capture_frames(work / 'index.html', work / 'frames', limit)
    inputs = ['-framerate', str(data['fps']), '-i', str(work / 'frames/%05d.png')]
    for job in data['jobs']:
        inputs += ['-i', str(root / job['video'])]
    partial = work / 'demo.part.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', *inputs, '-filter_complex', overlay_filter(data['jobs'], timeline, data['pane'], data['fps']),
                    '-map', '[out]', '-frames:v', str(timeline['captured']), '-r', str(data['fps']),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-an', str(partial)], check=True, timeout=3600)
    os.link(partial, out)  # Exclusive: fails if the output appeared meanwhile.
    partial.unlink()
    return out
