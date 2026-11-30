#!/usr/bin/env python3
"""Render the ArchiCon demo MP4 from finished jobs (local only, nothing recomputed)."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='outputs/demo/config.yaml')
    parser.add_argument('--output', default='outputs/demo/archicon-demo.mp4')
    parser.add_argument('--fetch-logs', action='store_true', help='Copy only progress.log files from the server (read-only)')
    parser.add_argument('--max-seconds', type=float, help='Render only the first N seconds (test render)')
    parser.add_argument('--data-only', action='store_true', help='Print demo-data.json and stop')
    args = parser.parse_args()
    from room_reconstruction import demo_data, demo_render
    if args.data_only:
        data = demo_data.build_demo_data(ROOT, demo_data.load_config(ROOT / args.config), ROOT / 'outputs/demo/logs')
        print(json.dumps(data, indent=1)[:4000])
        return
    out = demo_render.render(ROOT, ROOT / args.config, ROOT / args.output, fetch_logs=args.fetch_logs, max_seconds=args.max_seconds)
    print(f'Demo video → {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
