#!/bin/sh
# Start the ArchiCon dashboard. Default: this machine only. With --lan: also on the LAN behind an access link.
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/python scripts/serve_dashboard.py "$@"
