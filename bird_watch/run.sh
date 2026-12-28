#!/usr/bin/env bash
set -euo pipefail
mkdir -p /data/media/full /data/media/crops /data/media/clips
exec python3 -m app.main
