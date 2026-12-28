"""Deterministic worker_pkg tarball bundler and 1-line systemd installer."""

from __future__ import annotations

import gzip
import hashlib
import io
import re
import tarfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
APP_ROOT = HERE.parent
WORKER_PKG_DIR = APP_ROOT / "worker_pkg"


def addon_version() -> str:
    for cand in (APP_ROOT / "config.yaml", Path("/app/config.yaml")):
        if cand.is_file():
            m = re.search(r'^version:\s*"?([\w.\-]+)"?', cand.read_text(encoding="utf-8"), re.M)
            if m:
                return m.group(1)
    vf = WORKER_PKG_DIR / "VERSION"
    return vf.read_text(encoding="utf-8").strip() if vf.is_file() else "0.1.0"


class WorkerBundler:
    """Bundles worker_pkg/ once at startup for self-updating GPU workers."""

    def __init__(self, out_path: Path = Path("/tmp/bird-watch-worker.tar.gz")) -> None:
        self.out_path = out_path
        self.version = addon_version()
        self.sha256 = ""
        self.size_bytes = 0
        self.build()

    def build(self) -> None:
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                files = sorted(
                    p for p in WORKER_PKG_DIR.rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc")
                )
                for p in files:
                    rel = p.relative_to(WORKER_PKG_DIR).as_posix()
                    data = p.read_bytes()
                    if rel == "VERSION":
                        data = (self.version + "\n").encode("utf-8")
                    info = tarfile.TarInfo(name=rel)
                    info.size = len(data)
                    info.mtime = 0
                    info.mode = 0o644
                    info.uid = 0
                    info.gid = 0
                    info.uname = "root"
                    info.gname = "root"
                    tf.addfile(info, io.BytesIO(data))
        raw = buf.getvalue()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.size_bytes = len(raw)
        self.out_path.write_bytes(raw)

    def manifest(self) -> dict[str, Any]:
        return {
            "code_version": self.version,
            "package_sha256": self.sha256,
            "package_size": self.size_bytes,
        }


def render_install_script(hub_url: str, pair_code: str, restream_url: str) -> str:
    hub_clean = hub_url.rstrip("/")
    restream_clean = restream_url.rstrip("/")
    return f"""#!/usr/bin/env bash
set -euo pipefail

HUB_URL="{hub_clean}"
PAIR_CODE="{pair_code}"
RESTREAM_URL="{restream_clean}"
BASE_DIR="/opt/bird-watch-worker"

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run as root (curl ... | sudo bash)" >&2
  exit 1
fi

echo "==> Installing Bird Watch GPU worker into $BASE_DIR"
mkdir -p "$BASE_DIR/releases" "$BASE_DIR/cache/hf" "$BASE_DIR/cache/ultralytics" "$BASE_DIR/clips"

if ! command -v ffmpeg >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq ffmpeg
fi

if [ ! -x "$BASE_DIR/venv/bin/python" ]; then
  python3 -m venv "$BASE_DIR/venv"
  "$BASE_DIR/venv/bin/pip" install --upgrade pip -q
fi

HOSTNAME_STR="$(hostname 2>/dev/null || echo bird-worker)"
PAIR_JSON="$(curl -fsSL -X POST "$HUB_URL/api/worker/pair" \\
  -H 'Content-Type: application/json' \\
  -d "{{\\"code\\":\\"$PAIR_CODE\\",\\"hostname\\":\\"$HOSTNAME_STR\\"}}")"

WORKER_TOKEN="$("$BASE_DIR/venv/bin/python" -c 'import json,sys; print(json.loads(sys.argv[1])["token"])' "$PAIR_JSON")"
WORKER_ID="$("$BASE_DIR/venv/bin/python" -c 'import json,sys; print(json.loads(sys.argv[1])["worker_id"])' "$PAIR_JSON")"
echo "==> Paired as $WORKER_ID"

cat >"$BASE_DIR/secrets.env" <<EOF
HUB_URL=${{HUB_URL}}
WORKER_TOKEN=${{WORKER_TOKEN}}
RESTREAM_URL=${{RESTREAM_URL}}
EOF
chmod 600 "$BASE_DIR/secrets.env"

MANIFEST="$(curl -fsSL -H "Authorization: Bearer $WORKER_TOKEN" "$HUB_URL/api/worker/manifest")"
PKG_VER="$("$BASE_DIR/venv/bin/python" -c 'import json,sys; print(json.loads(sys.argv[1])["code_version"])' "$MANIFEST")"
PKG_SHA="$("$BASE_DIR/venv/bin/python" -c 'import json,sys; print(json.loads(sys.argv[1])["package_sha256"])' "$MANIFEST")"
REL_DIR="$BASE_DIR/releases/${{PKG_VER}}-${{PKG_SHA:0:8}}"
TMP_TGZ="$BASE_DIR/releases/.init.tar.gz"

echo "==> Downloading worker package v$PKG_VER"
curl -fsSL -H "Authorization: Bearer $WORKER_TOKEN" "$HUB_URL/api/worker/package.tar.gz" -o "$TMP_TGZ"
ACTUAL_SHA="$(sha256sum "$TMP_TGZ" | awk '{{print $1}}')"
if [ "$ACTUAL_SHA" != "$PKG_SHA" ]; then
  echo "ERROR: SHA-256 mismatch" >&2
  rm -f "$TMP_TGZ"
  exit 1
fi

rm -rf "$REL_DIR" && mkdir -p "$REL_DIR"
tar -xzf "$TMP_TGZ" -C "$REL_DIR"
rm -f "$TMP_TGZ"
printf '%s\\n' "$PKG_SHA" >"$REL_DIR/.package_sha256"

echo "==> Installing PyTorch (CUDA if NVIDIA GPU present) + YOLO + BioCLIP-2 dependencies"
if command -v nvidia-smi >/dev/null 2>&1; then
  "$BASE_DIR/venv/bin/pip" install --no-input -q --extra-index-url https://download.pytorch.org/whl/cu130 torch torchvision
else
  "$BASE_DIR/venv/bin/pip" install --no-input -q torch torchvision
fi
"$BASE_DIR/venv/bin/pip" install --no-input -q -r "$REL_DIR/requirements.txt"

ln -sfn "$REL_DIR" "$BASE_DIR/current"

cat >/etc/systemd/system/bird-watch-worker.service <<'UNIT'
[Unit]
Description=Bird Watch Opportunistic GPU Worker (YOLO + BioCLIP-2)
After=network-online.target arbiter.service
Wants=network-online.target

[Service]
WorkingDirectory=/opt/bird-watch-worker
EnvironmentFile=/opt/bird-watch-worker/secrets.env
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONPATH=/opt/bird-watch-worker/current
Environment=HF_HOME=/opt/bird-watch-worker/cache/hf
Environment=YOLO_CONFIG_DIR=/opt/bird-watch-worker/cache/ultralytics
Environment=BIRD_WATCH_HOME=/opt/bird-watch-worker
ExecStart=/opt/bird-watch-worker/venv/bin/python -m bird_worker.worker
SuccessExitStatus=75
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable bird-watch-worker.service
systemctl restart bird-watch-worker.service
echo "==> Bird Watch worker $WORKER_ID installed and running (v$PKG_VER)!"
"""
