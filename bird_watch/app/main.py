"""Bird Watch HA App: Ingress Web UI (:8099) + Worker Sync/Upload API (:8767)."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import secrets
import signal
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

from .birdnet import BirdNETBridge
from .bundler import WorkerBundler, render_install_script
from .db import BirdWatchDB
from .mqtt_ha import BirdWatchMQTT
from .species import normalize_species_key

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("bird_watch.main")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _load_options(data_dir: Path) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "stream_name": "birds_camera",
        "sub_stream_name": "birds_camera_sub",
        "go2rtc_url": "http://ccab4aaf-frigate-fa:1984",
        "restream_url": "rtsp://ccab4aaf-frigate-fa:8554",
        "worker_restream_url": "",
        "advertise_url": "",
        "birdnet_url": "http://db21ed7f-birdnet-go:8080",
        "birdnet_mqtt_topic": "birdnet",
        "birdnet_camera_source": "Birds camera",
        "detect_every_s": 2,
        "yolo_confidence": 0.30,
        "bioclip_min_confidence": 0.20,
        "audio_window_s": 60,
        "retention_days": 30,
        "max_storage_mb": 4096,
    }
    p = data_dir / "options.json"
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8")) or {}
            defaults.update({k: v for k, v in loaded.items() if v is not None})
        except Exception as exc:
            log.warning("Failed to read options.json: %s", exc)
    return defaults


def _supervisor_host_ip() -> str:
    token = os.environ.get("SUPERVISOR_TOKEN")
    if not token:
        return ""
    try:
        req = urllib.request.Request(
            "http://supervisor/network/info",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read().decode("utf-8"))
        for iface in (body.get("data") or {}).get("interfaces") or []:
            if not iface.get("connected"):
                continue
            ipv4 = iface.get("ipv4") or {}
            for addr in ipv4.get("address") or []:
                ip = str(addr).split("/")[0]
                if ip and not ip.startswith("127."):
                    return ip
    except Exception:
        pass
    return ""


class BirdWatchApp:
    def __init__(self, data_dir: Path, ingress_port: int = 8099, worker_port: int = 8767) -> None:
        self.data_dir = data_dir
        self.ingress_port = ingress_port
        self.worker_port = worker_port
        self.options = _load_options(data_dir)
        self.db = BirdWatchDB(data_dir)
        self.bundler = WorkerBundler()
        self.birdnet = BirdNETBridge(
            self.db,
            str(self.options.get("birdnet_url") or ""),
            camera_source=str(self.options.get("birdnet_camera_source") or "Birds camera"),
            on_audio_recorded=self._retroactive_fuse_audio,
        )
        self.mqtt = BirdWatchMQTT(
            birdnet_topic=str(self.options.get("birdnet_mqtt_topic") or "birdnet"),
            on_birdnet_audio=self.birdnet.ingest_mqtt_payload,
        )
        self._host_ip = _supervisor_host_ip() or "homeassistant.local"
        self._bg_tasks: list[asyncio.Task[Any]] = []
        self._live_jpg: bytes | None = None
        self._live_jpg_preview: bytes | None = None
        self._live_jpg_ts: float = 0.0
        self._live_last_viewed: float = 0.0
        self._live_lock = asyncio.Lock()

    def _retroactive_fuse_audio(self, audio_ts: float) -> None:
        """Re-score recent non-manual sightings within ±audio_window_s when a new BirdNET-Go call arrives."""
        window_s = float(self.options.get("audio_window_s") or 60.0)
        candidates = self.db.find_sightings_in_window(audio_ts, window_s=window_s)
        changed_any = False
        for s in candidates:
            vtop = s.get("visual_top") or []
            if not vtop:
                continue
            fused = self.birdnet.fuse_prediction(float(s["ts"]), vtop, window_s=window_s)
            improved = (
                (fused["audio_confirmed"] and not s["audio_confirmed"])
                or (fused["fused_confidence"] > float(s["fused_confidence"]) + 0.005)
                or (fused["species"] != s["species"] and fused["audio_confirmed"])
            )
            if improved:
                updated = self.db.update_sighting_fusion(s["id"], fused)
                changed_any = True
                log.info(
                    "Retroactive audio fusion updated sighting #%d: %s -> %s (%.2f -> %.2f, mic=%s, Δ%.1fs)",
                    s["id"],
                    s["species"],
                    fused["species"],
                    float(s["fused_confidence"]),
                    float(fused["fused_confidence"]),
                    fused["audio_source"],
                    fused["audio_delta_s"] or 0.0,
                )
        if changed_any:
            self.mqtt.publish_stats(self.db.stats_summary())

    def advertise_hub_url(self) -> str:
        adv = str(self.options.get("advertise_url") or "").strip().rstrip("/")
        if adv:
            return adv
        return f"http://{self._host_ip}:{self.worker_port}"

    def worker_restream_url(self) -> str:
        w = str(self.options.get("worker_restream_url") or "").strip().rstrip("/")
        if w:
            return w
        return f"rtsp://{self._host_ip}:8554"

    # ==================== Ingress Web UI (:8099) ====================
    def build_ingress_app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_get("/", self._ui_index)
        app.router.add_get("/index.html", self._ui_index)
        app.router.add_get("/app.js", self._ui_js)
        app.router.add_get("/api/overview", self._api_overview)
        app.router.add_get("/api/live.jpg", self._api_live_jpg)
        app.router.add_get("/api/zones", self._api_get_zones)
        app.router.add_put("/api/zones", self._api_save_zones)
        app.router.add_get("/api/sightings", self._api_list_sightings)
        app.router.add_patch("/api/sightings/{sid}", self._api_relabel_sighting)
        app.router.add_delete("/api/sightings/{sid}", self._api_delete_sighting)
        app.router.add_get("/api/species", self._api_get_species)
        app.router.add_put("/api/species", self._api_save_species)
        app.router.add_post("/api/species/sync", self._api_sync_birdnet)
        app.router.add_get("/api/audio/recent", self._api_recent_audio)
        app.router.add_get("/api/stats", self._api_stats)
        app.router.add_get("/api/export/csv", self._api_export_csv)
        app.router.add_get("/api/export/birdsong", self._api_export_birdsong)
        app.router.add_post("/api/workers/pair", self._api_create_pair)
        app.router.add_delete("/api/workers/{wid}", self._api_delete_worker)
        app.router.add_get("/media/{kind}/{name}", self._api_media)
        return app

    async def _ui_index(self, request: web.Request) -> web.Response:
        return web.Response(
            text=(STATIC_DIR / "index.html").read_text(encoding="utf-8"),
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    async def _ui_js(self, request: web.Request) -> web.Response:
        return web.Response(
            text=(STATIC_DIR / "app.js").read_text(encoding="utf-8"),
            content_type="application/javascript",
            headers={"Cache-Control": "no-store"},
        )

    async def _api_overview(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "version": self.bundler.version,
                "package": self.bundler.manifest(),
                "hub_url": self.advertise_hub_url(),
                "worker_restream_url": self.worker_restream_url(),
                "options": self.options,
                "config_hash": self.db.config_hash(self.options),
                "mqtt": {"connected": self.mqtt.connected, "error": self.mqtt.last_error},
                "birdnet": {
                    "url": self.birdnet.birdnet_url,
                    "last_sync_ts": self.birdnet.last_sync_ts,
                    "species_synced": self.birdnet.species_synced,
                    "last_error": self.birdnet.last_error,
                },
                "stats": self.db.stats_summary(),
                "workers": self.db.list_workers(),
                "zones": self.db.get_zones(),
            }
        )

    @staticmethod
    def _make_preview_jpg(raw_4k: bytes, max_w: int = 1280) -> bytes:
        from PIL import Image
        with Image.open(io.BytesIO(raw_4k)) as im:
            im = im.convert("RGB")
            if im.width > max_w:
                new_h = max(1, int(round(im.height * (max_w / im.width))))
                im = im.resize((max_w, new_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82, optimize=True)
            return buf.getvalue()

    async def _set_live_4k(self, body: bytes) -> bytes:
        self._live_jpg = body
        self._live_jpg_ts = time.time()
        try:
            self._live_jpg_preview = await asyncio.to_thread(self._make_preview_jpg, body, 1280)
        except Exception as exc:
            log.debug("Preview resize failed: %s", exc)
            self._live_jpg_preview = body
        return body

    async def _fetch_live_4k(self) -> bytes | None:
        """Fetch a native full-res frame from stream_name only (never sub stream)."""
        async with self._live_lock:
            go2rtc = str(self.options.get("go2rtc_url") or "http://ccab4aaf-frigate-fa:1984").rstrip("/")
            stream = str(self.options.get("stream_name") or "birds_camera")
            timeout = aiohttp.ClientTimeout(total=8)
            try:
                async with aiohttp.ClientSession(timeout=timeout) as sess:
                    async with sess.get(f"{go2rtc}/api/frame.jpeg?src={stream}") as r:
                        if r.status == 200:
                            body = await r.read()
                            if len(body) > 1000:
                                return await self._set_live_4k(body)
            except Exception as exc:
                log.debug("go2rtc snapshot failed for %s: %s", stream, exc)
            # Fallback: single frame via ffmpeg from main RTSP restream (never sub)
            rtsp = f"{str(self.options.get('restream_url') or 'rtsp://ccab4aaf-frigate-fa:8554').rstrip('/')}/{stream}"
            try:
                proc = await asyncio.create_subprocess_exec(
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-rtsp_transport", "tcp", "-i", rtsp,
                    "-vf", "format=yuvj420p", "-strict", "unofficial",
                    "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "-",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=8)
                if proc.returncode == 0 and len(out) > 1000:
                    return await self._set_live_4k(out)
            except Exception as exc:
                log.warning("Live JPEG fallback failed: %s", exc)
            return self._live_jpg

    async def _live_cache_loop(self) -> None:
        # Grab one initial frame on startup, then only refresh while UI has viewed Nest Zones recently
        fail_backoff = 60.0
        while True:
            should_fetch = (self._live_jpg is None) or (time.time() - self._live_last_viewed < 300.0)
            if should_fetch:
                before = self._live_jpg_ts
                try:
                    await self._fetch_live_4k()
                except Exception:
                    pass
                if self._live_jpg_ts == before:
                    fail_backoff = min(300.0, fail_backoff * 1.5)
                    await asyncio.sleep(fail_backoff)
                    continue
                fail_backoff = 60.0
            await asyncio.sleep(60.0)

    async def _api_live_jpg(self, request: web.Request) -> web.Response:
        self._live_last_viewed = time.time()
        fresh = request.query.get("fresh") == "1"
        preview = request.query.get("preview") == "1"
        cached = self._live_jpg_preview if preview else self._live_jpg
        if not fresh and cached:
            if time.time() - self._live_jpg_ts > 30.0 and not self._live_lock.locked():
                asyncio.create_task(self._fetch_live_4k())
            return web.Response(
                body=cached,
                content_type="image/jpeg",
                headers={"Cache-Control": "no-store"},
            )
        await self._fetch_live_4k()
        body = (self._live_jpg_preview if preview else self._live_jpg) or self._live_jpg
        if body:
            return web.Response(
                body=body,
                content_type="image/jpeg",
                headers={"Cache-Control": "no-store"},
            )
        return web.Response(status=503, text="Unable to grab live frame")

    async def _api_get_zones(self, request: web.Request) -> web.Response:
        return web.json_response({"zones": self.db.get_zones()})

    async def _api_save_zones(self, request: web.Request) -> web.Response:
        body = await request.json()
        zones = body.get("zones")
        if not isinstance(zones, list):
            return web.json_response({"error": "zones must be a list"}, status=400)
        saved = self.db.set_zones(zones)
        self.mqtt.publish_discovery(saved)
        return web.json_response({"zones": saved, "config_hash": self.db.config_hash(self.options)})

    async def _api_list_sightings(self, request: web.Request) -> web.Response:
        limit = min(200, max(1, int(request.query.get("limit") or 60)))
        offset = max(0, int(request.query.get("offset") or 0))
        zone_id = request.query.get("zone_id") or ""
        species = request.query.get("species") or ""
        inc_fp = request.query.get("include_fp") == "1"
        items = self.db.list_sightings(limit=limit, offset=offset, zone_id=zone_id, species=species, include_false_positives=inc_fp)
        return web.json_response({"sightings": items})

    async def _api_relabel_sighting(self, request: web.Request) -> web.Response:
        sid = int(request.match_info["sid"])
        body = await request.json()
        # Look up scientific name automatically if only common name provided
        ms = body.get("manual_species")
        msc = body.get("manual_scientific")
        if isinstance(ms, str) and ms.strip() and not msc:
            k = normalize_species_key(ms)
            for sp in self.db.get_species():
                if normalize_species_key(sp["common_name"]) == k:
                    msc = sp.get("scientific_name") or ""
                    break
        updated = self.db.relabel_sighting(
            sid,
            manual_species=ms,
            manual_scientific=msc,
            false_positive=body.get("false_positive"),
            verified=body.get("verified"),
            notes=body.get("notes"),
        )
        if not updated:
            return web.json_response({"error": "Not found"}, status=404)
        self.mqtt.publish_stats(self.db.stats_summary())
        return web.json_response(updated)

    async def _api_delete_sighting(self, request: web.Request) -> web.Response:
        sid = int(request.match_info["sid"])
        if not self.db.delete_sighting(sid):
            return web.json_response({"error": "Not found"}, status=404)
        self.mqtt.publish_stats(self.db.stats_summary())
        return web.json_response({"ok": True})

    async def _api_get_species(self, request: web.Request) -> web.Response:
        return web.json_response({"species": self.db.get_species()})

    async def _api_save_species(self, request: web.Request) -> web.Response:
        body = await request.json()
        items = body.get("species")
        if not isinstance(items, list):
            return web.json_response({"error": "species must be a list"}, status=400)
        saved = self.db.set_species(items)
        return web.json_response({"species": saved, "config_hash": self.db.config_hash(self.options)})

    async def _api_sync_birdnet(self, request: web.Request) -> web.Response:
        await self.birdnet.sync_species_and_recent()
        return web.json_response(
            {
                "ok": self.birdnet.last_error is None,
                "species_synced": self.birdnet.species_synced,
                "total_species": len(self.db.get_species()),
                "error": self.birdnet.last_error,
            }
        )

    async def _api_recent_audio(self, request: web.Request) -> web.Response:
        window = min(86400.0, float(request.query.get("window_s") or 3600))
        events = self.db.recent_audio_events(time.time(), window_s=window)
        events.sort(key=lambda e: -float(e["ts"]))
        return web.json_response({"events": events[:100]})

    async def _api_stats(self, request: web.Request) -> web.Response:
        return web.json_response(self.db.stats_summary())

    async def _api_export_csv(self, request: web.Request) -> web.Response:
        rows = self.db.list_sightings(limit=5000, include_false_positives=False)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow([
            "id", "timestamp_iso", "camera", "zone", "species", "scientific_name",
            "fused_confidence", "visual_species", "visual_confidence", "yolo_confidence",
            "audio_confirmed", "audio_species", "audio_source", "audio_delta_s", "frames_voted", "manual_override",
        ])
        for s in rows:
            w.writerow([
                s["id"],
                datetime.fromtimestamp(s["ts"]).astimezone().isoformat(),
                s["camera"],
                s["zone_name"],
                s["effective_species"],
                s["effective_scientific"],
                s["fused_confidence"],
                s["visual_species"],
                s["visual_confidence"],
                s["yolo_confidence"],
                s["audio_confirmed"],
                s["audio_species"],
                s["audio_source"],
                s["audio_delta_s"] if s["audio_delta_s"] is not None else "",
                s["frames_voted"],
                bool(s["manual_species"]),
            ])
        return web.Response(
            text=buf.getvalue(),
            content_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="bird_watch_sightings.csv"'},
        )

    async def _api_export_birdsong(self, request: web.Request) -> web.Response:
        """Birdsong-compatible species summary JSON combining visual + audio-confirmed sightings."""
        st = self.db.stats_summary()
        out = []
        for sp in st["species_breakdown"]:
            out.append(
                {
                    "common_name": sp["sp"],
                    "scientific_name": sp["sci"],
                    "count": sp["visits"],
                    "count_today": sp["visits_today"],
                    "audio_confirmed_count": sp["audio_matches"],
                    "max_confidence": sp["max_conf"],
                    "last_seen": datetime.fromtimestamp(sp["last_seen"]).astimezone().isoformat() if sp["last_seen"] else None,
                    "source": "bird_watch",
                }
            )
        return web.json_response({"species": out, "total_sightings": st["total_sightings"]})

    async def _api_create_pair(self, request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        name = str((body or {}).get("name") or "GPU Worker")
        entry = self.db.create_pair_code(name=name)
        hub_url = self.advertise_hub_url()
        install_cmd = f"curl -fsSL '{hub_url}/install.sh?code={entry['code']}' | sudo bash"
        return web.json_response({**entry, "hub_url": hub_url, "install_command": install_cmd})

    async def _api_delete_worker(self, request: web.Request) -> web.Response:
        wid = request.match_info["wid"]
        if not self.db.delete_worker(wid):
            return web.json_response({"error": "Not found"}, status=404)
        return web.json_response({"ok": True})

    async def _api_media(self, request: web.Request) -> web.Response:
        kind = request.match_info["kind"]
        name = request.match_info["name"]
        if kind not in ("full", "crops", "clips") or "/" in name or "\\" in name or ".." in name:
            return web.Response(status=400, text="Bad path")
        p = self.db.media_dir / kind / name
        if not p.is_file():
            return web.Response(status=404, text="Not found")
        ctype = "video/mp4" if p.suffix == ".mp4" else "image/jpeg"
        return web.FileResponse(p, headers={"Content-Type": ctype, "Cache-Control": "max-age=86400"})

    # ==================== Worker Sync & Upload API (:8767) ====================
    def build_worker_app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_get("/health", self._w_health)
        app.router.add_get("/install.sh", self._w_install_sh)
        app.router.add_post("/api/worker/pair", self._w_pair)
        app.router.add_get("/api/worker/manifest", self._w_manifest)
        app.router.add_get("/api/worker/package.tar.gz", self._w_package)
        app.router.add_get("/api/worker/config", self._w_config)
        app.router.add_get("/api/worker/prototypes", self._w_prototypes)
        app.router.add_get("/api/worker/media/crops/{name}", self._w_crop_media)
        app.router.add_get("/api/worker/media/clips/{name}", self._w_clip_media)
        app.router.add_get("/api/worker/backfill/behavior", self._w_list_missing_behavior)
        app.router.add_post("/api/worker/sighting/{sid}/behavior", self._w_update_sighting_behavior)
        app.router.add_post("/api/worker/checkin", self._w_checkin)
        app.router.add_post("/api/worker/sighting", self._w_upload_sighting)
        app.router.add_post("/api/worker/sighting/{sid}/media", self._w_update_sighting_media)
        return app

    def _require_worker(self, request: web.Request) -> dict[str, Any]:
        auth = request.headers.get("Authorization", "")
        tok = auth[7:].strip() if auth.startswith("Bearer ") else ""
        w = self.db.auth_worker(tok)
        if not w:
            raise web.HTTPUnauthorized(text="Invalid worker token")
        return w

    async def _w_health(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True, **self.bundler.manifest()})

    async def _w_install_sh(self, request: web.Request) -> web.Response:
        code = (request.query.get("code") or "").strip().upper()
        if not code:
            return web.Response(status=400, text="Missing ?code=PAIR_CODE\n")
        script = render_install_script(
            hub_url=self.advertise_hub_url(),
            pair_code=code,
            restream_url=self.worker_restream_url(),
        )
        return web.Response(text=script, content_type="text/x-shellscript")

    async def _w_pair(self, request: web.Request) -> web.Response:
        body = await request.json()
        code = str(body.get("code") or "")
        hostname = str(body.get("hostname") or "")
        res = self.db.redeem_pair_code(code, hostname, request.remote or "")
        if not res:
            return web.json_response({"error": "Invalid or expired pair code"}, status=403)
        return web.json_response(res)

    async def _w_manifest(self, request: web.Request) -> web.Response:
        self._require_worker(request)
        return web.json_response(self.bundler.manifest())

    async def _w_package(self, request: web.Request) -> web.Response:
        self._require_worker(request)
        return web.FileResponse(self.bundler.out_path, headers={"Content-Type": "application/gzip"})

    async def _w_config(self, request: web.Request) -> web.Response:
        self._require_worker(request)
        enabled_species = [s for s in self.db.get_species() if s.get("enabled", True)]
        return web.json_response(
            {
                "config_hash": self.db.config_hash(self.options),
                "prototypes_hash": self.db.prototypes_hash(),
                "stream_name": self.options.get("stream_name") or "birds_camera",
                "sub_stream_name": self.options.get("sub_stream_name") or "",
                "restream_url": self.worker_restream_url(),
                "detect_every_s": int(self.options.get("detect_every_s") or 2),
                "yolo_confidence": float(self.options.get("yolo_confidence") or 0.30),
                "bioclip_min_confidence": float(self.options.get("bioclip_min_confidence") or 0.20),
                "zones": self.db.get_zones(),
                "species": enabled_species,
            }
        )

    async def _w_prototypes(self, request: web.Request) -> web.Response:
        self._require_worker(request)
        samples = self.db.list_prototype_samples()
        fp_samples = self.db.list_fp_samples()
        return web.json_response(
            {
                "prototypes_hash": self.db.prototypes_hash(),
                "samples": samples,
                "fp_samples": fp_samples,
            }
        )

    async def _w_crop_media(self, request: web.Request) -> web.Response:
        self._require_worker(request)
        name = request.match_info["name"]
        if "/" in name or "\\" in name or ".." in name:
            return web.Response(status=400, text="Bad path")
        p = self.db.media_dir / "crops" / name
        if not p.is_file():
            return web.Response(status=404, text="Not found")
        return web.FileResponse(p, headers={"Content-Type": "image/jpeg"})

    async def _w_clip_media(self, request: web.Request) -> web.Response:
        self._require_worker(request)
        name = request.match_info["name"]
        if "/" in name or "\\" in name or ".." in name:
            return web.Response(status=400, text="Bad path")
        p = self.db.media_dir / "clips" / name
        if not p.is_file():
            return web.Response(status=404, text="Not found")
        return web.FileResponse(p, headers={"Content-Type": "video/mp4"})

    async def _w_list_missing_behavior(self, request: web.Request) -> web.Response:
        self._require_worker(request)
        items = self.db.list_sightings_missing_behavior(limit=100)
        return web.json_response({"sightings": items})

    async def _w_update_sighting_behavior(self, request: web.Request) -> web.Response:
        self._require_worker(request)
        sid = int(request.match_info["sid"])
        if not self.db.get_sighting(sid):
            return web.json_response({"error": "Not found"}, status=404)
        body = await request.json()
        behavior = str(body.get("behavior") or "").strip()
        from_zone = str(body.get("from_zone") or "").strip()
        to_zone = str(body.get("to_zone") or "").strip()
        self.db.update_sighting_behavior(sid, behavior, from_zone, to_zone)
        return web.json_response({"ok": True, "id": sid, "behavior": behavior, "from_zone": from_zone, "to_zone": to_zone})

    async def _w_checkin(self, request: web.Request) -> web.Response:
        w = self._require_worker(request)
        body = await request.json()
        self.db.update_worker_checkin(w["id"], request.remote or "", body)
        return web.json_response(
            {
                "ok": True,
                "config_hash": self.db.config_hash(self.options),
                "prototypes_hash": self.db.prototypes_hash(),
                **self.bundler.manifest(),
            }
        )

    async def _w_upload_sighting(self, request: web.Request) -> web.Response:
        self._require_worker(request)
        reader = await request.multipart()
        meta: dict[str, Any] = {}
        full_bytes: bytes | None = None
        crop_bytes: bytes | None = None
        clip_bytes: bytes | None = None
        clip_crop_bytes: bytes | None = None

        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "meta":
                meta = json.loads((await part.read()).decode("utf-8"))
            elif part.name == "full":
                full_bytes = await part.read()
            elif part.name == "crop":
                crop_bytes = await part.read()
            elif part.name == "clip":
                clip_bytes = await part.read()
            elif part.name == "clip_crop":
                clip_crop_bytes = await part.read()

        ts = float(meta.get("ts") or time.time())
        stamp = f"{int(ts)}_{secrets.token_hex(4)}"
        full_rel = crop_rel = clip_rel = clip_crop_rel = ""
        if full_bytes:
            full_rel = f"full/{stamp}.jpg"
            (self.db.media_dir / full_rel).write_bytes(full_bytes)
        if crop_bytes:
            crop_rel = f"crops/{stamp}.jpg"
            (self.db.media_dir / crop_rel).write_bytes(crop_bytes)
        if clip_bytes:
            clip_rel = f"clips/{stamp}.mp4"
            (self.db.media_dir / clip_rel).write_bytes(clip_bytes)
        if clip_crop_bytes:
            clip_crop_rel = f"clips/{stamp}_crop.mp4"
            (self.db.media_dir / clip_crop_rel).write_bytes(clip_crop_bytes)

        # Two-way audio-visual fusion with BirdNET-Go
        window_s = float(self.options.get("audio_window_s") or 60.0)
        visual_top = meta.get("visual_top") or []
        fused = self.birdnet.fuse_prediction(ts, visual_top, window_s=window_s)

        sighting = self.db.insert_sighting(
            {
                "ts": ts,
                "ended_ts": meta.get("ended_ts"),
                "camera": meta.get("camera") or self.options.get("stream_name") or "birds_camera",
                "zone_id": meta.get("zone_id") or "",
                "zone_name": meta.get("zone_name") or "",
                "species": fused["species"],
                "scientific_name": fused["scientific_name"],
                "visual_species": fused["visual_species"],
                "visual_confidence": fused["visual_confidence"],
                "fused_confidence": fused["fused_confidence"],
                "yolo_confidence": float(meta.get("yolo_confidence") or 0.0),
                "visual_top": visual_top[:5],
                "audio_confirmed": fused["audio_confirmed"],
                "audio_species": fused["audio_species"],
                "audio_confidence": fused["audio_confidence"],
                "audio_source": fused["audio_source"],
                "audio_delta_s": fused["audio_delta_s"],
                "frames_voted": int(meta.get("frames_voted") or 1),
                "bbox": meta.get("bbox") or [],
                "full_path": full_rel,
                "crop_path": crop_rel,
                "clip_path": clip_rel,
                "clip_crop_path": clip_crop_rel,
                "behavior": str(meta.get("behavior") or ""),
                "from_zone": str(meta.get("from_zone") or ""),
                "to_zone": str(meta.get("to_zone") or ""),
            }
        )
        stats = self.db.stats_summary()
        self.mqtt.publish_sighting(sighting, stats, crop_bytes=crop_bytes or full_bytes)
        log.info(
            "Sighting #%d: %s (visual=%.2f fused=%.2f audio=%s zone=%s behavior=%s clip=%s)",
            sighting["id"],
            sighting["species"],
            sighting["visual_confidence"],
            sighting["fused_confidence"],
            sighting["audio_confirmed"],
            sighting["zone_name"] or "porch",
            sighting.get("behavior") or "-",
            bool(clip_rel),
        )
        return web.json_response({"ok": True, "sighting": sighting})

    async def _w_update_sighting_media(self, request: web.Request) -> web.Response:
        self._require_worker(request)
        sid = int(request.match_info["sid"])
        s = self.db.get_sighting(sid)
        if not s:
            return web.json_response({"error": "Not found"}, status=404)
        reader = await request.multipart()
        full_bytes: bytes | None = None
        crop_bytes: bytes | None = None
        clip_bytes: bytes | None = None
        clip_crop_bytes: bytes | None = None
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "full":
                full_bytes = await part.read()
            elif part.name == "crop":
                crop_bytes = await part.read()
            elif part.name == "clip":
                clip_bytes = await part.read()
            elif part.name == "clip_crop":
                clip_crop_bytes = await part.read()
        if full_bytes and s.get("full_path"):
            (self.db.media_dir / s["full_path"]).write_bytes(full_bytes)
        if crop_bytes and s.get("crop_path"):
            (self.db.media_dir / s["crop_path"]).write_bytes(crop_bytes)
        if clip_bytes:
            old_rel = s.get("clip_path") or ""
            rel = f"clips/{int(s['ts'])}_{secrets.token_hex(4)}.mp4"
            (self.db.media_dir / rel).write_bytes(clip_bytes)
            self.db.update_sighting_clip(sid, rel)
            if old_rel and old_rel != rel:
                try:
                    (self.db.media_dir / old_rel).unlink(missing_ok=True)
                except OSError:
                    pass
        if clip_crop_bytes:
            old_rel = s.get("clip_crop_path") or ""
            rel = f"clips/{int(s['ts'])}_{secrets.token_hex(4)}_crop.mp4"
            (self.db.media_dir / rel).write_bytes(clip_crop_bytes)
            self.db.update_sighting_clip_crop(sid, rel)
            if old_rel and old_rel != rel:
                try:
                    (self.db.media_dir / old_rel).unlink(missing_ok=True)
                except OSError:
                    pass
        stats = self.db.stats_summary()
        if stats.get("latest") and stats["latest"]["id"] == sid and (crop_bytes or full_bytes):
            self.mqtt.publish_sighting(s, stats, crop_bytes=crop_bytes or full_bytes)
        return web.json_response({"ok": True, "id": sid})

    async def _prune_loop(self) -> None:
        while True:
            await asyncio.sleep(3600)
            try:
                removed = self.db.prune_media(
                    retention_days=int(self.options.get("retention_days") or 30),
                    max_storage_mb=int(self.options.get("max_storage_mb") or 4096),
                )
                if removed:
                    log.info("Pruned %d expired sightings", removed)
            except Exception as exc:
                log.warning("Prune error: %s", exc)

    def _scrub_audio_only_clips(self) -> None:
        """Clear any broken audio-only MP4s (e.g. from RTSP PTS drift) so UI falls back to sharp stills."""
        for row in self.db.list_sightings_with_clips():
            sid = int(row["id"])
            clear_full = False
            clear_crop = False
            for col, flag_name in (("clip_path", "full"), ("clip_crop_path", "crop")):
                rel = str(row.get(col) or "")
                if not rel:
                    continue
                p = self.db.media_dir / rel
                if not p.is_file():
                    if flag_name == "full":
                        clear_full = True
                    else:
                        clear_crop = True
                    continue
                # Only probe suspiciously tiny MP4s (<100 KB)
                if p.stat().st_size >= 100_000:
                    continue
                try:
                    pr = subprocess.run(
                        [
                            "ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_type", "-of", "default=nw=1:nk=1", str(p),
                        ],
                        capture_output=True, text=True, timeout=6,
                    )
                    has_video = pr.returncode == 0 and "video" in (pr.stdout or "")
                except Exception:
                    has_video = True
                if not has_video:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    if flag_name == "full":
                        clear_full = True
                    else:
                        clear_crop = True
            if clear_full or clear_crop:
                self.db.clear_sighting_clips(sid, clear_full=clear_full, clear_crop=clear_crop)
                log.info("Cleared broken audio-only clip(s) on sighting #%d (full=%s crop=%s)", sid, clear_full, clear_crop)

    async def run(self) -> None:
        await asyncio.to_thread(self._scrub_audio_only_clips)
        self.mqtt.start(self.db.get_zones())
        self._bg_tasks.append(asyncio.create_task(self.birdnet.periodic_sync_loop(900.0)))
        self._bg_tasks.append(asyncio.create_task(self._live_cache_loop()))
        self._bg_tasks.append(asyncio.create_task(self._prune_loop()))

        ingress_runner = web.AppRunner(self.build_ingress_app())
        worker_runner = web.AppRunner(self.build_worker_app())
        await ingress_runner.setup()
        await worker_runner.setup()

        await web.TCPSite(ingress_runner, "0.0.0.0", self.ingress_port).start()
        await web.TCPSite(worker_runner, "0.0.0.0", self.worker_port).start()
        log.info(
            "Bird Watch v%s listening (Ingress :%d, Worker API :%d, hub=%s)",
            self.bundler.version,
            self.ingress_port,
            self.worker_port,
            self.advertise_hub_url(),
        )

        stop_ev = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_ev.set)
            except NotImplementedError:
                pass
        await stop_ev.wait()
        for t in self._bg_tasks:
            t.cancel()
        self.mqtt.stop()
        await ingress_runner.cleanup()
        await worker_runner.cleanup()


def main() -> None:
    data_dir = Path(os.environ.get("BIRD_WATCH_DATA", "/data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    app = BirdWatchApp(data_dir)
    asyncio.run(app.run())


if __name__ == "__main__":
    main()
