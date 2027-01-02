"""Bird Watch Opportunistic GPU Worker: stream -> YOLO -> BioCLIP-2 -> multi-frame visit upload."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import requests
import torch
from PIL import Image

from .arbiter_client import OpportunisticGPU
from .behavior import classify_visit_behavior
from .classifier import BioCLIPClassifier
from .detector import BirdDetector
from .stream import KeyframeStream, RollingClipBuffer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("bird_watch.worker")

BASE_DIR = Path(os.environ.get("BIRD_WATCH_HOME", "/opt/bird-watch-worker"))
HUB_URL = os.environ.get("HUB_URL", "").rstrip("/")
WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "").strip()
RESTREAM_OVERRIDE = os.environ.get("RESTREAM_URL", "").rstrip("/")
HOSTNAME = socket.gethostname()


def _read_version() -> tuple[str, str]:
    cur = BASE_DIR / "current"
    ver = (cur / "VERSION").read_text().strip() if (cur / "VERSION").is_file() else "0.1.0"
    sha = (cur / ".package_sha256").read_text().strip() if (cur / ".package_sha256").is_file() else ""
    return ver, sha


def _jpeg_bytes(img: Image.Image, max_side: int | None = None, quality: int = 90, sharp: bool = False) -> bytes:
    out = img.convert("RGB")
    if max_side and max(out.size) > max_side:
        out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    kwargs: dict[str, Any] = {"format": "JPEG", "quality": quality, "optimize": True}
    if sharp:
        kwargs["subsampling"] = 0
    out.save(buf, **kwargs)
    return buf.getvalue()


class VisitAccumulator:
    """Groups consecutive frames of a bird visit in one zone and votes across sharpest frames."""

    def __init__(self, zone_id: str, zone_name: str, started_ts: float) -> None:
        self.zone_id = zone_id
        self.zone_name = zone_name
        self.started_ts = started_ts
        self.last_seen_ts = started_ts
        self.frames: list[dict[str, Any]] = []

    def add(self, frame_img: Image.Image, det: dict[str, Any], top5: list[dict[str, Any]]) -> None:
        self.last_seen_ts = time.time()
        self.frames.append(
            {
                "ts": self.last_seen_ts,
                "full_img": frame_img,
                "crop_img": det["crop_img"],
                "display_crop": det.get("display_crop") or det["crop_img"],
                "yolo_conf": det["conf"],
                "sharpness": det["sharpness"],
                "bbox_pct": det["bbox_pct"],
                "top5": top5,
            }
        )
        # Keep up to 6 sharpest/highest-confidence frames in RAM
        if len(self.frames) > 6:
            self.frames.sort(key=lambda f: f["yolo_conf"] * (1.0 + min(f["sharpness"], 1500.0) / 1500.0), reverse=True)
            self.frames = self.frames[:6]

    def finalize(self) -> tuple[dict[str, Any], bytes, bytes]:
        # Weighted species vote across all frames in this visit
        votes: dict[str, dict[str, Any]] = {}
        total_w = 0.0
        for f in self.frames:
            w = float(f["yolo_conf"]) * (0.5 + min(float(f["sharpness"]), 1200.0) / 1200.0)
            total_w += w
            for cand in f["top5"]:
                sp = cand["common_name"]
                entry = votes.setdefault(
                    sp,
                    {"common_name": sp, "scientific_name": cand.get("scientific_name") or "", "wsum": 0.0},
                )
                entry["wsum"] += w * float(cand["score"])

        ranked = sorted(
            (
                {
                    "common_name": v["common_name"],
                    "scientific_name": v["scientific_name"],
                    "score": round(v["wsum"] / max(1e-6, total_w), 4),
                }
                for v in votes.values()
            ),
            key=lambda x: -x["score"],
        )[:5]

        best = max(
            self.frames,
            key=lambda f: f["yolo_conf"] * (0.5 + min(f["sharpness"], 1500.0) / 1500.0),
        )
        meta = {
            "ts": self.started_ts,
            "ended_ts": self.last_seen_ts,
            "zone_id": self.zone_id,
            "zone_name": self.zone_name,
            "yolo_confidence": round(float(best["yolo_conf"]), 4),
            "visual_top": ranked,
            "frames_voted": len(self.frames),
            "bbox": best["bbox_pct"],
        }
        full_jpg = _jpeg_bytes(best["full_img"], max_side=1920, quality=88)
        crop_jpg = _jpeg_bytes(best.get("display_crop") or best["crop_img"], max_side=960, quality=94, sharp=True)
        return meta, full_jpg, crop_jpg


torch.set_num_threads(min(4, os.cpu_count() or 4))

class BirdWatchWorker:
    def __init__(self) -> None:
        if not HUB_URL or not WORKER_TOKEN:
            raise RuntimeError("HUB_URL and WORKER_TOKEN must be set")
        self.sess = requests.Session()
        self.sess.headers["Authorization"] = f"Bearer {WORKER_TOKEN}"
        self.code_version, self.package_sha = _read_version()
        self.cuda_available = torch.cuda.is_available()
        self.gpu = OpportunisticGPU(label="bird-watch-worker")
        self.detector = BirdDetector("yolo11s.pt")
        self.classifier = BioCLIPClassifier(proto_cache_dir=BASE_DIR / "cache" / "prototypes")
        self.stream: KeyframeStream | None = None
        self.clips: RollingClipBuffer | None = None
        self.cfg: dict[str, Any] = {}
        self.config_hash = ""
        self.prototypes_hash = ""
        self.device = "cpu"
        self.stop_flag = False
        self.frames_checked = 0
        self.visits_uploaded = 0
        self.active_visits: dict[str, VisitAccumulator] = {}
        self.perched_zones: dict[str, dict[str, Any]] = {}
        self.zone_cooldown: dict[str, float] = {}
        self.recent_zone_visits: dict[str, tuple[float, str]] = {}

    def _release_models(self) -> None:
        self.detector.release_gpu()
        self.classifier.release_gpu()
        if self.cuda_available:
            torch.cuda.empty_cache()

    def _sync_device(self) -> None:
        target = self.gpu.ensure_device(self.cuda_available, self._release_models)
        if target != self.device:
            log.info("Switching inference device: %s -> %s (%s)", self.device, target, self.gpu.status_text)
            self.detector.to(target)
            self.classifier.to(target)
            self.device = target
            if target == "cpu" and self.cuda_available:
                torch.cuda.empty_cache()

    def _pull_config(self) -> None:
        r = self.sess.get(f"{HUB_URL}/api/worker/config", timeout=10)
        r.raise_for_status()
        cfg = r.json()
        old_stream = self.cfg.get("stream_name")
        self.cfg = cfg
        self.config_hash = cfg.get("config_hash") or ""
        self.classifier.update_species(cfg.get("species") or [])
        if cfg.get("prototypes_hash") and cfg.get("prototypes_hash") != self.prototypes_hash:
            self._pull_prototypes()
        stream_name = cfg.get("stream_name") or "birds_camera"
        if stream_name != old_stream or self.stream is None:
            if self.stream:
                self.stream.stop()
            if self.clips:
                self.clips.stop()
            base_rtsp = RESTREAM_OVERRIDE or (cfg.get("restream_url") or "").rstrip("/")
            rtsp_url = f"{base_rtsp}/{stream_name}"
            self.stream = KeyframeStream(rtsp_url)
            self.clips = RollingClipBuffer(rtsp_url, BASE_DIR / "clips")
        log.info(
            "Config synced (hash=%s, stream=%s, zones=%d, species=%d)",
            self.config_hash,
            stream_name,
            len(cfg.get("zones") or []),
            len(cfg.get("species") or []),
        )

    def _pull_prototypes(self) -> None:
        try:
            r = self.sess.get(f"{HUB_URL}/api/worker/prototypes", timeout=10)
            r.raise_for_status()
            d = r.json()
            samples = d.get("samples") or []
            fp_samples = d.get("fp_samples") or []

            def _fetch(crop_name: str) -> bytes | None:
                try:
                    cr = self.sess.get(f"{HUB_URL}/api/worker/media/crops/{crop_name}", timeout=10)
                    return cr.content if cr.status_code == 200 else None
                except Exception:
                    return None

            self.classifier.update_prototypes(samples, _fetch, fp_samples=fp_samples)
            self.prototypes_hash = d.get("prototypes_hash") or ""
        except Exception as exc:
            log.warning("Failed to sync few-shot prototypes: %s", exc)

    def _self_update(self, new_ver: str, new_sha: str) -> None:
        log.info("Self-updating worker package to v%s (%s)...", new_ver, new_sha[:10])
        rel_dir = BASE_DIR / "releases" / f"{new_ver}-{new_sha[:8]}"
        tmp_tgz = BASE_DIR / "releases" / ".update.tar.gz"
        r = self.sess.get(f"{HUB_URL}/api/worker/package.tar.gz", timeout=30)
        r.raise_for_status()
        data = r.content
        if hashlib.sha256(data).hexdigest() != new_sha:
            log.error("Update SHA-256 mismatch; aborting update")
            return
        tmp_tgz.write_bytes(data)
        if rel_dir.exists():
            shutil.rmtree(rel_dir)
        rel_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tmp_tgz, "r:gz") as tf:
            tf.extractall(rel_dir)
        tmp_tgz.unlink(missing_ok=True)
        (rel_dir / ".package_sha256").write_text(new_sha + "\n")
        cur_link = BASE_DIR / "current"
        tmp_link = BASE_DIR / ".current.new"
        tmp_link.unlink(missing_ok=True)
        tmp_link.symlink_to(rel_dir)
        tmp_link.replace(cur_link)
        log.info("Update staged; exiting 75 for systemd restart")
        self.gpu.close(self._release_models)
        sys.exit(75)

    def _checkin(self) -> None:
        payload = {
            "hostname": HOSTNAME,
            "code_version": self.code_version,
            "package_sha256": self.package_sha,
            "device": self.device,
            "status": {
                "arbiter_state": self.gpu.status_text,
                "stream_connected": bool(self.stream and self.stream.connected),
                "frames_received": self.stream.frames_received if self.stream else 0,
                "frames_checked": self.frames_checked,
                "corrupt_skipped": self.stream.corrupt_skipped if self.stream else 0,
                "visits_uploaded": self.visits_uploaded,
                "config_hash": self.config_hash,
                "prototype_species": self.classifier.prototype_species_count,
                "prototype_crops": self.classifier.prototype_crops_count,
                "fp_crops": self.classifier.fp_crops_count,
            },
        }
        try:
            r = self.sess.post(f"{HUB_URL}/api/worker/checkin", json=payload, timeout=8)
            if r.status_code == 200:
                d = r.json()
                if d.get("package_sha256") and self.package_sha and d["package_sha256"] != self.package_sha:
                    self._self_update(d.get("code_version") or "0.0.0", d["package_sha256"])
                if d.get("config_hash") and d["config_hash"] != self.config_hash:
                    self._pull_config()
                if d.get("prototypes_hash") and d["prototypes_hash"] != self.prototypes_hash:
                    self._pull_prototypes()
        except Exception as exc:
            log.warning("Checkin failed: %s", exc)

    def _upload_visit(self, visit: VisitAccumulator) -> None:
        clip_mp4: bytes | None = None
        clip_crop_mp4: bytes | None = None
        sampled_jpgs: list[bytes] = []
        zone_obj = next(
            (z for z in (self.cfg.get("zones") or []) if z.get("id") == visit.zone_id),
            None,
        )
        zone_pct = (
            [float(zone_obj["x1"]), float(zone_obj["y1"]), float(zone_obj["x2"]), float(zone_obj["y2"])]
            if zone_obj
            else None
        )
        best_seed = max(visit.frames, key=lambda f: f["yolo_conf"]) if visit.frames else None
        crop_pct = best_seed["bbox_pct"] if best_seed else None
        if self.clips:
            clip_mp4, clip_crop_mp4, sampled_jpgs = self.clips.extract_visit_media(
                sample_fps=2.0,
                max_frames=90,
                crop_pct=crop_pct,
                zone_pct=zone_pct,
                start_ts=visit.started_ts,
                end_ts=visit.last_seen_ts,
                pre_pad_s=6.0,
                post_pad_s=6.0,
                max_duration_s=45.0,
            )

        # Mine the full visit clip for sharper perched frames AND track behavior across the entire video
        sampled_imgs: list[Image.Image] = []
        primary_clip_dets: list[tuple[int, dict[str, Any]]] = []
        conf_t = max(0.25, float(self.cfg.get("yolo_confidence") or 0.30) - 0.05)
        if sampled_jpgs:
            mined = 0
            for idx, jb in enumerate(sampled_jpgs):
                try:
                    cimg = Image.open(io.BytesIO(jb)).convert("RGB")
                except Exception:
                    continue
                sampled_imgs.append(cimg)
                fidx = len(sampled_imgs) - 1
                try:
                    det = self.detector.detect_in_zone(cimg, zone_obj, conf_thresh=conf_t)
                    if not det:
                        continue
                    top5, fp_sim = self.classifier.classify_crop(det["crop_img"])
                    if fp_sim >= 0.86:
                        continue
                    primary_clip_dets.append((fidx, det))
                    visit.add(cimg, det, top5)
                    mined += 1
                except Exception:
                    continue
            if mined:
                log.info("Refined visit in %s with %d sharp video frames (%d clip frames scanned)", visit.zone_name, mined, len(sampled_imgs))

        beh = classify_visit_behavior(
            sampled_frames=sampled_imgs,
            zones=self.cfg.get("zones") or [],
            primary_zone=zone_obj,
            primary_dets=primary_clip_dets,
            detector=self.detector,
            conf_thresh=conf_t,
            recent_zone_visits=self.recent_zone_visits,
            visit_started_ts=visit.started_ts,
            switch_window_s=60.0,
        )
        if visit.zone_id:
            self.recent_zone_visits[visit.zone_id] = (visit.last_seen_ts, visit.zone_name)

        meta, full_jpg, crop_jpg = visit.finalize()
        meta["camera"] = self.cfg.get("stream_name") or "birds_camera"
        meta["behavior"] = beh.get("behavior") or ""
        meta["from_zone"] = beh.get("from_zone") or ""
        meta["to_zone"] = beh.get("to_zone") or ""
        files: dict[str, Any] = {
            "meta": (None, __import__("json").dumps(meta), "application/json"),
            "full": ("full.jpg", full_jpg, "image/jpeg"),
            "crop": ("crop.jpg", crop_jpg, "image/jpeg"),
        }
        if clip_mp4:
            files["clip"] = ("clip.mp4", clip_mp4, "video/mp4")
        if clip_crop_mp4:
            files["clip_crop"] = ("clip_crop.mp4", clip_crop_mp4, "video/mp4")
        try:
            r = self.sess.post(f"{HUB_URL}/api/worker/sighting", files=files, timeout=60)
            r.raise_for_status()
            self.visits_uploaded += 1
            s = r.json().get("sighting") or {}
            log.info(
                "Uploaded sighting #%s: %s (visual=%.2f fused=%.2f audio=%s zone=%s behavior=%s)",
                s.get("id"),
                s.get("species"),
                s.get("visual_confidence", 0),
                s.get("fused_confidence", 0),
                s.get("audio_confirmed"),
                visit.zone_name,
                s.get("behavior") or "-",
            )
        except Exception as exc:
            log.warning("Failed to upload sighting: %s", exc)

    def _backfill_behaviors(self) -> None:
        """Classify behavior for any existing sightings with saved clips that predate v0.2.16."""
        try:
            r = self.sess.get(f"{HUB_URL}/api/worker/backfill/behavior", timeout=10)
            if r.status_code != 200:
                return
            items = r.json().get("sightings") or []
        except Exception as exc:
            log.debug("Behavior backfill query skipped: %s", exc)
            return
        if not items:
            return
        log.info("Backfilling behavior on %d existing sightings...", len(items))
        zones = self.cfg.get("zones") or []
        conf_t = max(0.25, float(self.cfg.get("yolo_confidence") or 0.30) - 0.05)
        recent: dict[str, tuple[float, str]] = {}
        done = 0
        for s in items:
            if self.stop_flag:
                break
            sid = int(s["id"])
            clip_rel = str(s.get("clip_path") or "")
            clip_name = Path(clip_rel).name if clip_rel else ""
            if not clip_name:
                continue
            zone_id = str(s.get("zone_id") or "")
            zone_name = str(s.get("zone_name") or "")
            zone_obj = next((z for z in zones if z.get("id") == zone_id), None)
            ts_start = float(s.get("ts") or 0.0)
            ts_end = float(s.get("ended_ts") or ts_start)
            try:
                cr = self.sess.get(f"{HUB_URL}/api/worker/media/clips/{clip_name}", timeout=20)
                if cr.status_code != 200 or len(cr.content) < 5000:
                    continue
                with tempfile.TemporaryDirectory(prefix="bwbf_") as td:
                    tdp = Path(td)
                    mp4 = tdp / "clip.mp4"
                    mp4.write_bytes(cr.content)
                    fdir = tdp / "frames"
                    fdir.mkdir()
                    subprocess.run(
                        [
                            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                            "-i", str(mp4), "-an", "-vf", "fps=2.0,format=yuvj420p",
                            "-strict", "unofficial", "-frames:v", "90", "-q:v", "2",
                            str(fdir / "f_%03d.jpg"),
                        ],
                        capture_output=True,
                        timeout=45,
                    )
                    sampled_imgs: list[Image.Image] = []
                    primary_dets: list[tuple[int, dict[str, Any]]] = []
                    for fp in sorted(fdir.glob("f_*.jpg")):
                        try:
                            im = Image.open(fp).convert("RGB")
                        except Exception:
                            continue
                        sampled_imgs.append(im)
                        fidx = len(sampled_imgs) - 1
                        det = self.detector.detect_in_zone(im, zone_obj, conf_thresh=conf_t)
                        if det:
                            primary_dets.append((fidx, det))
                    beh = classify_visit_behavior(
                        sampled_frames=sampled_imgs,
                        zones=zones,
                        primary_zone=zone_obj,
                        primary_dets=primary_dets,
                        detector=self.detector,
                        conf_thresh=conf_t,
                        recent_zone_visits=recent,
                        visit_started_ts=ts_start,
                    )
                    if zone_id:
                        recent[zone_id] = (ts_end, zone_name)
                    pr = self.sess.post(
                        f"{HUB_URL}/api/worker/sighting/{sid}/behavior",
                        json=beh,
                        timeout=10,
                    )
                    if pr.status_code == 200:
                        done += 1
                        log.info(
                            "Backfilled sighting #%d (%s): %s%s",
                            sid,
                            zone_name or "Porch",
                            beh.get("behavior"),
                            f" ({beh['from_zone']} -> {beh['to_zone']})" if beh.get("from_zone") and beh.get("to_zone") else "",
                        )
            except Exception as exc:
                log.warning("Backfill failed on sighting #%d: %s", sid, exc)
        if done:
            log.info("Behavior backfill complete (%d/%d updated)", done, len(items))

    def run(self) -> None:
        def _sig(signum: int, frame: Any) -> None:
            self.stop_flag = True

        signal.signal(signal.SIGTERM, _sig)
        signal.signal(signal.SIGINT, _sig)

        self._sync_device()
        while not self.stop_flag:
            try:
                self._pull_config()
                break
            except Exception as exc:
                log.warning("Waiting for Bird Watch hub (%s): %s", HUB_URL, exc)
                time.sleep(5)

        self._backfill_behaviors()

        last_checkin = 0.0
        last_frame_ts = 0.0
        last_detect = 0.0

        try:
            while not self.stop_flag:
                now_m = time.monotonic()
                self._sync_device()
                if now_m - last_checkin >= 15.0:
                    self._checkin()
                    last_checkin = now_m

                detect_every = float(self.cfg.get("detect_every_s") or 2.0)
                if self.stream and (now_m - last_detect >= detect_every):
                    frame = self.stream.get_clean_frame(last_used_ts=last_frame_ts)
                    if frame is not None:
                        last_frame_ts, fw, fh, raw_rgb = frame
                        last_detect = now_m
                        try:
                            img = Image.frombytes("RGB", (fw, fh), raw_rgb)
                            self.frames_checked += 1
                            dets = self.detector.detect(
                                img,
                                zones=self.cfg.get("zones") or [],
                                conf_thresh=float(self.cfg.get("yolo_confidence") or 0.30),
                                force_scan=bool(self.active_visits or self.perched_zones),
                            )
                            now_wall = time.time()
                            for det in dets:
                                zkey = det["zone_id"] or "porch"
                                if zkey in self.perched_zones:
                                    pz = self.perched_zones[zkey]
                                    pz["last_seen_ts"] = now_wall
                                    pz["last_img"] = img
                                    pz["last_det"] = det
                                    continue
                                if zkey not in self.active_visits and (now_wall - self.zone_cooldown.get(zkey, 0.0)) < 6.0:
                                    continue
                                top5, fp_sim = self.classifier.classify_crop(det["crop_img"])
                                if fp_sim >= 0.86:
                                    log.info(
                                        "Rejected visual FP match in %s (yolo=%.2f, fp_sim=%.3f, top=%s)",
                                        det["zone_name"],
                                        det["conf"],
                                        fp_sim,
                                        top5[0]["common_name"] if top5 else "?",
                                    )
                                    continue
                                visit = self.active_visits.get(zkey)
                                if visit is None:
                                    visit = VisitAccumulator(det["zone_id"], det["zone_name"], now_wall)
                                    self.active_visits[zkey] = visit
                                visit.add(img, det, top5)
                        except Exception as exc:
                            log.warning("Frame processing error: %s", exc)

                # Finalize visits when bird leaves (>=8s quiet) or hits 35s cap (suppressing mid-perch spam until it leaves)
                now_wall = time.time()
                for zkey in list(self.active_visits.keys()):
                    v = self.active_visits[zkey]
                    age = now_wall - v.started_ts
                    quiet = now_wall - v.last_seen_ts
                    if quiet >= 8.0:
                        del self.active_visits[zkey]
                        self.zone_cooldown[zkey] = now_wall
                        self._upload_visit(v)
                    elif age >= 35.0:
                        del self.active_visits[zkey]
                        last_f = v.frames[-1] if v.frames else None
                        if last_f and zkey != "porch":
                            self.perched_zones[zkey] = {
                                "zone_id": v.zone_id,
                                "zone_name": v.zone_name,
                                "last_seen_ts": v.last_seen_ts,
                                "last_img": last_f["full_img"],
                                "last_det": {
                                    "crop_img": last_f["crop_img"],
                                    "display_crop": last_f.get("display_crop") or last_f["crop_img"],
                                    "conf": last_f["yolo_conf"],
                                    "sharpness": last_f["sharpness"],
                                    "bbox_pct": last_f["bbox_pct"],
                                },
                                "last_top5": last_f["top5"],
                            }
                        self.zone_cooldown[zkey] = now_wall
                        self._upload_visit(v)

                # When a long-perched bird finally departs (>=8s quiet), capture one clean departure clip
                for zkey in list(self.perched_zones.keys()):
                    pz = self.perched_zones[zkey]
                    if now_wall - pz["last_seen_ts"] >= 8.0:
                        del self.perched_zones[zkey]
                        self.zone_cooldown[zkey] = now_wall
                        dep = VisitAccumulator(pz["zone_id"], pz["zone_name"], pz["last_seen_ts"])
                        dep.add(pz["last_img"], pz["last_det"], pz["last_top5"])
                        dep.last_seen_ts = pz["last_seen_ts"]
                        self._upload_visit(dep)

                time.sleep(0.25)
        finally:
            if self.stream:
                self.stream.stop()
            if self.clips:
                self.clips.stop()
            self.gpu.close(self._release_models)


def main() -> None:
    BirdWatchWorker().run()


if __name__ == "__main__":
    main()
