"""BirdNET-Go HTTP sync + audio-visual fusion logic."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from typing import Any, Callable

import aiohttp

from .db import BirdWatchDB
from .species import normalize_species_key

log = logging.getLogger("bird_watch.birdnet")


def _extract_source(row: dict[str, Any]) -> str:
    for key in ("source", "Source", "source_name", "sourceName", "SourceName", "SourceDisplayName", "SourceNode"):
        val = row.get(key)
        if isinstance(val, dict):
            for sub in ("displayName", "DisplayName", "name", "Name", "id", "ID"):
                sv = str(val.get(sub) or "").strip()
                if sv:
                    return sv
        elif isinstance(val, str) and val.strip():
            return val.strip()
    return ""


class BirdNETBridge:
    """Syncs local BirdNET-Go species list and recent audio detections for two-way fusion."""

    def __init__(
        self,
        db: BirdWatchDB,
        birdnet_url: str,
        camera_source: str = "Birds camera",
        on_audio_recorded: Callable[[float], None] | None = None,
    ) -> None:
        self.db = db
        self.birdnet_url = (birdnet_url or "").rstrip("/")
        self.camera_source = (camera_source or "").strip().lower()
        self.on_audio_recorded = on_audio_recorded
        self.last_sync_ts: float = 0.0
        self.last_error: str | None = None
        self.species_synced: int = 0

    async def sync_species_and_recent(self) -> None:
        if not self.birdnet_url:
            return
        timeout = aiohttp.ClientTimeout(total=10)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as sess:
                # 1. Pull full local species summary
                async with sess.get(f"{self.birdnet_url}/api/v2/analytics/species/summary") as r:
                    if r.status == 200:
                        data = await r.json()
                        items = data if isinstance(data, list) else (data.get("species") or [])
                        merged = self.db.merge_birdnet_species(items)
                        self.species_synced = len(items)
                        log.info("Synced %d BirdNET-Go species (%d total checklist)", len(items), len(merged))

                # 2. Pull most recent detections to backfill audio window
                async with sess.get(f"{self.birdnet_url}/api/v2/detections?limit=50") as r:
                    if r.status == 200:
                        data = await r.json()
                        rows = data if isinstance(data, list) else (data.get("data") or data.get("detections") or [])
                        for row in rows:
                            self._ingest_api_detection(row)

            self.last_sync_ts = time.time()
            self.last_error = None
        except Exception as exc:
            self.last_error = str(exc)
            log.warning("BirdNET-Go sync failed: %s", exc)

    def _ingest_api_detection(self, row: dict[str, Any]) -> None:
        common = str(row.get("common_name") or row.get("commonName") or "").strip()
        sci = str(row.get("scientific_name") or row.get("scientificName") or "").strip()
        if not common:
            return
        conf = float(row.get("confidence") or 0.0)
        src = _extract_source(row)
        ext_id = str(row.get("id") or "")
        ts = time.time()
        dt_str = row.get("timestamp") or row.get("begin_time") or row.get("beginTime")
        if isinstance(dt_str, (int, float)):
            ts = float(dt_str)
        elif isinstance(dt_str, str) and dt_str:
            try:
                ts = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).timestamp()
            except ValueError:
                pass
        elif row.get("date") and row.get("time"):
            try:
                ts = datetime.fromisoformat(f"{row['date']}T{row['time']}").timestamp()
            except ValueError:
                pass
        self.db.record_audio_event(ts, common, sci, conf, src, external_id=ext_id)
        if self.on_audio_recorded and abs(time.time() - ts) < 600:
            self.on_audio_recorded(ts)

    def ingest_mqtt_payload(self, payload: dict[str, Any]) -> None:
        """Ingest a real-time BirdNET-Go MQTT detection JSON message."""
        common = str(
            payload.get("CommonName")
            or payload.get("common_name")
            or payload.get("commonName")
            or payload.get("species")
            or ""
        ).strip()
        sci = str(
            payload.get("ScientificName")
            or payload.get("scientific_name")
            or payload.get("scientificName")
            or ""
        ).strip()
        if not common:
            return
        conf = float(payload.get("Confidence") or payload.get("confidence") or 0.0)
        src = _extract_source(payload)
        ts = time.time()
        begin = payload.get("BeginTime") or payload.get("Timestamp") or payload.get("timestamp")
        if isinstance(begin, str) and begin:
            try:
                ts = datetime.fromisoformat(begin.replace("Z", "+00:00")).timestamp()
            except ValueError:
                pass
        self.db.record_audio_event(ts, common, sci, conf, src)
        log.info("BirdNET-Go MQTT audio: %s (%.2f) from '%s'", common, conf, src)
        if self.on_audio_recorded:
            self.on_audio_recorded(ts)

    def fuse_prediction(
        self,
        sighting_ts: float,
        visual_top: list[dict[str, Any]],
        window_s: float = 60.0,
    ) -> dict[str, Any]:
        """Combine BioCLIP-2 visual top-K candidates with recent BirdNET-Go audio detections.

        Keeps raw visual predictions untouched for full transparency while applying a calibrated
        bonus when the same species was heard within ±window_s (stronger bonus if heard on the
        same Birds camera microphone).
        """
        if not visual_top:
            return {
                "species": "Unknown Bird",
                "scientific_name": "",
                "visual_species": "Unknown Bird",
                "visual_confidence": 0.0,
                "fused_confidence": 0.0,
                "audio_confirmed": False,
                "audio_species": "",
                "audio_confidence": 0.0,
                "audio_source": "",
                "audio_delta_s": None,
            }

        top0 = visual_top[0]
        raw_species = str(top0.get("common_name") or "Unknown Bird")
        raw_sci = str(top0.get("scientific_name") or "")
        raw_conf = float(top0.get("score") or 0.0)

        audio_events = self.db.recent_audio_events(sighting_ts, window_s=window_s)
        if not audio_events:
            return {
                "species": raw_species,
                "scientific_name": raw_sci,
                "visual_species": raw_species,
                "visual_confidence": raw_conf,
                "fused_confidence": raw_conf,
                "audio_confirmed": False,
                "audio_species": "",
                "audio_confidence": 0.0,
                "audio_source": "",
                "audio_delta_s": None,
            }

        # Index best audio event per species (prefer same camera mic + higher confidence + closer in time)
        best_audio: dict[str, dict[str, Any]] = {}
        for ev in audio_events:
            k = normalize_species_key(ev["common_name"])
            same_cam = bool(self.camera_source and self.camera_source in (ev.get("source") or "").lower())
            delta = abs(float(ev["ts"]) - sighting_ts)
            decay = max(0.25, 1.0 - (delta / max(1.0, window_s)))
            weight = (0.30 if same_cam else 0.16) * float(ev.get("confidence") or 0.5) * decay
            prev = best_audio.get(k)
            if not prev or weight > prev["_weight"]:
                best_audio[k] = {**ev, "_weight": weight, "_delta": round(delta, 1), "_same_cam": same_cam}

        # Score each visual candidate (within top-5) with audio boost
        best_choice: dict[str, Any] | None = None
        for idx, cand in enumerate(visual_top[:5]):
            cname = str(cand.get("common_name") or "")
            csci = str(cand.get("scientific_name") or "")
            vscore = float(cand.get("score") or 0.0)
            akey = normalize_species_key(cname)
            aev = best_audio.get(akey)
            # Only allow audio to promote a non-#1 visual candidate if it has plausible visual support (>=0.08)
            boost = (aev["_weight"] if (aev and (idx == 0 or vscore >= 0.08)) else 0.0)
            fused = min(0.99, vscore + boost)
            item = {
                "species": cname,
                "scientific_name": csci,
                "vscore": vscore,
                "fused": fused,
                "aev": aev if boost > 0 else None,
            }
            if best_choice is None or item["fused"] > best_choice["fused"]:
                best_choice = item

        assert best_choice is not None
        aev = best_choice["aev"]
        return {
            "species": best_choice["species"],
            "scientific_name": best_choice["scientific_name"],
            "visual_species": raw_species,
            "visual_confidence": round(raw_conf, 4),
            "fused_confidence": round(best_choice["fused"], 4),
            "audio_confirmed": aev is not None,
            "audio_species": aev["common_name"] if aev else "",
            "audio_confidence": round(float(aev["confidence"]), 3) if aev else 0.0,
            "audio_source": aev["source"] if aev else "",
            "audio_delta_s": aev["_delta"] if aev else None,
        }

    async def periodic_sync_loop(self, interval_s: float = 900.0) -> None:
        while True:
            await self.sync_species_and_recent()
            await asyncio.sleep(interval_s)
