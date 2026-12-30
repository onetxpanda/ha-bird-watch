"""SQLite persistence for Bird Watch zones, sightings, species checklist, audio buffer, and workers."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .species import merge_species_lists

# Default starter zones (normalized 0..100 percentages: [x1, y1, x2, y2])
# Users can drag, resize, add, or delete any zone directly on the live camera view.
DEFAULT_ZONES: list[dict[str, Any]] = [
    {
        "id": "left_nest",
        "name": "Left Nest",
        "kind": "nest",
        "x1": 3.0,
        "y1": 8.0,
        "x2": 15.0,
        "y2": 30.0,
        "enabled": True,
    },
    {
        "id": "top_planter",
        "name": "Top Planter",
        "kind": "nest",
        "x1": 26.0,
        "y1": 24.0,
        "x2": 37.0,
        "y2": 49.0,
        "enabled": True,
    },
    {
        "id": "middle_planter",
        "name": "Middle Planter",
        "kind": "nest",
        "x1": 27.0,
        "y1": 54.0,
        "x2": 37.0,
        "y2": 76.0,
        "enabled": True,
    },
    {
        "id": "bottom_planter",
        "name": "Bottom Planter",
        "kind": "nest",
        "x1": 28.0,
        "y1": 78.0,
        "x2": 38.0,
        "y2": 98.0,
        "enabled": True,
    },
    {
        "id": "right_nest",
        "name": "Right Nest",
        "kind": "nest",
        "x1": 84.0,
        "y1": 6.0,
        "x2": 98.0,
        "y2": 28.0,
        "enabled": True,
    },
    {
        "id": "street_exclude",
        "name": "Street & Yard (Exclude)",
        "kind": "exclude",
        "x1": 46.0,
        "y1": 24.0,
        "x2": 93.0,
        "y2": 100.0,
        "enabled": True,
    },
]


class BirdWatchDB:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.media_dir = data_dir / "media"
        for sub in ("full", "crops", "clips"):
            (self.media_dir / sub).mkdir(parents=True, exist_ok=True)
        self.db_path = data_dir / "bird_watch.db"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS kv (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sightings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    ended_ts REAL,
                    camera TEXT NOT NULL,
                    zone_id TEXT NOT NULL DEFAULT '',
                    zone_name TEXT NOT NULL DEFAULT '',
                    species TEXT NOT NULL,
                    scientific_name TEXT NOT NULL DEFAULT '',
                    visual_species TEXT NOT NULL DEFAULT '',
                    visual_confidence REAL NOT NULL DEFAULT 0.0,
                    fused_confidence REAL NOT NULL DEFAULT 0.0,
                    yolo_confidence REAL NOT NULL DEFAULT 0.0,
                    visual_top_json TEXT NOT NULL DEFAULT '[]',
                    audio_confirmed INTEGER NOT NULL DEFAULT 0,
                    audio_species TEXT NOT NULL DEFAULT '',
                    audio_confidence REAL NOT NULL DEFAULT 0.0,
                    audio_source TEXT NOT NULL DEFAULT '',
                    audio_delta_s REAL,
                    manual_species TEXT NOT NULL DEFAULT '',
                    manual_scientific TEXT NOT NULL DEFAULT '',
                    false_positive INTEGER NOT NULL DEFAULT 0,
                    frames_voted INTEGER NOT NULL DEFAULT 1,
                    bbox_json TEXT NOT NULL DEFAULT '[]',
                    full_path TEXT NOT NULL DEFAULT '',
                    crop_path TEXT NOT NULL DEFAULT '',
                    clip_path TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_sightings_ts ON sightings(ts DESC);
                CREATE INDEX IF NOT EXISTS idx_sightings_species ON sightings(species);
                CREATE TABLE IF NOT EXISTS audio_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    common_name TEXT NOT NULL,
                    scientific_name TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    source TEXT NOT NULL DEFAULT '',
                    external_id TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_audio_ts ON audio_events(ts DESC);
                CREATE TABLE IF NOT EXISTS workers (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    token_hash TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    last_seen REAL NOT NULL DEFAULT 0,
                    ip TEXT NOT NULL DEFAULT '',
                    hostname TEXT NOT NULL DEFAULT '',
                    code_version TEXT NOT NULL DEFAULT '',
                    package_sha256 TEXT NOT NULL DEFAULT '',
                    device TEXT NOT NULL DEFAULT '',
                    status_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS pair_codes (
                    code TEXT PRIMARY KEY,
                    name TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );
                """
            )
            # Safe schema migrations for existing installations
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(sightings)").fetchall()}
            if "verified" not in cols:
                self._conn.execute("ALTER TABLE sightings ADD COLUMN verified INTEGER NOT NULL DEFAULT 0")
            if "clip_crop_path" not in cols:
                self._conn.execute("ALTER TABLE sightings ADD COLUMN clip_crop_path TEXT NOT NULL DEFAULT ''")
            if "behavior" not in cols:
                self._conn.execute("ALTER TABLE sightings ADD COLUMN behavior TEXT NOT NULL DEFAULT ''")
            if "from_zone" not in cols:
                self._conn.execute("ALTER TABLE sightings ADD COLUMN from_zone TEXT NOT NULL DEFAULT ''")
            if "to_zone" not in cols:
                self._conn.execute("ALTER TABLE sightings ADD COLUMN to_zone TEXT NOT NULL DEFAULT ''")
            if self._get_kv("zones") is None:
                self._set_kv("zones", DEFAULT_ZONES)
            if self._get_kv("species") is None:
                self._set_kv("species", merge_species_lists([], []))
            self._conn.commit()

    def _get_kv(self, key: str) -> Any:
        row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else None

    def _set_kv(self, key: str, value: Any) -> None:
        self._conn.execute(
            "INSERT INTO kv(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)),
        )

    # ---------------- Zones ----------------
    def get_zones(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._get_kv("zones") or []

    def set_zones(self, zones: list[dict[str, Any]]) -> list[dict[str, Any]]:
        clean: list[dict[str, Any]] = []
        for idx, z in enumerate(zones):
            zid = str(z.get("id") or f"zone_{idx+1}").strip().lower().replace(" ", "_")
            x1 = max(0.0, min(100.0, float(z.get("x1", 0))))
            y1 = max(0.0, min(100.0, float(z.get("y1", 0))))
            x2 = max(0.0, min(100.0, float(z.get("x2", 100))))
            y2 = max(0.0, min(100.0, float(z.get("y2", 100))))
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            kind = "exclude" if z.get("kind") == "exclude" else "nest"
            clean.append(
                {
                    "id": zid,
                    "name": str(z.get("name") or zid).strip() or zid,
                    "kind": kind,
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                    "enabled": bool(z.get("enabled", True)),
                }
            )
        with self._lock:
            self._set_kv("zones", clean)
            self._conn.commit()
        return clean

    # ---------------- Species Checklist ----------------
    def get_species(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._get_kv("species") or []

    def set_species(self, species: list[dict[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            self._set_kv("species", species)
            self._conn.commit()
        return species

    def merge_birdnet_species(self, birdnet_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            merged = merge_species_lists(self.get_species(), birdnet_items)
            self._set_kv("species", merged)
            self._conn.commit()
            return merged

    def config_hash(self, options: dict[str, Any]) -> str:
        payload = {
            "zones": self.get_zones(),
            "species": [s for s in self.get_species() if s.get("enabled", True)],
            "stream_name": options.get("stream_name"),
            "detect_every_s": options.get("detect_every_s"),
            "yolo_confidence": options.get("yolo_confidence"),
            "bioclip_min_confidence": options.get("bioclip_min_confidence"),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    # ---------------- Audio Events ----------------
    def record_audio_event(
        self,
        ts: float,
        common_name: str,
        scientific_name: str = "",
        confidence: float = 0.0,
        source: str = "",
        external_id: str = "",
    ) -> None:
        if not common_name:
            return
        with self._lock:
            if external_id:
                row = self._conn.execute(
                    "SELECT id FROM audio_events WHERE external_id=?", (external_id,)
                ).fetchone()
                if row:
                    return
            else:
                # Deduplicate same species/source within 3 seconds
                row = self._conn.execute(
                    "SELECT id FROM audio_events WHERE common_name=? AND source=? AND ABS(ts - ?) < 3.0",
                    (common_name, source, ts),
                ).fetchone()
                if row:
                    return
            self._conn.execute(
                "INSERT INTO audio_events(ts, common_name, scientific_name, confidence, source, external_id) VALUES(?,?,?,?,?,?)",
                (ts, common_name, scientific_name, float(confidence), source, external_id),
            )
            # Keep last 48 hours of audio events
            self._conn.execute("DELETE FROM audio_events WHERE ts < ?", (time.time() - 48 * 3600,))
            self._conn.commit()

    def recent_audio_events(self, center_ts: float, window_s: float = 60.0) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ts, common_name, scientific_name, confidence, source
                FROM audio_events
                WHERE ts BETWEEN ? AND ?
                ORDER BY ABS(ts - ?) ASC
                """,
                (center_ts - window_s, center_ts + window_s, center_ts),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---------------- Sightings ----------------
    def insert_sighting(self, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO sightings(
                    ts, ended_ts, camera, zone_id, zone_name,
                    species, scientific_name, visual_species,
                    visual_confidence, fused_confidence, yolo_confidence,
                    visual_top_json, audio_confirmed, audio_species,
                    audio_confidence, audio_source, audio_delta_s,
                    frames_voted, bbox_json, full_path, crop_path, clip_path, clip_crop_path,
                    behavior, from_zone, to_zone, notes
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    float(data.get("ts") or time.time()),
                    data.get("ended_ts"),
                    str(data.get("camera") or "birds_camera"),
                    str(data.get("zone_id") or ""),
                    str(data.get("zone_name") or ""),
                    str(data.get("species") or "Unknown Bird"),
                    str(data.get("scientific_name") or ""),
                    str(data.get("visual_species") or ""),
                    float(data.get("visual_confidence") or 0.0),
                    float(data.get("fused_confidence") or 0.0),
                    float(data.get("yolo_confidence") or 0.0),
                    json.dumps(data.get("visual_top") or []),
                    1 if data.get("audio_confirmed") else 0,
                    str(data.get("audio_species") or ""),
                    float(data.get("audio_confidence") or 0.0),
                    str(data.get("audio_source") or ""),
                    data.get("audio_delta_s"),
                    int(data.get("frames_voted") or 1),
                    json.dumps(data.get("bbox") or []),
                    str(data.get("full_path") or ""),
                    str(data.get("crop_path") or ""),
                    str(data.get("clip_path") or ""),
                    str(data.get("clip_crop_path") or ""),
                    str(data.get("behavior") or ""),
                    str(data.get("from_zone") or ""),
                    str(data.get("to_zone") or ""),
                    str(data.get("notes") or ""),
                ),
            )
            self._conn.commit()
            return self.get_sighting(cur.lastrowid)  # type: ignore[arg-type]

    def _row_to_sighting(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["visual_top"] = json.loads(d.pop("visual_top_json", "[]") or "[]")
        d["bbox"] = json.loads(d.pop("bbox_json", "[]") or "[]")
        d["audio_confirmed"] = bool(d["audio_confirmed"])
        d["false_positive"] = bool(d["false_positive"])
        d["verified"] = bool(d.get("verified", 0))
        d["effective_species"] = d["manual_species"] or d["species"]
        d["effective_scientific"] = d["manual_scientific"] or d["scientific_name"]
        return d

    def find_sightings_in_window(self, center_ts: float, window_s: float = 60.0) -> list[dict[str, Any]]:
        """Find non-FP, non-manually-relabeled sightings within ±window_s for retroactive audio fusion."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM sightings
                WHERE false_positive = 0
                  AND manual_species = ''
                  AND ts BETWEEN ? AND ?
                ORDER BY ts DESC
                """,
                (center_ts - window_s, center_ts + window_s),
            ).fetchall()
            return [self._row_to_sighting(r) for r in rows]

    def update_sighting_fusion(self, sid: int, fused: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE sightings
                SET species=?, scientific_name=?, fused_confidence=?,
                    audio_confirmed=?, audio_species=?, audio_confidence=?,
                    audio_source=?, audio_delta_s=?
                WHERE id=? AND manual_species='' AND false_positive=0
                """,
                (
                    str(fused["species"]),
                    str(fused.get("scientific_name") or ""),
                    float(fused["fused_confidence"]),
                    1 if fused.get("audio_confirmed") else 0,
                    str(fused.get("audio_species") or ""),
                    float(fused.get("audio_confidence") or 0.0),
                    str(fused.get("audio_source") or ""),
                    fused.get("audio_delta_s"),
                    sid,
                ),
            )
            self._conn.commit()
            return self.get_sighting(sid)

    def list_prototype_samples(self, max_per_species: int = 20) -> list[dict[str, Any]]:
        """Return confirmed or manually relabeled crops used for BioCLIP-2 few-shot visual prototypes."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, COALESCE(NULLIF(manual_species,''), species) AS sp,
                       COALESCE(NULLIF(manual_scientific,''), scientific_name) AS sci,
                       crop_path
                FROM sightings
                WHERE false_positive = 0
                  AND crop_path != ''
                  AND (verified = 1 OR manual_species != '')
                ORDER BY ts DESC
                """
            ).fetchall()
        counts: dict[str, int] = {}
        out: list[dict[str, Any]] = []
        for r in rows:
            sp = str(r["sp"] or "").strip()
            if not sp or sp.lower() == "unknown bird":
                continue
            c = counts.get(sp, 0)
            if c >= max_per_species:
                continue
            counts[sp] = c + 1
            out.append(
                {
                    "id": r["id"],
                    "common_name": sp,
                    "scientific_name": str(r["sci"] or ""),
                    "crop_name": Path(str(r["crop_path"])).name,
                }
            )
        return out

    def list_fp_samples(self, max_total: int = 40) -> list[dict[str, Any]]:
        """Return marked false-positive crops for visual FP rejection in BioCLIP-2 image space."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, crop_path
                FROM sightings
                WHERE false_positive = 1
                  AND crop_path != ''
                ORDER BY ts DESC
                LIMIT ?
                """,
                (max_total,),
            ).fetchall()
        return [{"id": r["id"], "crop_name": Path(str(r["crop_path"])).name} for r in rows]

    def prototypes_hash(self) -> str:
        samples = self.list_prototype_samples()
        fps = self.list_fp_samples()
        raw = json.dumps(
            {
                "pos": [(s["id"], s["common_name"], s["crop_name"]) for s in samples],
                "fp": [(f["id"], f["crop_name"]) for f in fps],
            },
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def get_sighting(self, sid: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sightings WHERE id=?", (sid,)).fetchone()
            return self._row_to_sighting(row) if row else None

    def list_sightings(
        self,
        limit: int = 60,
        offset: int = 0,
        zone_id: str = "",
        species: str = "",
        include_false_positives: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if not include_false_positives:
            clauses.append("false_positive = 0")
        if zone_id:
            clauses.append("zone_id = ?")
            args.append(zone_id)
        if species:
            clauses.append("(COALESCE(NULLIF(manual_species,''), species) = ?)")
            args.append(species)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM sightings {where} ORDER BY ts DESC LIMIT ? OFFSET ?",
                (*args, limit, offset),
            ).fetchall()
            return [self._row_to_sighting(r) for r in rows]

    def relabel_sighting(
        self,
        sid: int,
        manual_species: str | None = None,
        manual_scientific: str | None = None,
        false_positive: bool | None = None,
        verified: bool | None = None,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            cur = self.get_sighting(sid)
            if not cur:
                return None
            ms = cur["manual_species"] if manual_species is None else manual_species.strip()
            msc = cur["manual_scientific"] if manual_scientific is None else manual_scientific.strip()
            fp = cur["false_positive"] if false_positive is None else bool(false_positive)
            if verified is None:
                vf = True if (manual_species is not None and ms and not fp) else (False if fp else cur["verified"])
            else:
                vf = bool(verified) and not fp
            nt = cur["notes"] if notes is None else notes
            self._conn.execute(
                "UPDATE sightings SET manual_species=?, manual_scientific=?, false_positive=?, verified=?, notes=? WHERE id=?",
                (ms, msc, 1 if fp else 0, 1 if vf else 0, nt, sid),
            )
            self._conn.commit()
            return self.get_sighting(sid)

    def update_sighting_clip(self, sid: int, clip_path: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE sightings SET clip_path=? WHERE id=?", (clip_path, sid))
            self._conn.commit()

    def update_sighting_clip_crop(self, sid: int, clip_crop_path: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE sightings SET clip_crop_path=? WHERE id=?", (clip_crop_path, sid))
            self._conn.commit()

    def clear_sighting_clips(self, sid: int, clear_full: bool = False, clear_crop: bool = False) -> None:
        sets: list[str] = []
        if clear_full:
            sets.append("clip_path=''")
        if clear_crop:
            sets.append("clip_crop_path=''")
        if not sets:
            return
        with self._lock:
            self._conn.execute(f"UPDATE sightings SET {', '.join(sets)} WHERE id=?", (sid,))
            self._conn.commit()

    def list_sightings_with_clips(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, clip_path, clip_crop_path FROM sightings WHERE clip_path != '' OR clip_crop_path != ''"
            ).fetchall()
            return [dict(r) for r in rows]

    def list_sightings_missing_behavior(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM sightings
                WHERE false_positive = 0 AND clip_path != '' AND behavior = ''
                ORDER BY ts ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [self._row_to_sighting(r) for r in rows]

    def update_sighting_behavior(self, sid: int, behavior: str, from_zone: str = "", to_zone: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sightings SET behavior=?, from_zone=?, to_zone=? WHERE id=?",
                (behavior, from_zone, to_zone, sid),
            )
            self._conn.commit()

    def delete_sighting(self, sid: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT full_path, crop_path, clip_path, clip_crop_path FROM sightings WHERE id=?", (sid,)
            ).fetchone()
            if not row:
                return False
            for col in ("full_path", "crop_path", "clip_path", "clip_crop_path"):
                rel = row[col]
                if rel:
                    p = self.media_dir / rel
                    if p.is_file():
                        try:
                            p.unlink()
                        except OSError:
                            pass
            self._conn.execute("DELETE FROM sightings WHERE id=?", (sid,))
            self._conn.commit()
            return True

    def stats_summary(self) -> dict[str, Any]:
        now = time.time()
        local_midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        with self._lock:
            total = self._conn.execute(
                "SELECT COUNT(*) FROM sightings WHERE false_positive=0"
            ).fetchone()[0]
            today_count = self._conn.execute(
                "SELECT COUNT(*) FROM sightings WHERE false_positive=0 AND ts >= ?",
                (local_midnight,),
            ).fetchone()[0]
            audio_confirmed = self._conn.execute(
                "SELECT COUNT(*) FROM sightings WHERE false_positive=0 AND audio_confirmed=1"
            ).fetchone()[0]
            species_rows = self._conn.execute(
                """
                SELECT
                    COALESCE(NULLIF(manual_species,''), species) AS sp,
                    MAX(COALESCE(NULLIF(manual_scientific,''), scientific_name)) AS sci,
                    COUNT(*) AS visits,
                    SUM(CASE WHEN ts >= ? THEN 1 ELSE 0 END) AS visits_today,
                    SUM(audio_confirmed) AS audio_matches,
                    SUM(CASE WHEN (verified = 1 OR manual_species != '') AND crop_path != '' THEN 1 ELSE 0 END) AS prototype_crops,
                    MAX(fused_confidence) AS max_conf,
                    MAX(ts) AS last_seen
                FROM sightings
                WHERE false_positive = 0
                GROUP BY sp
                ORDER BY visits DESC, last_seen DESC
                """,
                (local_midnight,),
            ).fetchall()
            zone_rows = self._conn.execute(
                """
                SELECT zone_id, zone_name, COUNT(*) AS visits, MAX(ts) AS last_seen
                FROM sightings
                WHERE false_positive = 0 AND zone_id != ''
                GROUP BY zone_id
                ORDER BY visits DESC
                """
            ).fetchall()
            latest = self._conn.execute(
                "SELECT * FROM sightings WHERE false_positive=0 ORDER BY ts DESC LIMIT 1"
            ).fetchone()
            ts_rows = self._conn.execute(
                "SELECT ts FROM sightings WHERE false_positive=0"
            ).fetchall()
            hourly_counts = [0] * 24
            hourly_today = [0] * 24
            for r in ts_rows:
                t = float(r["ts"])
                h = datetime.fromtimestamp(t).hour
                hourly_counts[h] += 1
                if t >= local_midnight:
                    hourly_today[h] += 1
            peak_count = max(hourly_counts) if hourly_counts else 0
            peak_hour = hourly_counts.index(peak_count) if peak_count > 0 else None
            active_hrs = [h for h, c in enumerate(hourly_counts) if c > 0]
            return {
                "total_sightings": total,
                "today_sightings": today_count,
                "audio_confirmed_total": audio_confirmed,
                "unique_species": len(species_rows),
                "unique_species_today": sum(1 for r in species_rows if r["visits_today"] > 0),
                "species_breakdown": [dict(r) for r in species_rows],
                "zone_breakdown": [dict(r) for r in zone_rows],
                "hourly_counts": hourly_counts,
                "hourly_today": hourly_today,
                "peak_hour": peak_hour,
                "peak_count": peak_count,
                "active_start_hour": active_hrs[0] if active_hrs else None,
                "active_end_hour": active_hrs[-1] if active_hrs else None,
                "latest": self._row_to_sighting(latest) if latest else None,
                "now": now,
            }

    def prune_media(self, retention_days: int = 30, max_storage_mb: int = 4096) -> int:
        cutoff = time.time() - max(1, retention_days) * 86400
        removed = 0
        with self._lock:
            old = self._conn.execute("SELECT id FROM sightings WHERE ts < ?", (cutoff,)).fetchall()
            for r in old:
                if self.delete_sighting(r["id"]):
                    removed += 1
            # Size cap
            total_bytes = sum(p.stat().st_size for p in self.media_dir.rglob("*") if p.is_file())
            cap_bytes = max(128, max_storage_mb) * 1024 * 1024
            if total_bytes > cap_bytes:
                rows = self._conn.execute(
                    "SELECT id FROM sightings ORDER BY ts ASC LIMIT 200"
                ).fetchall()
                for r in rows:
                    if total_bytes <= cap_bytes * 0.85:
                        break
                    s = self.get_sighting(r["id"])
                    if s:
                        for col in ("full_path", "crop_path", "clip_path", "clip_crop_path"):
                            if s[col]:
                                fp = self.media_dir / s[col]
                                if fp.is_file():
                                    total_bytes -= fp.stat().st_size
                    if self.delete_sighting(r["id"]):
                        removed += 1
        return removed

    # ---------------- Workers & Pairing ----------------
    def create_pair_code(self, name: str = "GPU Worker") -> dict[str, Any]:
        code = secrets.token_hex(4).upper()
        now = time.time()
        exp = now + 900
        with self._lock:
            self._conn.execute("DELETE FROM pair_codes WHERE expires_at < ?", (now,))
            self._conn.execute(
                "INSERT INTO pair_codes(code, name, created_at, expires_at) VALUES(?,?,?,?)",
                (code, name.strip() or "GPU Worker", now, exp),
            )
            self._conn.commit()
        return {"code": code, "name": name.strip() or "GPU Worker", "expires_at": exp}

    def redeem_pair_code(self, code: str, hostname: str, ip: str) -> dict[str, Any] | None:
        code = code.strip().upper()
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT code, name, expires_at FROM pair_codes WHERE code=?", (code,)
            ).fetchone()
            if not row or row["expires_at"] < now:
                return None
            self._conn.execute("DELETE FROM pair_codes WHERE code=?", (code,))
            wid = "worker_" + secrets.token_hex(6)
            token = "bw_" + secrets.token_urlsafe(32)
            thash = hashlib.sha256(token.encode("utf-8")).hexdigest()
            self._conn.execute(
                """
                INSERT INTO workers(id, name, token_hash, created_at, last_seen, ip, hostname)
                VALUES(?,?,?,?,?,?,?)
                """,
                (wid, row["name"] or hostname or wid, thash, now, now, ip, hostname),
            )
            self._conn.commit()
            return {"worker_id": wid, "name": row["name"], "token": token}

    def auth_worker(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        thash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM workers WHERE token_hash=?", (thash,)
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["status"] = json.loads(d.pop("status_json", "{}") or "{}")
            return d

    def update_worker_checkin(self, wid: str, ip: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE workers
                SET last_seen=?, ip=?, hostname=COALESCE(NULLIF(?,''), hostname),
                    code_version=?, package_sha256=?, device=?, status_json=?
                WHERE id=?
                """,
                (
                    time.time(),
                    ip,
                    str(payload.get("hostname") or ""),
                    str(payload.get("code_version") or ""),
                    str(payload.get("package_sha256") or ""),
                    str(payload.get("device") or ""),
                    json.dumps(payload.get("status") or {}),
                    wid,
                ),
            )
            self._conn.commit()

    def list_workers(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            rows = self._conn.execute("SELECT * FROM workers ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d.pop("token_hash", None)
                d["status"] = json.loads(d.pop("status_json", "{}") or "{}")
                d["online"] = (now - float(d.get("last_seen") or 0)) < 45.0
                out.append(d)
            return out

    def delete_worker(self, wid: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM workers WHERE id=?", (wid,))
            self._conn.commit()
            return cur.rowcount > 0
