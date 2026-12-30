"""RTSP keyframe reader with ffmpeg stderr corrupt-frame guard + rolling clip ring buffer."""

from __future__ import annotations

import collections
import logging
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("bird_watch.stream")

ERR_GRACE_S = 0.35


class KeyframeStream:
    """Reads native-resolution keyframes from go2rtc RTSP via ffmpeg rawvideo (zero MJPEG re-encode)."""

    def __init__(self, rtsp_url: str) -> None:
        self.rtsp_url = rtsp_url
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: tuple[float, int, int, bytes, float] | None = None  # (ts, w, h, rgb24, prev_ts)
        self._errors: collections.deque[tuple[float, str]] = collections.deque(maxlen=200)
        self._proc: subprocess.Popen[bytes] | None = None
        self.frames_received = 0
        self.corrupt_skipped = 0
        self.connected = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        p = self._proc
        if p and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass

    def _stderr_reader(self, pipe: Any) -> None:
        last_log = 0.0
        for raw in pipe:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            now = time.monotonic()
            with self._lock:
                self._errors.append((now, line))
            if now - last_log > 30.0:
                log.warning("ffmpeg stderr (%s): %s", self.rtsp_url, line[:240])
                last_log = now

    def _probe_dimensions(self) -> tuple[int, int] | None:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "info",
            "-rtsp_transport",
            "tcp",
            "-timeout",
            "8000000",
            "-skip_frame",
            "nokey",
            "-i",
            self.rtsp_url,
            "-an",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
            m = re.search(r"Video:[^\n]*?,\s*(\d{3,5})x(\d{3,5})", r.stderr or "")
            if m:
                w, h = int(m.group(1)), int(m.group(2))
                if w >= 320 and h >= 180:
                    return w, h
        except Exception as exc:
            log.warning("Stream dimension probe failed (%s): %s", self.rtsp_url, exc)
        return None

    def _run(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            dims = self._probe_dimensions()
            if not dims:
                log.warning("Could not probe stream dimensions (%s); retrying in %.0fs", self.rtsp_url, backoff)
                self._stop.wait(backoff)
                backoff = min(30.0, backoff * 1.5)
                continue
            w, h = dims
            frame_bytes = w * h * 3
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "repeat+error",
                "-rtsp_transport",
                "tcp",
                "-timeout",
                "10000000",
                "-skip_frame",
                "nokey",
                "-i",
                self.rtsp_url,
                "-an",
                "-fps_mode",
                "passthrough",
                "-vf",
                "setpts=N/TB",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
            log.info("Starting keyframe stream (%dx%d raw rgb24): %s", w, h, self.rtsp_url)
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            except Exception as exc:
                log.error("Failed to start ffmpeg: %s", exc)
                self._stop.wait(backoff)
                backoff = min(30.0, backoff * 1.5)
                continue

            self._proc = proc
            t_err = threading.Thread(target=self._stderr_reader, args=(proc.stderr,), daemon=True)
            t_err.start()

            buf = bytearray(frame_bytes)
            mv = memoryview(buf)
            prev_ts = time.monotonic()
            assert proc.stdout is not None
            try:
                while not self._stop.is_set():
                    got = 0
                    eof = False
                    while got < frame_bytes and not self._stop.is_set():
                        n = proc.stdout.readinto(mv[got:])
                        if not n:
                            eof = True
                            break
                        got += n
                    if eof or got < frame_bytes:
                        break
                    raw = bytes(buf)
                    now = time.monotonic()
                    with self._lock:
                        self._latest = (now, w, h, raw, prev_ts)
                        self.frames_received += 1
                        self.connected = True
                    prev_ts = now
                    backoff = 2.0
            finally:
                self.connected = False
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()

            if not self._stop.is_set():
                log.warning("Keyframe stream ended; reconnecting in %.0fs", backoff)
                self._stop.wait(backoff)
                backoff = min(30.0, backoff * 1.5)

    def get_clean_frame(self, last_used_ts: float = 0.0) -> tuple[float, int, int, bytes] | None:
        """Return (monotonic_ts, width, height, rgb24_bytes) if a fresh, uncorrupted keyframe is available."""
        with self._lock:
            item = self._latest
            if item is None:
                return None
            ts, w, h, raw, prev_ts = item
            if ts <= last_used_ts:
                return None
            # Wait briefly so trailing ffmpeg decode errors have a chance to arrive
            if time.monotonic() - ts < ERR_GRACE_S:
                return None
            # Reject if any ffmpeg error occurred between previous frame and ts + ERR_GRACE_S
            for ets, _ in self._errors:
                if prev_ts - 0.1 <= ets <= ts + ERR_GRACE_S:
                    self.corrupt_skipped += 1
                    return None
            return ts, w, h, raw


class RollingClipBuffer:
    """Maintains a tiny stream-copied rolling segment ring buffer to export short H.264 visit clips."""

    def __init__(self, rtsp_url: str, work_dir: Path) -> None:
        self.rtsp_url = rtsp_url
        self.seg_dir = work_dir / "ring_segments"
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        self._stop = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        p = self._proc
        if p and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass

    def _run(self) -> None:
        backoff = 3.0
        while not self._stop.is_set():
            for old in self.seg_dir.glob("seg_*.ts"):
                try:
                    old.unlink()
                except OSError:
                    pass
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-use_wallclock_as_timestamps",
                "1",
                "-rtsp_transport",
                "tcp",
                "-i",
                self.rtsp_url,
                "-c",
                "copy",
                "-f",
                "segment",
                "-segment_time",
                "4",
                "-segment_wrap",
                "5",
                "-reset_timestamps",
                "1",
                str(self.seg_dir / "seg_%02d.ts"),
            ]
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self._proc = proc
                while not self._stop.is_set() and proc.poll() is None:
                    self._stop.wait(1.0)
                if proc.poll() is None:
                    proc.terminate()
            except Exception as exc:
                log.warning("Clip ring buffer error: %s", exc)
            if not self._stop.is_set():
                self._stop.wait(backoff)
                backoff = min(30.0, backoff * 1.5)

    @staticmethod
    def _mp4_has_video(path: Path) -> bool:
        if not path.is_file() or path.stat().st_size <= 5000:
            return False
        try:
            pr = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_type",
                    "-of",
                    "default=nw=1:nk=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=8,
            )
            return pr.returncode == 0 and "video" in (pr.stdout or "")
        except Exception:
            return False

    def extract_recent_mp4(self, max_segments: int = 2) -> bytes | None:
        clip_mp4, _, _ = self.extract_visit_media(max_segments=max_segments, sample_fps=0.0)
        return clip_mp4

    def extract_visit_media(
        self,
        max_segments: int = 2,
        sample_fps: float = 3.0,
        max_frames: int = 12,
        crop_pct: list[float] | None = None,
        zone_pct: list[float] | None = None,
    ) -> tuple[bytes | None, bytes | None, list[bytes]]:
        """Stitch recent ring segments into full + native-4K close-up MP4s and sample native-4K JPEGs."""
        segs = sorted(
            (p for p in self.seg_dir.glob("seg_*.ts") if p.stat().st_size > 20_000),
            key=lambda p: p.stat().st_mtime,
        )
        if not segs:
            return None, None, []
        chosen = segs[-(max_segments + 1) : -1] if len(segs) >= 2 else segs[-1:]
        if not chosen:
            return None, None, []

        with tempfile.TemporaryDirectory(prefix="bwclip_") as td:
            tdp = Path(td)
            copies: list[Path] = []
            for idx, src in enumerate(chosen):
                dst = tdp / f"in_{idx}.ts"
                try:
                    shutil.copy2(src, dst)
                    copies.append(dst)
                except OSError:
                    pass
            if not copies:
                return None, None, []
            list_file = tdp / "concat.txt"
            list_file.write_text("\n".join(f"file '{c.name}'" for c in copies) + "\n", encoding="utf-8")
            out_mp4 = tdp / "visit.mp4"
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-fflags",
                "+genpts",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-vf",
                "setpts=PTS-STARTPTS,scale='min(1920,iw)':-2",
                "-af",
                "aresample=async=1:first_pts=0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "26",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                "-movflags",
                "+faststart",
                "-t",
                "8",
                "-y",
                str(out_mp4),
            ]
            r = subprocess.run(cmd, capture_output=True, timeout=25)
            mp4_bytes = out_mp4.read_bytes() if r.returncode == 0 and self._mp4_has_video(out_mp4) else None
            if mp4_bytes is None:
                log.warning(
                    "Full visit MP4 missing video track (rc=%d, err=%s)",
                    r.returncode,
                    (r.stderr or b"").decode("utf-8", errors="replace").strip()[:200],
                )

            # Encode native-4K close-up video framing the full nest zone (union with bird bbox) or generous bird box
            crop_mp4_bytes: bytes | None = None
            has_zone = bool(zone_pct and len(zone_pct) == 4)
            has_bbox = bool(crop_pct and len(crop_pct) == 4)
            if has_zone or has_bbox:
                if has_zone and has_bbox:
                    x1p = min(float(zone_pct[0]), float(crop_pct[0]))  # type: ignore[index]
                    y1p = min(float(zone_pct[1]), float(crop_pct[1]))  # type: ignore[index]
                    x2p = max(float(zone_pct[2]), float(crop_pct[2]))  # type: ignore[index]
                    y2p = max(float(zone_pct[3]), float(crop_pct[3]))  # type: ignore[index]
                    w_mult, h_mult = 1.15, 1.12
                elif has_zone:
                    x1p, y1p, x2p, y2p = [float(v) for v in zone_pct]  # type: ignore[union-attr]
                    w_mult, h_mult = 1.15, 1.12
                else:
                    x1p, y1p, x2p, y2p = [float(v) for v in crop_pct]  # type: ignore[union-attr]
                    w_mult, h_mult = 3.0, 2.6
                cxp = (x1p + x2p) / 200.0
                cyp = (y1p + y2p) / 200.0
                bwp = max(0.01, (x2p - x1p) / 100.0)
                bhp = max(0.01, (y2p - y1p) / 100.0)
                # Compute crop expression dynamically from input iw/ih so it works at any source resolution
                vf_crop = (
                    f"setpts=PTS-STARTPTS,crop="
                    f"w='trunc(min(iw,min(ih*1.6,max(640,max(iw*{bwp:.4f}*{w_mult:.2f},ih*{bhp:.4f}*{h_mult:.2f}*1.6))))/2)*2':"
                    f"h='trunc(min(ih,min(iw/1.6,max(400,max(iw*{bwp:.4f}*{w_mult:.2f}/1.6,ih*{bhp:.4f}*{h_mult:.2f}))))/2)*2':"
                    f"x='max(0,min(iw-ow,iw*{cxp:.4f}-ow/2))':"
                    f"y='max(0,min(ih-oh,ih*{cyp:.4f}-oh/2))'"
                )
                out_crop = tdp / "visit_crop.mp4"
                ccmd = [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-fflags",
                    "+genpts",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(list_file),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-vf",
                    vf_crop,
                    "-af",
                    "aresample=async=1:first_pts=0",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    "-movflags",
                    "+faststart",
                    "-t",
                    "8",
                    "-y",
                    str(out_crop),
                ]
                cr = subprocess.run(ccmd, capture_output=True, timeout=25)
                if cr.returncode == 0 and self._mp4_has_video(out_crop):
                    crop_mp4_bytes = out_crop.read_bytes()

            sampled_jpgs: list[bytes] = []
            if sample_fps > 0 and max_frames > 0:
                fdir = tdp / "frames"
                fdir.mkdir(exist_ok=True)
                fcmd = [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-fflags",
                    "+genpts",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(list_file),
                    "-map",
                    "0:v:0",
                    "-an",
                    "-vf",
                    f"setpts=PTS-STARTPTS,fps={sample_fps},format=yuvj420p",
                    "-strict",
                    "unofficial",
                    "-frames:v",
                    str(max_frames),
                    "-q:v",
                    "2",
                    str(fdir / "f_%03d.jpg"),
                ]
                fr = subprocess.run(fcmd, capture_output=True, timeout=20)
                if fr.returncode == 0:
                    for fp in sorted(fdir.glob("f_*.jpg")):
                        try:
                            data = fp.read_bytes()
                            if len(data) > 5000:
                                sampled_jpgs.append(data)
                        except OSError:
                            pass
            return mp4_bytes, crop_mp4_bytes, sampled_jpgs
