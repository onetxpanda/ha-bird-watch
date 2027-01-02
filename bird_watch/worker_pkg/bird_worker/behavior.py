"""CV trajectory + motion-trail classifier for bird visit behavior.

Classifies each visit into one of:
  - "arriving"        : approached from porch/yard and landed/entered nest
  - "leaving"         : emerged from nest and departed toward porch/yard
  - "switching_nests" : moved between two distinct nest/planter zones (in-clip or within 45s)
  - "flying_around"   : porch-only sighting, or flew in and right back out without entering/staying
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image


def _zone_center(z: dict[str, Any]) -> tuple[float, float]:
    return (float(z["x1"]) + float(z["x2"])) / 2.0, (float(z["y1"]) + float(z["y2"])) / 2.0


def _zone_size(z: dict[str, Any]) -> float:
    return max(1.0, math.hypot(float(z["x2"]) - float(z["x1"]), float(z["y2"]) - float(z["y1"])))


def _bbox_center(b: list[float]) -> tuple[float, float]:
    return (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0


def classify_visit_behavior(
    sampled_frames: list[Image.Image],
    zones: list[dict[str, Any]],
    primary_zone: dict[str, Any] | None,
    primary_dets: list[tuple[int, dict[str, Any]]],
    detector: Any,
    conf_thresh: float = 0.25,
    recent_zone_visits: dict[str, tuple[float, str]] | None = None,
    visit_started_ts: float = 0.0,
    switch_window_s: float = 45.0,
) -> dict[str, str]:
    """Return {'behavior': ..., 'from_zone': ..., 'to_zone': ...} for a completed visit."""
    p_id = str(primary_zone["id"]) if primary_zone else ""
    p_name = str(primary_zone["name"]) if primary_zone else ""

    # 0. Open porch / non-nest detection
    if not primary_zone or not p_id:
        return {"behavior": "flying_around", "from_zone": "", "to_zone": ""}

    enabled_nests = [z for z in zones if z.get("kind") == "nest" and z.get("enabled", True)]
    exclude_zones = [z for z in zones if z.get("kind") == "exclude" and z.get("enabled", True)]

    n_frames = len(sampled_frames)
    if n_frames < 2:
        # Check cross-clip switch even if clip extraction had <2 frames
        if recent_zone_visits:
            prev = _recent_other_zone(recent_zone_visits, p_id, visit_started_ts, switch_window_s)
            if prev:
                return {"behavior": "switching_nests", "from_zone": prev, "to_zone": p_name}
        return {"behavior": "flying_around", "from_zone": "", "to_zone": ""}

    # 1. Build 320x180 grayscale thumbs & frame-to-frame diffs (exclude zones masked)
    thumbs = [np.asarray(im.resize((320, 180)).convert("L"), dtype=np.int16) for im in sampled_frames]
    diffs: list[np.ndarray] = []
    for i in range(1, n_frames):
        d = np.abs(thumbs[i] - thumbs[i - 1])
        for ez in exclude_zones:
            ex1, ey1 = max(0, int(ez["x1"] * 3.2)), max(0, int(ez["y1"] * 1.8))
            ex2, ey2 = min(320, int(ez["x2"] * 3.2)), min(180, int(ez["y2"] * 1.8))
            d[ey1:ey2, ex1:ex2] = 0
        diffs.append(d)

    # 2. Check OTHER nest/planter zones with clip motion for in-clip switching_nests
    timeline: list[tuple[int, str, str]] = [
        (fi, p_id, p_name) for fi, _ in primary_dets
    ]
    for oz in enabled_nests:
        oz_id = str(oz["id"])
        if oz_id == p_id:
            continue
        x1, y1 = max(0, int(oz["x1"] * 3.2)), max(0, int(oz["y1"] * 1.8))
        x2, y2 = min(320, int(oz["x2"] * 3.2)), min(180, int(oz["y2"] * 1.8))
        if x2 <= x1 or y2 <= y1:
            continue
        active_frames: list[tuple[float, int]] = []
        for idx, d in enumerate(diffs, start=1):
            roi_d = d[y1:y2, x1:x2]
            roi_lum = float(np.mean(thumbs[idx][y1:y2, x1:x2]))
            thr = max(5.0, min(14.0, roi_lum * 0.16))
            frac = float(np.mean(roi_d > thr))
            if frac > 0.015:
                active_frames.append((frac, idx))
        if not active_frames:
            continue
        active_frames.sort(reverse=True)
        for _, fi in active_frames[:5]:
            try:
                hit = detector.detect_in_zone(sampled_frames[fi], oz, conf_thresh=conf_thresh)
            except Exception:
                hit = None
            if hit:
                timeline.append((fi, oz_id, str(oz["name"])))

    timeline.sort(key=lambda t: t[0])
    distinct_zones: list[tuple[str, str]] = []
    for _, zid, zname in timeline:
        if not distinct_zones or distinct_zones[-1][0] != zid:
            distinct_zones.append((zid, zname))

    if len({zid for zid, _ in distinct_zones}) >= 2:
        from_name = distinct_zones[0][1]
        to_name = distinct_zones[-1][1]
        if from_name == to_name:
            # Visited A -> B -> A; report A -> B
            for zid, zname in distinct_zones[1:]:
                if zname != from_name:
                    to_name = zname
                    break
        return {"behavior": "switching_nests", "from_zone": from_name, "to_zone": to_name}

    # Check cross-clip switch from another nest visited within switch_window_s
    if recent_zone_visits:
        prev = _recent_other_zone(recent_zone_visits, p_id, visit_started_ts, switch_window_s)
        if prev:
            return {"behavior": "switching_nests", "from_zone": prev, "to_zone": p_name}

    # 3. Single-nest Arriving vs Leaving vs Flying around
    px1, py1 = float(primary_zone["x1"]), float(primary_zone["y1"])
    px2, py2 = float(primary_zone["x2"]), float(primary_zone["y2"])
    pw, ph = px2 - px1, py2 - py1

    # Inner nest box (padded 20%) and surrounding approach/departure corridor (±35% frame around nest)
    nx1 = max(0, int((px1 - pw * 0.20) * 3.2))
    ny1 = max(0, int((py1 - ph * 0.20) * 1.8))
    nx2 = min(320, int((px2 + pw * 0.20) * 3.2))
    ny2 = min(180, int((py2 + ph * 0.20) * 1.8))

    cx1 = max(0, int((px1 - 32.0) * 3.2))
    cy1 = max(0, int((py1 - 28.0) * 1.8))
    cx2 = min(320, int((px2 + 32.0) * 3.2))
    cy2 = min(180, int((py2 + 28.0) * 1.8))

    corridor_mask = np.zeros((180, 320), dtype=bool)
    corridor_mask[cy1:cy2, cx1:cx2] = True
    corridor_mask[ny1:ny2, nx1:nx2] = False
    for ez in exclude_zones:
        ex1, ey1 = max(0, int(ez["x1"] * 3.2)), max(0, int(ez["y1"] * 1.8))
        ex2, ey2 = min(320, int(ez["x2"] * 3.2)), min(180, int(ez["y2"] * 1.8))
        corridor_mask[ey1:ey2, ex1:ex2] = False

    nest_motion: list[float] = [0.0]
    open_motion: list[float] = [0.0]
    has_corridor = bool(np.any(corridor_mask))
    for idx, d in enumerate(diffs, start=1):
        roi_n = d[ny1:ny2, nx1:nx2]
        lum_n = float(np.mean(thumbs[idx][ny1:ny2, nx1:nx2])) if roi_n.size else 80.0
        thr_n = max(5.0, min(14.0, lum_n * 0.16))
        nest_motion.append(float(np.mean(roi_n > thr_n)) if roi_n.size else 0.0)

        if has_corridor:
            corr_d = d[corridor_mask]
            lum_c = float(np.mean(thumbs[idx][corridor_mask]))
            thr_c = max(6.0, min(16.0, lum_c * 0.16))
            open_motion.append(float(np.mean(corr_d > thr_c)))
        else:
            open_motion.append(0.0)

    # Determine first/last frame index of bird at nest
    if primary_dets:
        sorted_dets = sorted(primary_dets, key=lambda x: x[0])
        i_first = sorted_dets[0][0]
        i_last = sorted_dets[-1][0]
    else:
        sorted_dets = []
        active_n = [i for i, m in enumerate(nest_motion) if m > 0.015]
        if active_n:
            i_first, i_last = active_n[0], active_n[-1]
        else:
            return {"behavior": "flying_around", "from_zone": "", "to_zone": ""}

    # Measure open-porch approach motion before first nest frame vs departure motion after last nest frame
    # At 2 fps with 6s pre/post pad, scan up to 10 frames (~5s) before i_first and after i_last
    win_pre_lo = max(1, i_first - 10)
    win_post_hi = min(n_frames, i_last + 11)
    pre_slice = open_motion[win_pre_lo : i_first + 1] if i_first >= 1 else []
    post_slice = open_motion[min(n_frames - 1, i_last + 1) : win_post_hi] if i_last < n_frames - 1 else []
    pre_open = max(pre_slice) if pre_slice else 0.0
    post_open = max(post_slice) if post_slice else 0.0

    # Motion-centroid approach/departure direction in the corridor (toward nest vs away from nest)
    nz_cx_px = ((px1 + px2) / 2.0) * 3.2
    nz_cy_px = ((py1 + py2) / 2.0) * 1.8

    def _corridor_motion_trend(lo: int, hi: int) -> float:
        """Negative = moving TOWARD nest, positive = moving AWAY from nest."""
        pts: list[tuple[int, float]] = []
        for idx in range(max(1, lo), min(n_frames, hi)):
            if open_motion[idx] < 0.003:
                continue
            d = diffs[idx - 1]
            lum_c = float(np.mean(thumbs[idx][corridor_mask]))
            thr_c = max(6.0, min(16.0, lum_c * 0.16))
            ys, xs = np.nonzero(corridor_mask & (d > thr_c))
            if xs.size < 8:
                continue
            dist = math.hypot(float(np.mean(xs)) - nz_cx_px, float(np.mean(ys)) - nz_cy_px)
            pts.append((idx, dist))
        if len(pts) < 2:
            return 0.0
        return pts[-1][1] - pts[0][1]

    pre_trend = _corridor_motion_trend(win_pre_lo, i_first + 1) if has_corridor and i_first >= 2 else 0.0
    post_trend = _corridor_motion_trend(i_last + 1, win_post_hi) if has_corridor and i_last < n_frames - 2 else 0.0

    # Radial trajectory relative to nest center across detections
    radial_delta = 0.0
    if len(sorted_dets) >= 2:
        nz_cx, nz_cy = _zone_center(primary_zone)
        z_diag = _zone_size(primary_zone)
        c_first = _bbox_center(sorted_dets[0][1]["bbox_pct"])
        c_last = _bbox_center(sorted_dets[-1][1]["bbox_pct"])
        d_first = math.hypot(c_first[0] - nz_cx, c_first[1] - nz_cy) / z_diag
        d_last = math.hypot(c_last[0] - nz_cx, c_last[1] - nz_cy) / z_diag
        radial_delta = d_last - d_first  # negative = moving inward, positive = moving outward

    still_at_end = i_last >= n_frames - 3
    present_at_start = i_first <= 2
    quiet_before_nest = i_first >= 3 and max(nest_motion[1:i_first], default=0.0) < 0.012
    quiet_after_nest = i_last <= n_frames - 4 and max(nest_motion[i_last + 1 :], default=0.0) < 0.012

    # Flew in from open porch AND flew right back out without staying -> flying_around
    if (
        pre_open >= 0.006
        and post_open >= 0.006
        and not still_at_end
        and (max(pre_open, post_open) / max(1e-5, min(pre_open, post_open))) < 1.8
    ):
        return {"behavior": "flying_around", "from_zone": "", "to_zone": ""}

    arrive_score = 0.0
    leave_score = 0.0

    # Strong asymmetric open-porch approach vs departure (handles covered roosting pouches too:
    # bird flies in from porch -> enters pouch & disappears with NO post_open = arriving;
    # bird emerges from pouch with NO pre_open -> flies away with post_open = leaving)
    if pre_open >= 0.004 and pre_open > post_open * 1.35:
        arrive_score += 2.5
    if post_open >= 0.004 and post_open > pre_open * 1.35:
        leave_score += 2.5

    if pre_trend <= -12.0:
        arrive_score += 1.0
    if post_trend >= 12.0:
        leave_score += 1.0

    if radial_delta <= -0.10:
        arrive_score += 1.5
    elif radial_delta >= 0.10:
        leave_score += 1.5

    if still_at_end:
        arrive_score += 1.2
    if quiet_before_nest and post_open < 0.004 and not (leave_score > 0):
        arrive_score += 1.0
    if present_at_start and not still_at_end and quiet_after_nest and pre_open < 0.004 and post_open >= 0.003:
        leave_score += 1.2

    if arrive_score >= 1.0 and arrive_score > leave_score:
        return {"behavior": "arriving", "from_zone": "", "to_zone": p_name}
    if leave_score >= 1.0 and leave_score > arrive_score:
        return {"behavior": "leaving", "from_zone": p_name, "to_zone": ""}
    return {"behavior": "flying_around", "from_zone": "", "to_zone": ""}


def _recent_other_zone(
    recent_zone_visits: dict[str, tuple[float, str]],
    current_zone_id: str,
    now_ts: float,
    window_s: float,
) -> str:
    best_name = ""
    best_ts = 0.0
    for zid, (ended_ts, zname) in recent_zone_visits.items():
        if not zid or zid == current_zone_id:
            continue
        age = now_ts - ended_ts
        if -5.0 <= age <= window_s and ended_ts > best_ts:
            best_ts = ended_ts
            best_name = zname
    return best_name
