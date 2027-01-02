"""Stage 1: Native-4K Nest ROI + Masked Full-Frame YOLO Bird Detector with Motion Gate."""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

log = logging.getLogger("bird_watch.detector")

COCO_BIRD_CLASS = 14


def _iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def _laplacian_sharpness(img: Image.Image) -> float:
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    if arr.shape[0] < 4 or arr.shape[1] < 4:
        return 0.0
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _lift_dark_crop(img: Image.Image, target_mean: float = 105.0) -> Image.Image:
    """Apply fast LUT gamma shadow-lift when a backlit/shadowed crop is very dark."""
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    m = float(np.mean(arr)) if arr.size else 255.0
    if m >= 75.0:
        return img
    gamma = max(0.38, min(0.85, math.log(target_mean / 255.0) / math.log(max(m / 255.0, 0.04))))
    lut = [min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)]
    if img.mode == "RGB":
        return img.point(lut * 3)
    return img.convert("RGB").point(lut * 3)


def make_display_crop(
    img: Image.Image,
    bbox: list[float],
    min_w: int = 448,
    aspect: float = 1.6,
) -> Image.Image:
    """Extract a crisp native-4K 16:10 close-up centered on the bird (no upscaling or head/tail clipping)."""
    w, h = img.size
    bx1, by1, bx2, by2 = bbox
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0

    cw = max(float(min_w), bw * 2.2, bh * 1.85 * aspect)
    cw = min(cw, float(w), float(h) * aspect)
    ch = cw / aspect

    x1 = max(0.0, min(w - cw, cx - cw / 2.0))
    y1 = max(0.0, min(h - ch, cy - ch / 2.0))
    return img.crop((int(round(x1)), int(round(y1)), int(round(x1 + cw)), int(round(y1 + ch))))


class BirdDetector:
    """Runs YOLO11s on native-res nest ROI crops + masked full frame with fast motion pre-gating."""

    def __init__(self, model_name: str = "yolo11s.pt") -> None:
        self.model_name = model_name
        self.model = YOLO(model_name)
        self._device = "cpu"
        self._prev_thumb: np.ndarray | None = None
        self._bg_frame: np.ndarray | None = None
        self._bg_frames_seen: int = 0
        self._last_full_scan = 0.0

    def to(self, device: str) -> None:
        if device == self._device:
            return
        try:
            self.model.to(device)
            self._device = device
        except Exception as exc:
            log.warning("YOLO move to %s failed: %s", device, exc)
            self.model.to("cpu")
            self._device = "cpu"

    def release_gpu(self) -> None:
        self.to("cpu")

    def _motion_regions(self, img: Image.Image, zones: list[dict[str, Any]]) -> tuple[set[str], bool]:
        """Fast 320x180 motion check returning (active_nest_zone_ids, global_porch_motion)."""
        thumb = np.asarray(img.resize((320, 180)).convert("L"), dtype=np.int16)
        if self._prev_thumb is None or self._prev_thumb.shape != thumb.shape:
            self._prev_thumb = thumb
            all_nests = {str(z["id"]) for z in zones if z.get("kind") == "nest" and z.get("enabled", True)}
            return all_nests, True
        diff = np.abs(thumb - self._prev_thumb)
        self._prev_thumb = thumb
        # Mask out exclude zones
        for z in zones:
            if z.get("kind") == "exclude" and z.get("enabled", True):
                x1, y1 = int(z["x1"] * 3.2), int(z["y1"] * 1.8)
                x2, y2 = int(z["x2"] * 3.2), int(z["y2"] * 1.8)
                diff[y1:y2, x1:x2] = 0
        active_nests: set[str] = set()
        for z in zones:
            if z.get("kind") == "nest" and z.get("enabled", True):
                x1, y1 = max(0, int(z["x1"] * 3.2)), max(0, int(z["y1"] * 1.8))
                x2, y2 = min(320, int(z["x2"] * 3.2)), min(180, int(z["y2"] * 1.8))
                roi_d = diff[y1:y2, x1:x2]
                if roi_d.size > 0:
                    roi_lum = float(np.mean(thumb[y1:y2, x1:x2]))
                    thr = max(5.0, min(14.0, roi_lum * 0.16))
                    if float(np.mean(roi_d > thr)) > 0.015:
                        active_nests.add(str(z["id"]))
        global_motion = float(np.mean(diff > 18)) > 0.006
        return active_nests, global_motion

    def _update_bg(self, frame_gray: np.ndarray, exclude_boxes: list[list[float]], w: int, h: int) -> None:
        """Slowly update running empty-scene background model outside active bird detections."""
        if self._bg_frame is None or self._bg_frame.shape != frame_gray.shape:
            self._bg_frame = frame_gray.copy()
            self._bg_frames_seen = 1
            return
        alpha = 0.25 if self._bg_frames_seen < 6 else 0.03
        mask = np.ones(frame_gray.shape, dtype=bool)
        bh_g, bw_g = frame_gray.shape
        for bx1, by1, bx2, by2 in exclude_boxes:
            gx1 = max(0, int((bx1 / max(1, w)) * bw_g))
            gy1 = max(0, int((by1 / max(1, h)) * bh_g))
            gx2 = min(bw_g, int((bx2 / max(1, w)) * bw_g) + 1)
            gy2 = min(bh_g, int((by2 / max(1, h)) * bh_g) + 1)
            mask[gy1:gy2, gx1:gx2] = False
        self._bg_frame[mask] = (1.0 - alpha) * self._bg_frame[mask] + alpha * frame_gray[mask]
        self._bg_frames_seen += 1

    def _bbox_foreground_score(
        self, frame_gray: np.ndarray, bbox: list[float], w: int, h: int
    ) -> tuple[float, float, float]:
        """Return (changed_pixel_fraction, p90_abs_diff, adaptive_p90_thresh) vs static background."""
        if self._bg_frame is None or self._bg_frames_seen < 3:
            return 1.0, 255.0, 20.0
        bh_g, bw_g = frame_gray.shape
        gx1 = max(0, int((bbox[0] / max(1, w)) * bw_g))
        gy1 = max(0, int((bbox[1] / max(1, h)) * bh_g))
        gx2 = min(bw_g, max(gx1 + 2, int((bbox[2] / max(1, w)) * bw_g)))
        gy2 = min(bh_g, max(gy1 + 2, int((bbox[3] / max(1, h)) * bh_g)))
        bg_patch = self._bg_frame[gy1:gy2, gx1:gx2]
        patch = np.abs(frame_gray[gy1:gy2, gx1:gx2] - bg_patch)
        if patch.size == 0:
            return 0.0, 0.0, 20.0
        bg_lum = max(20.0, float(np.mean(bg_patch)))
        px_thr = max(5.0, min(16.0, bg_lum * 0.16))
        p90_thr = max(7.0, min(20.0, bg_lum * 0.22))
        return float(np.mean(patch > px_thr)), float(np.percentile(patch, 90)), p90_thr

    def detect(
        self,
        img: Image.Image,
        zones: list[dict[str, Any]],
        conf_thresh: float = 0.30,
        force_scan: bool = False,
    ) -> list[dict[str, Any]]:
        """Return deduplicated foreground bird detections in full-image pixel coords."""
        w, h = img.size
        frame_gray = np.asarray(img.resize((640, 360)).convert("L"), dtype=np.float32)

        now = time.monotonic()
        sweep_interval = 120.0 if self._device == "cpu" else 60.0
        full_sweep = force_scan or (now - self._last_full_scan) >= sweep_interval
        active_nests, global_motion = self._motion_regions(img, zones)
        if not full_sweep and not active_nests and not global_motion:
            self._update_bg(frame_gray, [], w, h)
            return []
        if full_sweep:
            self._last_full_scan = now

        raw_dets: list[dict[str, Any]] = []

        # 1. Native-resolution Nest ROI crops (only zones with motion unless full sweep)
        nest_zones = [z for z in zones if z.get("kind") == "nest" and z.get("enabled", True)]
        for z in nest_zones:
            if not full_sweep and str(z["id"]) not in active_nests:
                continue
            zx1 = max(0, int((z["x1"] / 100.0) * w))
            zy1 = max(0, int((z["y1"] / 100.0) * h))
            zx2 = min(w, int((z["x2"] / 100.0) * w))
            zy2 = min(h, int((z["y2"] / 100.0) * h))
            if zx2 - zx1 < 40 or zy2 - zy1 < 40:
                continue
            # Pad crop 25% around nest zone so birds perched on the rim/beam are fully inside
            pw = int((zx2 - zx1) * 0.25)
            ph = int((zy2 - zy1) * 0.25)
            cx1, cy1 = max(0, zx1 - pw), max(0, zy1 - ph)
            cx2, cy2 = min(w, zx2 + pw), min(h, zy2 + ph)
            crop = _lift_dark_crop(img.crop((cx1, cy1, cx2, cy2)))
            res = self.model.predict(
                crop,
                classes=[COCO_BIRD_CLASS],
                conf=conf_thresh,
                imgsz=640,
                device=self._device,
                verbose=False,
            )
            for box in res[0].boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                gx1, gy1, gx2, gy2 = cx1 + bx1, cy1 + by1, cx1 + bx2, cy1 + by2
                raw_dets.append(
                    {
                        "bbox": [gx1, gy1, gx2, gy2],
                        "conf": float(box.conf[0]),
                        "zone_id": z["id"],
                        "zone_name": z["name"],
                        "from_roi": True,
                    }
                )

        # 2. Masked full-frame pass (only on global porch motion or periodic full sweep)
        exclude_zones = [z for z in zones if z.get("kind") == "exclude" and z.get("enabled", True)]
        if full_sweep or global_motion:
            full_in = img.copy() if exclude_zones else img
            if exclude_zones:
                draw = ImageDraw.Draw(full_in)
                for z in exclude_zones:
                    draw.rectangle(
                        [
                            int((z["x1"] / 100.0) * w),
                            int((z["y1"] / 100.0) * h),
                            int((z["x2"] / 100.0) * w),
                            int((z["y2"] / 100.0) * h),
                        ],
                        fill=(114, 114, 114),
                    )
            full_imgsz = 960 if self._device == "cpu" else 1280
            res_full = self.model.predict(
                full_in,
                classes=[COCO_BIRD_CLASS],
                conf=conf_thresh,
                imgsz=full_imgsz,
                device=self._device,
                verbose=False,
            )
            for box in res_full[0].boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                cx_pct = ((bx1 + bx2) / 2.0) / w * 100.0
                cy_pct = ((by1 + by2) / 2.0) / h * 100.0
                # Drop if center falls inside an exclude zone
                if any(
                    z["x1"] <= cx_pct <= z["x2"] and z["y1"] <= cy_pct <= z["y2"]
                    for z in exclude_zones
                ):
                    continue
                matched_id, matched_name = "", "Porch"
                for z in nest_zones:
                    if z["x1"] <= cx_pct <= z["x2"] and z["y1"] <= cy_pct <= z["y2"]:
                        matched_id, matched_name = z["id"], z["name"]
                        break
                raw_dets.append(
                    {
                        "bbox": [bx1, by1, bx2, by2],
                        "conf": float(box.conf[0]),
                        "zone_id": matched_id,
                        "zone_name": matched_name,
                        "from_roi": False,
                    }
                )

        # 3. NMS deduplicate + reject static empty-nest background detections
        raw_dets.sort(key=lambda d: (1 if d["from_roi"] else 0, d["conf"]), reverse=True)
        kept: list[dict[str, Any]] = []
        active_boxes: list[list[float]] = []
        for det in raw_dets:
            if any(_iou(det["bbox"], k["bbox"]) > 0.45 for k in kept):
                continue
            bx1, by1, bx2, by2 = det["bbox"]
            bw, bh = bx2 - bx1, by2 - by1
            if bw < 24 or bh < 24:
                continue
            fg_frac, fg_p90, p90_thr = self._bbox_foreground_score(frame_gray, det["bbox"], w, h)
            if not force_scan and fg_frac < 0.04 and fg_p90 < p90_thr:
                log.debug(
                    "Skipping static background detection in %s (conf=%.2f, fg_frac=%.3f, p90=%.1f < %.1f)",
                    det["zone_name"], det["conf"], fg_frac, fg_p90, p90_thr,
                )
                continue
            # Extract tight padded crop for BioCLIP-2 + crisp 16:10 native-4K crop for UI cover
            pad = max(bw, bh) * 0.25
            px1 = max(0, int(bx1 - pad))
            py1 = max(0, int(by1 - pad))
            px2 = min(w, int(bx2 + pad))
            py2 = min(h, int(by2 + pad))
            crop_img = _lift_dark_crop(img.crop((px1, py1, px2, py2)))
            bird_tight = img.crop((max(0, int(bx1)), max(0, int(by1)), min(w, int(bx2)), min(h, int(by2))))
            det["crop_img"] = crop_img
            det["display_crop"] = _lift_dark_crop(make_display_crop(img, det["bbox"]))
            det["sharpness"] = _laplacian_sharpness(bird_tight)
            det["fg_frac"] = round(fg_frac, 3)
            det["bbox_pct"] = [
                round(bx1 / w * 100.0, 2),
                round(by1 / h * 100.0, 2),
                round(bx2 / w * 100.0, 2),
                round(by2 / h * 100.0, 2),
            ]
            kept.append(det)
            active_boxes.append(det["bbox"])

        self._update_bg(frame_gray, active_boxes, w, h)
        return kept

    def detect_in_zone(
        self,
        img: Image.Image,
        zone: dict[str, Any] | None,
        conf_thresh: float = 0.28,
    ) -> dict[str, Any] | None:
        """Fast single-zone native-4K pass used to mine the sharpest perched frame from a visit clip."""
        w, h = img.size
        if zone:
            zx1 = max(0, int((zone["x1"] / 100.0) * w))
            zy1 = max(0, int((zone["y1"] / 100.0) * h))
            zx2 = min(w, int((zone["x2"] / 100.0) * w))
            zy2 = min(h, int((zone["y2"] / 100.0) * h))
            pw, ph = int((zx2 - zx1) * 0.25), int((zy2 - zy1) * 0.25)
            cx1, cy1 = max(0, zx1 - pw), max(0, zy1 - ph)
            cx2, cy2 = min(w, zx2 + pw), min(h, zy2 + ph)
            crop = _lift_dark_crop(img.crop((cx1, cy1, cx2, cy2)))
            imgsz = 640
        else:
            cx1, cy1 = 0, 0
            crop = img
            imgsz = 1280

        res = self.model.predict(
            crop,
            classes=[COCO_BIRD_CLASS],
            conf=conf_thresh,
            imgsz=imgsz,
            device=self._device,
            verbose=False,
        )
        best: dict[str, Any] | None = None
        best_rank = -1.0
        for box in res[0].boxes:
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            gx1, gy1, gx2, gy2 = cx1 + bx1, cy1 + by1, cx1 + bx2, cy1 + by2
            bw, bh = gx2 - gx1, gy2 - gy1
            if bw < 24 or bh < 24:
                continue
            conf = float(box.conf[0])
            bird_tight = img.crop((max(0, int(gx1)), max(0, int(gy1)), min(w, int(gx2)), min(h, int(gy2))))
            sharp = _laplacian_sharpness(bird_tight)
            rank = conf * (0.5 + min(sharp, 1500.0) / 1500.0)
            if rank > best_rank:
                best_rank = rank
                pad = max(bw, bh) * 0.25
                px1, py1 = max(0, int(gx1 - pad)), max(0, int(gy1 - pad))
                px2, py2 = min(w, int(gx2 + pad)), min(h, int(gy2 + pad))
                best = {
                    "bbox": [gx1, gy1, gx2, gy2],
                    "conf": conf,
                    "zone_id": zone["id"] if zone else "",
                    "zone_name": zone["name"] if zone else "Porch",
                    "crop_img": _lift_dark_crop(img.crop((px1, py1, px2, py2))),
                    "display_crop": _lift_dark_crop(make_display_crop(img, [gx1, gy1, gx2, gy2])),
                    "sharpness": sharp,
                    "bbox_pct": [
                        round(gx1 / w * 100.0, 2),
                        round(gy1 / h * 100.0, 2),
                        round(gx2 / w * 100.0, 2),
                        round(gy2 / h * 100.0, 2),
                    ],
                }
        return best
