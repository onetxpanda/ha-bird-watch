"""Stage 1: Native-4K Nest ROI + Masked Full-Frame YOLO Bird Detector with Motion Gate."""

from __future__ import annotations

import logging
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

    def _has_motion(self, img: Image.Image, zones: list[dict[str, Any]]) -> bool:
        """Fast 320x180 motion check inside active areas (ignoring exclude zones)."""
        thumb = np.asarray(img.resize((320, 180)).convert("L"), dtype=np.int16)
        if self._prev_thumb is None or self._prev_thumb.shape != thumb.shape:
            self._prev_thumb = thumb
            return True
        diff = np.abs(thumb - self._prev_thumb)
        self._prev_thumb = thumb
        # Mask out exclude zones
        for z in zones:
            if z.get("kind") == "exclude" and z.get("enabled", True):
                x1, y1 = int(z["x1"] * 3.2), int(z["y1"] * 1.8)
                x2, y2 = int(z["x2"] * 3.2), int(z["y2"] * 1.8)
                diff[y1:y2, x1:x2] = 0
        # Trigger if any nest ROI has local pixel change OR global porch has motion
        for z in zones:
            if z.get("kind") == "nest" and z.get("enabled", True):
                x1, y1 = max(0, int(z["x1"] * 3.2)), max(0, int(z["y1"] * 1.8))
                x2, y2 = min(320, int(z["x2"] * 3.2)), min(180, int(z["y2"] * 1.8))
                roi_d = diff[y1:y2, x1:x2]
                if roi_d.size > 0 and float(np.mean(roi_d > 14)) > 0.015:
                    return True
        return float(np.mean(diff > 16)) > 0.004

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

    def _bbox_foreground_score(self, frame_gray: np.ndarray, bbox: list[float], w: int, h: int) -> tuple[float, float]:
        """Return (changed_pixel_fraction, p90_abs_diff) inside bbox vs static background model."""
        if self._bg_frame is None or self._bg_frames_seen < 3:
            return 1.0, 255.0
        bh_g, bw_g = frame_gray.shape
        gx1 = max(0, int((bbox[0] / max(1, w)) * bw_g))
        gy1 = max(0, int((bbox[1] / max(1, h)) * bh_g))
        gx2 = min(bw_g, max(gx1 + 2, int((bbox[2] / max(1, w)) * bw_g)))
        gy2 = min(bh_g, max(gy1 + 2, int((bbox[3] / max(1, h)) * bh_g)))
        patch = np.abs(frame_gray[gy1:gy2, gx1:gx2] - self._bg_frame[gy1:gy2, gx1:gx2])
        if patch.size == 0:
            return 0.0, 0.0
        return float(np.mean(patch > 16.0)), float(np.percentile(patch, 90))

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
        if not force_scan and (now - self._last_full_scan) < 60.0:
            if not self._has_motion(img, zones):
                self._update_bg(frame_gray, [], w, h)
                return []
        self._last_full_scan = now

        raw_dets: list[dict[str, Any]] = []

        # 1. Native-resolution Nest ROI crops (zero 4K downscaling loss for small nesting birds!)
        nest_zones = [z for z in zones if z.get("kind") == "nest" and z.get("enabled", True)]
        for z in nest_zones:
            zx1 = max(0, int((z["x1"] / 100.0) * w))
            zy1 = max(0, int((z["y1"] / 100.0) * h))
            zx2 = min(w, int((z["x2"] / 100.0) * w))
            zy2 = min(h, int((z["y2"] / 100.0) * h))
            if zx2 - zx1 < 40 or zy2 - zy1 < 40:
                continue
            # Pad crop 18% around nest zone so birds perched on the rim are fully inside
            pw = int((zx2 - zx1) * 0.18)
            ph = int((zy2 - zy1) * 0.18)
            cx1, cy1 = max(0, zx1 - pw), max(0, zy1 - ph)
            cx2, cy2 = min(w, zx2 + pw), min(h, zy2 + ph)
            crop = img.crop((cx1, cy1, cx2, cy2))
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

        # 2. Masked full-frame pass (catches birds on brick pillars / porch outside nest boxes)
        exclude_zones = [z for z in zones if z.get("kind") == "exclude" and z.get("enabled", True)]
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
        res_full = self.model.predict(
            full_in,
            classes=[COCO_BIRD_CLASS],
            conf=conf_thresh,
            imgsz=1280,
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
            fg_frac, fg_p90 = self._bbox_foreground_score(frame_gray, det["bbox"], w, h)
            if not force_scan and fg_frac < 0.04 and fg_p90 < 20.0:
                log.debug(
                    "Skipping static background detection in %s (conf=%.2f, fg_frac=%.3f, p90=%.1f)",
                    det["zone_name"], det["conf"], fg_frac, fg_p90,
                )
                continue
            # Extract padded native-resolution square-ish crop for BioCLIP-2
            pad = max(bw, bh) * 0.25
            px1 = max(0, int(bx1 - pad))
            py1 = max(0, int(by1 - pad))
            px2 = min(w, int(bx2 + pad))
            py2 = min(h, int(by2 + pad))
            crop_img = img.crop((px1, py1, px2, py2))
            det["crop_img"] = crop_img
            det["sharpness"] = _laplacian_sharpness(crop_img)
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
