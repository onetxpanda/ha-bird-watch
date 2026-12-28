"""Stage 2: BioCLIP-2 Zero-Shot + Few-Shot Visual Prototype Bird Species Classifier."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import open_clip
import torch
import torch.nn.functional as F
from PIL import Image

log = logging.getLogger("bird_watch.classifier")

MODEL_ID = "hf-hub:imageomics/bioclip-2"


def _norm_key(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


class BioCLIPClassifier:
    """BioCLIP-2 classifier combining multi-prompt text embeddings with few-shot porch visual prototypes."""

    def __init__(self, proto_cache_dir: Path | None = None) -> None:
        log.info("Loading BioCLIP-2 (%s)...", MODEL_ID)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL_ID)
        self.tokenizer = open_clip.get_tokenizer(MODEL_ID)
        self.model.eval()
        self._device = "cpu"
        self._species: list[dict[str, Any]] = []
        self._species_key: str = ""
        self._base_text_feats: torch.Tensor | None = None
        self._blended_feats: torch.Tensor | None = None
        self._fp_feats: torch.Tensor | None = None
        self._proto_samples: list[dict[str, Any]] = []
        self._fp_samples: list[dict[str, Any]] = []
        self._proto_cache_dir = proto_cache_dir
        if self._proto_cache_dir:
            self._proto_cache_dir.mkdir(parents=True, exist_ok=True)
        # In-memory cache of encoded crop embeddings by crop_name (CPU float32 tensor [D])
        self._crop_embed_cache: dict[str, torch.Tensor] = {}
        self.prototype_species_count = 0
        self.prototype_crops_count = 0
        self.fp_crops_count = 0

    def to(self, device: str) -> None:
        if device == self._device:
            return
        try:
            self.model.to(device)
            if self._base_text_feats is not None:
                self._base_text_feats = self._base_text_feats.to(device)
            if self._blended_feats is not None:
                self._blended_feats = self._blended_feats.to(device)
            if self._fp_feats is not None:
                self._fp_feats = self._fp_feats.to(device)
            self._device = device
        except Exception as exc:
            log.warning("BioCLIP-2 move to %s failed: %s", device, exc)
            self.model.to("cpu")
            if self._base_text_feats is not None:
                self._base_text_feats = self._base_text_feats.to("cpu")
            if self._blended_feats is not None:
                self._blended_feats = self._blended_feats.to("cpu")
            if self._fp_feats is not None:
                self._fp_feats = self._fp_feats.to("cpu")
            self._device = "cpu"

    def release_gpu(self) -> None:
        self.to("cpu")

    def _encode_image_cpu(self, img: Image.Image) -> torch.Tensor:
        inp = self.preprocess(img.convert("RGB")).unsqueeze(0).to(self._device)
        with torch.no_grad():
            if self._device.startswith("cuda"):
                with torch.amp.autocast("cuda"):
                    feat = self.model.encode_image(inp)
            else:
                feat = self.model.encode_image(inp)
            feat = F.normalize(feat.float(), dim=-1)[0].detach().cpu()
        return feat

    def update_species(self, species: list[dict[str, Any]]) -> None:
        key = "|".join(f"{s.get('common_name','')}:{s.get('scientific_name','')}" for s in species)
        if key == self._species_key and self._base_text_feats is not None:
            return
        self._species = species
        self._species_key = key
        if not species:
            self._base_text_feats = None
            self._blended_feats = None
            return

        log.info("Encoding BioCLIP-2 text embeddings for %d local species on %s", len(species), self._device)
        feats_list: list[torch.Tensor] = []
        with torch.no_grad():
            for sp in species:
                common = (sp.get("common_name") or "").strip()
                sci = (sp.get("scientific_name") or "").strip()
                prompts = [f"a photo of a {common}, a wild bird"]
                if sci:
                    prompts.append(f"a photo of a {common} ({sci}), a bird")
                    prompts.append(f"a photo of {sci}")
                toks = self.tokenizer(prompts).to(self._device)
                tf = self.model.encode_text(toks)
                tf = F.normalize(tf.float(), dim=-1)
                mean_tf = F.normalize(tf.mean(dim=0, keepdim=True), dim=-1)
                feats_list.append(mean_tf)
        self._base_text_feats = torch.cat(feats_list, dim=0)
        self._rebuild_blended_feats()

    def update_prototypes(
        self,
        samples: list[dict[str, Any]],
        fetch_crop: Callable[[str], bytes | None],
        fp_samples: list[dict[str, Any]] | None = None,
    ) -> None:
        """Download uncached verified + false-positive crops, encode them, and rebuild prototypes."""
        self._proto_samples = samples
        self._fp_samples = fp_samples or []
        all_entries = list(self._proto_samples) + list(self._fp_samples)
        active_names = {s["crop_name"] for s in all_entries if s.get("crop_name")}
        for stale in list(self._crop_embed_cache.keys()):
            if stale not in active_names:
                self._crop_embed_cache.pop(stale, None)

        for s in all_entries:
            cname = s.get("crop_name") or ""
            if not cname or cname in self._crop_embed_cache:
                continue
            local_p = (self._proto_cache_dir / cname) if self._proto_cache_dir else None
            img_bytes: bytes | None = None
            if local_p and local_p.is_file():
                img_bytes = local_p.read_bytes()
            else:
                img_bytes = fetch_crop(cname)
                if img_bytes and local_p:
                    try:
                        local_p.write_bytes(img_bytes)
                    except OSError:
                        pass
            if not img_bytes:
                continue
            try:
                import io
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                self._crop_embed_cache[cname] = self._encode_image_cpu(img)
            except Exception as exc:
                log.warning("Failed to encode prototype crop %s: %s", cname, exc)

        fp_embs = [
            self._crop_embed_cache[s["crop_name"]]
            for s in self._fp_samples
            if s.get("crop_name") in self._crop_embed_cache
        ]
        if fp_embs:
            self._fp_feats = torch.stack(fp_embs, dim=0).to(self._device)
            self.fp_crops_count = len(fp_embs)
            log.info("Loaded %d visual false-positive rejection prototypes", self.fp_crops_count)
        else:
            self._fp_feats = None
            self.fp_crops_count = 0

        self._rebuild_blended_feats()

    def _rebuild_blended_feats(self) -> None:
        if self._base_text_feats is None or not self._species:
            self._blended_feats = None
            self.prototype_species_count = 0
            self.prototype_crops_count = 0
            return

        by_sp: dict[str, list[torch.Tensor]] = {}
        for s in self._proto_samples:
            cname = s.get("crop_name") or ""
            emb = self._crop_embed_cache.get(cname)
            if emb is None:
                continue
            k = _norm_key(s.get("common_name") or "")
            if k:
                by_sp.setdefault(k, []).append(emb)

        base_cpu = self._base_text_feats.detach().cpu()
        rows: list[torch.Tensor] = []
        sp_used = 0
        crops_used = 0
        for idx, sp in enumerate(self._species):
            t_vec = base_cpu[idx]
            k = _norm_key(sp.get("common_name") or "")
            embs = by_sp.get(k)
            if embs:
                n = len(embs)
                sp_used += 1
                crops_used += n
                p_vec = F.normalize(torch.stack(embs, dim=0).mean(dim=0), dim=-1)
                # Smoothly ramp visual prototype weight from 25% (1 crop) up to 55% (5+ crops)
                alpha = min(0.55, 0.25 + 0.08 * (n - 1))
                blended = F.normalize((1.0 - alpha) * t_vec + alpha * p_vec, dim=-1)
                rows.append(blended)
            else:
                rows.append(t_vec)

        self._blended_feats = torch.stack(rows, dim=0).to(self._device)
        self.prototype_species_count = sp_used
        self.prototype_crops_count = crops_used
        if sp_used:
            log.info(
                "Updated BioCLIP-2 few-shot visual prototypes: %d species (%d confirmed crops)",
                sp_used,
                crops_used,
            )

    def classify_crop(self, crop_img: Image.Image) -> tuple[list[dict[str, Any]], float]:
        """Return (top-5 species probabilities, max_fp_visual_similarity)."""
        feats = self._blended_feats if self._blended_feats is not None else self._base_text_feats
        if feats is None or not self._species:
            return [{"common_name": "Unknown Bird", "scientific_name": "", "score": 1.0}], 0.0

        inp = self.preprocess(crop_img.convert("RGB")).unsqueeze(0).to(self._device)
        with torch.no_grad():
            if self._device.startswith("cuda"):
                with torch.amp.autocast("cuda"):
                    img_f = self.model.encode_image(inp)
            else:
                img_f = self.model.encode_image(inp)
            img_f = F.normalize(img_f.float(), dim=-1)
            fp_sim = 0.0
            if self._fp_feats is not None and self._fp_feats.shape[0] > 0:
                fp_sim = float((img_f @ self._fp_feats.T).max().item())
            logits = 100.0 * (img_f @ feats.T)
            probs = logits.softmax(dim=-1)[0].detach().cpu().tolist()

        scored = [
            {
                "common_name": self._species[i]["common_name"],
                "scientific_name": self._species[i].get("scientific_name") or "",
                "score": round(float(probs[i]), 4),
            }
            for i in range(len(self._species))
        ]
        scored.sort(key=lambda x: -x["score"])
        return scored[:5], round(fp_sim, 4)
