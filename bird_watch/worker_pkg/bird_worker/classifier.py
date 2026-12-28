"""Stage 2: BioCLIP-2 Zero-Shot Bird Species Classifier constrained to local checklist."""

from __future__ import annotations

import logging
from typing import Any

import open_clip
import torch
import torch.nn.functional as F
from PIL import Image

log = logging.getLogger("bird_watch.classifier")

MODEL_ID = "hf-hub:imageomics/bioclip-2"


class BioCLIPClassifier:
    """Zero-shot BioCLIP-2 classifier with cached multi-prompt species text embeddings."""

    def __init__(self) -> None:
        log.info("Loading BioCLIP-2 (%s)...", MODEL_ID)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL_ID)
        self.tokenizer = open_clip.get_tokenizer(MODEL_ID)
        self.model.eval()
        self._device = "cpu"
        self._species: list[dict[str, Any]] = []
        self._species_key: str = ""
        self._text_feats: torch.Tensor | None = None

    def to(self, device: str) -> None:
        if device == self._device:
            return
        try:
            self.model.to(device)
            if self._text_feats is not None:
                self._text_feats = self._text_feats.to(device)
            self._device = device
        except Exception as exc:
            log.warning("BioCLIP-2 move to %s failed: %s", device, exc)
            self.model.to("cpu")
            if self._text_feats is not None:
                self._text_feats = self._text_feats.to("cpu")
            self._device = "cpu"

    def release_gpu(self) -> None:
        self.to("cpu")

    def update_species(self, species: list[dict[str, Any]]) -> None:
        key = "|".join(f"{s.get('common_name','')}:{s.get('scientific_name','')}" for s in species)
        if key == self._species_key and self._text_feats is not None:
            return
        self._species = species
        self._species_key = key
        if not species:
            self._text_feats = None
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
        self._text_feats = torch.cat(feats_list, dim=0)

    def classify_crop(self, crop_img: Image.Image) -> list[dict[str, Any]]:
        """Return full probability distribution sorted descending (top-5 returned)."""
        if self._text_feats is None or not self._species:
            return [{"common_name": "Unknown Bird", "scientific_name": "", "score": 1.0}]

        inp = self.preprocess(crop_img.convert("RGB")).unsqueeze(0).to(self._device)
        with torch.no_grad():
            if self._device.startswith("cuda"):
                with torch.amp.autocast("cuda"):
                    img_f = self.model.encode_image(inp)
            else:
                img_f = self.model.encode_image(inp)
            img_f = F.normalize(img_f.float(), dim=-1)
            logits = 100.0 * (img_f @ self._text_feats.T)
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
        return scored[:5]
