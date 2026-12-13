"""
agent/visual_embedder.py — BioMedCLIP visual embedding for skin lesion images.

Uses Microsoft's BiomedCLIP model trained on 15M biomedical image-text pairs
from PubMed to produce a 512-dim visual fingerprint for each uploaded image.

On return visits the fingerprint is used for one thing: to warn when the old and
new photos look too different to compare (for example a different body area).
It does NOT measure whether the skin improved; the vision LLM judges that by
looking at both photos.
"""

import base64
import io
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# BioMedCLIP model identifier on HuggingFace / OpenCLIP hub
_BIOMEDCLIP_MODEL  = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
_BIOMEDCLIP_DIM    = 512   # output embedding dimension

# Below this cosine similarity, two photos may not show the same thing.
# Provisional: in a small informal check, pairs of facial skin photos scored 0.74
# or more, and unrelated images 0.44 or less. Re-tune it on real follow-up photos.
MIN_COMPARABLE_SIMILARITY = 0.55


class VisualEmbedder:
    """
    Wraps BioMedCLIP to generate 512-dim visual fingerprints for skin images.
    Constructor never raises — sets _ready=False and logs a warning on failure.
    """

    def __init__(self):
        self._model     = None
        self._preprocess = None
        self._ready     = False
        self._load()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _load(self):
        try:
            import open_clip
            import torch

            logger.info("Loading BioMedCLIP visual embedder…")
            model, _, preprocess = open_clip.create_model_and_transforms(
                _BIOMEDCLIP_MODEL
            )
            model.eval()

            self._model      = model
            self._preprocess = preprocess
            self._torch      = torch
            self._ready      = True
            logger.info("BioMedCLIP ready (dim=%d).", _BIOMEDCLIP_DIM)

        except Exception as e:
            logger.error(
                "BioMedCLIP failed to load (%s). "
                "Visual similarity comparison will be skipped.",
                e,
            )

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def dim(self) -> int:
        return _BIOMEDCLIP_DIM

    def embed_image(self, image_data_uri: Optional[str]) -> Optional[list[float]]:
        """
        Convert a base64 image data URI into a 512-dim visual fingerprint.

        Returns:
            list of 512 floats (L2-normalised), or None if unavailable.
        """
        if not self._ready or not image_data_uri:
            return None

        try:
            from PIL import Image

            b64 = (
                image_data_uri.split(",", 1)[1]
                if "," in image_data_uri
                else image_data_uri
            )
            image = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

            tensor = self._preprocess(image).unsqueeze(0)  # (1, C, H, W)

            with self._torch.no_grad():
                features = self._model.encode_image(tensor)
                # L2-normalise so cosine similarity = dot product
                features = features / features.norm(dim=-1, keepdim=True)

            return features[0].cpu().tolist()

        except Exception as e:
            logger.warning("Visual embedding failed: %s", e)
            return None

    # ── Similarity & interpretation ───────────────────────────────────────────

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """Dot product of two L2-normalised vectors = cosine similarity."""
        return float(sum(a * b for a, b in zip(vec_a, vec_b)))

    @staticmethod
    def looks_comparable(similarity: float) -> bool:
        """False if the two photos are probably not of the same area."""
        return similarity >= MIN_COMPARABLE_SIMILARITY
