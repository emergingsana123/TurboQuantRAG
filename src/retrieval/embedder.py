"""Dense embedder using all-MiniLM-L6-v2 (dim=384) via sentence-transformers.

Usage
-----
embedder = Embedder(device="cuda")
embeddings = embedder.encode(texts, batch_size=512, show_progress=True)
# embeddings: (N, 384) float32 numpy array
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    """Wraps sentence-transformers for batched L2-normalised embeddings."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str = "cuda",
        normalize: bool = True,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("pip install sentence-transformers>=2.3.0")

        self.device = device
        self.normalize = normalize
        logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name, device=device)
        self.dim: int = self.model.get_sentence_embedding_dimension()
        logger.info("Embedding dim: %d, device: %s", self.dim, device)

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 512,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Encode a list of strings to float32 embeddings.

        Returns:
            (N, dim) float32 numpy array, L2-normalised if self.normalize.
        """
        t0 = time.time()
        embs = self.model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        ).astype(np.float32)
        elapsed = time.time() - t0
        logger.info("Encoded %d texts in %.1fs (%.0f/s)", len(texts), elapsed,
                    len(texts) / elapsed)
        return embs

    def encode_torch(
        self,
        texts: Sequence[str],
        batch_size: int = 512,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """Same as encode() but returns a (N, dim) float32 torch.Tensor."""
        arr = self.encode(texts, batch_size=batch_size, show_progress=show_progress)
        return torch.from_numpy(arr)

    # ------------------------------------------------------------------
    # Disk I/O
    # ------------------------------------------------------------------

    @staticmethod
    def save(embs: np.ndarray, path: str | Path, norms: np.ndarray | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embs)
        if norms is not None:
            np.save(path.with_suffix(".norms.npy"), norms)

    @staticmethod
    def load(path: str | Path) -> np.ndarray:
        return np.load(path).astype(np.float32)
