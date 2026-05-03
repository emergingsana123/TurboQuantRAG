"""FAISS ProductQuantizer wrapper that follows the same encode/decode/score API
as TurboQuantMSE and TurboQuantIP, so experiments can swap methods cleanly."""

from __future__ import annotations

import numpy as np
import torch

try:
    import faiss
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False


class FaissPQ:
    """Product Quantizer index backed by FAISS.

    For fair comparison, each subspace uses the same number of bits as the
    TurboQuant runs.  FAISS-PQ with M=48, nbits=8 gives 48 bytes per vector
    for d=384, whereas TurboQuant at b bits uses b*384/8 bytes.

    Args:
        dim:    Embedding dimension (must be divisible by m).
        m:      Number of PQ subspaces (sub-vector count).
        nbits:  Bits per subspace centroid (8 → 256 centroids/subspace).
        use_gpu: Use FAISS GPU index when available.
    """

    def __init__(self, dim: int, m: int = 48, nbits: int = 8, use_gpu: bool = True):
        if not _FAISS_AVAILABLE:
            raise ImportError("faiss is required: pip install faiss-cpu")

        self.dim = dim
        self.m = m
        self.nbits = nbits
        _n_gpu = getattr(faiss, "get_num_gpus", lambda: 0)()
        self.use_gpu = use_gpu and _n_gpu > 0

        self.index = faiss.IndexPQ(dim, m, nbits, faiss.METRIC_INNER_PRODUCT)
        if self.use_gpu:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)

        self._trained = False
        self._norms: np.ndarray | None = None  # (N,) float32

    # ------------------------------------------------------------------

    def train(self, x: np.ndarray | torch.Tensor) -> None:
        """Train PQ codebooks on a representative sample."""
        x_np = self._to_numpy(x)
        self.index.train(x_np)
        self._trained = True

    def encode(self, x: np.ndarray | torch.Tensor) -> tuple[np.ndarray, dict]:
        """Add vectors to index and return their codes.

        Unlike TurboQuant, FAISS-PQ internalises the index; we expose codes
        through reconstructing them via sa_encode for compatibility.
        """
        if not self._trained:
            raise RuntimeError("Call .train() before .encode()")

        x_np = self._to_numpy(x)

        # Store norms for approximate scoring
        norms = np.linalg.norm(x_np, axis=1)
        if self._norms is None:
            self._norms = norms
        else:
            self._norms = np.concatenate([self._norms, norms], axis=0)

        # FAISS ProductQuantizer encode
        codes = self.index.sa_encode(x_np)  # (N, m * nbits/8) bytes

        return codes, {"norms": norms}

    def decode(self, codes: np.ndarray, aux: dict) -> np.ndarray:
        """Reconstruct approximate vectors from codes."""
        if not _FAISS_AVAILABLE:
            raise RuntimeError("FAISS not available")
        return self.index.sa_decode(codes)  # (N, d) float32

    def add(self, x: np.ndarray | torch.Tensor) -> None:
        """Add vectors to the FAISS index for search."""
        if not self._trained:
            raise RuntimeError("Call .train() first")
        x_np = self._to_numpy(x)
        norms = np.linalg.norm(x_np, axis=1)
        self._norms = norms if self._norms is None else np.concatenate([self._norms, norms])
        self.index.add(x_np)

    def search(self, queries: np.ndarray | torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Search for k nearest neighbours.

        Returns:
            distances: (Q, k) float32
            indices:   (Q, k) int64
        """
        q_np = self._to_numpy(queries)
        D, I = self.index.search(q_np, k)
        return D, I

    def score(self, query: np.ndarray | torch.Tensor, codes: np.ndarray, aux: dict) -> np.ndarray:
        """Approximate inner products via decode + dot product."""
        x_hat = self.decode(codes, aux)
        q_np = self._to_numpy(query).ravel()
        return x_hat @ q_np

    # ------------------------------------------------------------------

    def mse_distortion(self, x: np.ndarray | torch.Tensor) -> float:
        x_np = self._to_numpy(x)
        if not self._trained:
            self.train(x_np)
        codes, aux = self.encode(x_np)
        x_hat = self.decode(codes, aux)
        mse = float(((x_np - x_hat) ** 2).sum(axis=1).mean())
        var = float((x_np ** 2).sum(axis=1).mean())
        return mse / (var + 1e-12)

    def memory_bytes(self, n: int) -> int:
        bytes_per_vec = self.m * self.nbits // 8
        return n * bytes_per_vec

    def compression_ratio(self) -> float:
        # Effective bits per coordinate
        bits_per_coord = (self.m * self.nbits) / self.dim
        return 32.0 / bits_per_coord

    # ------------------------------------------------------------------

    @staticmethod
    def _to_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return np.ascontiguousarray(x, dtype=np.float32)


# ---------------------------------------------------------------------------
# Flat FP32 oracle (FAISS IndexFlatIP)
# ---------------------------------------------------------------------------

class FlatFP32Index:
    """Exact inner-product search over uncompressed float32 embeddings (oracle)."""

    def __init__(self, dim: int, use_gpu: bool = True):
        if not _FAISS_AVAILABLE:
            raise ImportError("faiss is required")
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        _n_gpu = getattr(faiss, "get_num_gpus", lambda: 0)()
        if use_gpu and _n_gpu > 0:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)

    def add(self, x: np.ndarray | torch.Tensor) -> None:
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        self.index.add(np.ascontiguousarray(x, dtype=np.float32))

    def search(self, queries: np.ndarray | torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(queries, torch.Tensor):
            queries = queries.detach().cpu().numpy()
        q = np.ascontiguousarray(queries, dtype=np.float32)
        return self.index.search(q, k)

    def memory_bytes(self, n: int) -> int:
        return n * self.dim * 4  # float32

    def compression_ratio(self) -> float:
        return 1.0
