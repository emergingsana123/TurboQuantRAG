"""Lloyd-Max scalar quantizer codebooks for the Beta((d-1)/2, (d-1)/2) distribution.

After applying a random orthogonal rotation to a unit vector in R^d, each
coordinate is marginally distributed as the first coordinate of a uniform
random unit vector, which follows Beta((d-1)/2, (d-1)/2) scaled to [-1, 1].
For large d this converges to N(0, 1/d).

The Lloyd-Max algorithm finds the optimal scalar quantizer (centroids +
decision boundaries) that minimises MSE for a given distribution.
"""

import numpy as np
import torch
from scipy.stats import beta as beta_dist
from pathlib import Path
import pickle


class LloydMaxCodebook:
    """Precomputed Lloyd-Max codebook for a given (dim, bits) pair."""

    def __init__(self, dim: int, bits: int, n_iters: int = 200, n_samples: int = 2_000_000, seed: int = 42):
        self.dim = dim
        self.bits = bits
        self.n_levels = 2 ** bits
        self.n_iters = n_iters
        self.n_samples = n_samples
        self.seed = seed

        self.centroids: np.ndarray | None = None   # shape (n_levels,)
        self.boundaries: np.ndarray | None = None  # shape (n_levels - 1,)

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self) -> "LloydMaxCodebook":
        """Run Lloyd-Max iterations and populate centroids / boundaries."""
        rng = np.random.default_rng(self.seed)

        # The marginal distribution of each rotated coordinate on the unit
        # sphere in R^d is Beta((d-1)/2, (d-1)/2) mapped to [-1, 1].
        alpha = (self.dim - 1) / 2.0
        # sample from Beta, then linearly map [0,1] -> [-1,1]
        raw = rng.beta(alpha, alpha, size=self.n_samples).astype(np.float32)
        samples = 2.0 * raw - 1.0  # in [-1, 1]

        # initialise centroids uniformly spanning the sample range
        lo, hi = float(samples.min()), float(samples.max())
        centroids = np.linspace(lo, hi, self.n_levels, dtype=np.float32)

        for iteration in range(self.n_iters):
            # nearest-centroid assignment (Voronoi)
            boundaries = 0.5 * (centroids[:-1] + centroids[1:])
            codes = np.searchsorted(boundaries, samples).astype(np.int32)

            # update centroids to conditional means
            new_centroids = np.empty_like(centroids)
            for k in range(self.n_levels):
                mask = codes == k
                new_centroids[k] = samples[mask].mean() if mask.any() else centroids[k]

            delta = np.abs(new_centroids - centroids).max()
            centroids = new_centroids
            if delta < 1e-7:
                break

        self.centroids = centroids
        self.boundaries = 0.5 * (centroids[:-1] + centroids[1:])
        return self

    # ------------------------------------------------------------------
    # Encode / decode (NumPy)
    # ------------------------------------------------------------------

    def encode_numpy(self, coords: np.ndarray) -> np.ndarray:
        """Quantise coordinates to integer codes (vectorised).

        Args:
            coords: (..., d) float32 array.

        Returns:
            codes: (..., d) int32 array in [0, n_levels).
        """
        return np.searchsorted(self.boundaries, coords).astype(np.int32)

    def decode_numpy(self, codes: np.ndarray) -> np.ndarray:
        """Map integer codes to centroid values."""
        return self.centroids[codes]

    # ------------------------------------------------------------------
    # Encode / decode (Torch, GPU-friendly)
    # ------------------------------------------------------------------

    def to_torch(self, device: str | torch.device = "cpu"):
        """Return (centroids_t, boundaries_t) as torch tensors on device."""
        c = torch.from_numpy(self.centroids).to(device)
        b = torch.from_numpy(self.boundaries).to(device)
        return c, b

    @staticmethod
    def encode_torch(coords: torch.Tensor, boundaries: torch.Tensor) -> torch.Tensor:
        """Quantise a batch of coordinates using preloaded boundary tensor.

        Args:
            coords: (N, d) float32.
            boundaries: (n_levels - 1,) float32.

        Returns:
            codes: (N, d) int32.
        """
        return torch.bucketize(coords, boundaries)

    @staticmethod
    def decode_torch(codes: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
        """Map integer code tensor to centroid values."""
        return centroids[codes]

    # ------------------------------------------------------------------
    # Distortion metrics
    # ------------------------------------------------------------------

    def mse_distortion(self, n_eval: int = 100_000, seed: int = 1) -> float:
        """Expected normalised MSE: E[|x - x_hat|^2] / E[|x|^2] for scalar x."""
        rng = np.random.default_rng(seed)
        alpha = (self.dim - 1) / 2.0
        samples = 2.0 * rng.beta(alpha, alpha, size=n_eval).astype(np.float32) - 1.0
        codes = self.encode_numpy(samples)
        recon = self.decode_numpy(codes)
        mse = float(np.mean((samples - recon) ** 2))
        var = float(np.mean(samples ** 2))
        return mse / (var + 1e-12)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"centroids": self.centroids, "boundaries": self.boundaries,
                         "dim": self.dim, "bits": self.bits}, f)

    @classmethod
    def load(cls, path: str | Path) -> "LloydMaxCodebook":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(dim=data["dim"], bits=data["bits"])
        obj.centroids = data["centroids"]
        obj.boundaries = data["boundaries"]
        return obj


# ---------------------------------------------------------------------------
# Convenience factory with on-disk caching
# ---------------------------------------------------------------------------

def get_codebook(dim: int, bits: int, cache_dir: str = "./data/codebooks",
                 n_iters: int = 200, n_samples: int = 2_000_000, seed: int = 42) -> LloydMaxCodebook:
    """Return codebook for (dim, bits), building and caching if needed."""
    cache_path = Path(cache_dir) / f"codebook_d{dim}_b{bits}.pkl"
    if cache_path.exists():
        return LloydMaxCodebook.load(cache_path)
    cb = LloydMaxCodebook(dim=dim, bits=bits, n_iters=n_iters, n_samples=n_samples, seed=seed)
    cb.build()
    cb.save(cache_path)
    return cb
