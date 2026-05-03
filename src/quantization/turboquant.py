"""TurboQuant: Online vector quantization with near-optimal distortion rate.

Implements:
  - TurboQuantMSE  (Algorithm 1): random rotation + Lloyd-Max scalar quantization.
    Minimises per-coordinate MSE, which is equivalent to minimising ||x - x_hat||^2.

  - TurboQuantIP   (Algorithm 2): two-stage QJL residual quantizer.
    Preserves inner products rather than L2 norm, giving better Recall@k when
    vectors are used for maximum-inner-product search (MIPS).

Reference: Zandieh et al., "TurboQuant: Online vector quantization with
near-optimal distortion rate", arXiv:2504.19874, 2025.

Design
------
Both classes share the same external API:
  encode(x)  -> (codes, aux)    where codes is int8/int16 and aux stores norms
  decode(codes, aux) -> x_hat
  score(query, codes, aux) -> (N,) inner-product estimates (asymmetric ADC)
  distortion(x) -> scalar MSE or IP distortion

Shapes
------
  x : (N, d) float32
  codes : (N, d) uint8 (bits ≤ 8) or int16
  aux   : dict with at least 'norms' key of shape (N,)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .codebooks import LloydMaxCodebook, get_codebook


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_orthogonal(d: int, seed: int = 42, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Return a random d×d orthogonal matrix via QR decomposition."""
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    A = torch.randn(d, d, generator=rng, device=device)
    Q, _ = torch.linalg.qr(A)
    return Q  # (d, d), Q @ Q.T == I


def _structured_rotation(d: int, seed: int = 42, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Randomised Walsh-Hadamard rotation: cheaper than full QR for large d.

    Returns the d×d matrix R = D H D H ... (two rounds suffice) where
    D is a random ±1 diagonal and H is the normalised Hadamard matrix.
    Rounded up to next power of 2 when d is not a power of 2.
    """
    # Pad d to next power of two
    d_pad = 2 ** math.ceil(math.log2(max(d, 1)))
    rng = torch.Generator()
    rng.manual_seed(seed)
    d_signs = torch.where(torch.rand(d_pad, generator=rng) > 0.5,
                          torch.ones(d_pad), -torch.ones(d_pad)).to(device)
    # We store only the sign vectors; actual application is done in encode/decode.
    return d_signs  # (d_pad,)


# ---------------------------------------------------------------------------
# Algorithm 1 — MSE-optimal
# ---------------------------------------------------------------------------

class TurboQuantMSE:
    """MSE-optimal TurboQuant (Algorithm 1).

    Steps:
      1. Normalise x to unit sphere; store ||x|| separately.
      2. Apply random orthogonal rotation R: y = x_hat @ R.T
      3. Scalar-quantise each coordinate of y using the Lloyd-Max codebook
         for Beta((d-1)/2, (d-1)/2), which is the marginal distribution of
         each coordinate of a uniformly random unit vector in R^d.
    """

    def __init__(
        self,
        dim: int,
        bits: int,
        rotation_seed: int = 42,
        codebook_cache_dir: str = "./data/codebooks",
        device: str = "cpu",
        lloyd_max_iters: int = 200,
        lloyd_max_n_samples: int = 2_000_000,
    ):
        self.dim = dim
        self.bits = bits
        self.device = torch.device(device)
        self.n_levels = 2 ** bits

        # Random orthogonal rotation matrix, stored on device
        self.R = _random_orthogonal(dim, seed=rotation_seed, device=self.device)  # (d, d)

        # Lloyd-Max codebook
        cb = get_codebook(dim, bits, cache_dir=codebook_cache_dir,
                          n_iters=lloyd_max_iters, n_samples=lloyd_max_n_samples,
                          seed=rotation_seed)
        self._centroids, self._boundaries = cb.to_torch(self.device)
        self._cb = cb

    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Encode a batch of vectors.

        Args:
            x: (N, d) float32.

        Returns:
            codes: (N, d) uint8 or int16.
            aux:   dict with key 'norms' of shape (N,).
        """
        x = x.to(self.device)
        norms = x.norm(dim=-1, keepdim=True)            # (N, 1)
        x_unit = x / (norms + 1e-12)                   # (N, d) unit sphere

        y = x_unit @ self.R.T                           # (N, d) rotated
        codes = torch.bucketize(y, self._boundaries)    # (N, d) in [0, n_levels)
        dtype = torch.uint8 if self.bits <= 8 else torch.int16
        return codes.to(dtype), {"norms": norms.squeeze(-1)}

    @torch.no_grad()
    def decode(self, codes: torch.Tensor, aux: dict) -> torch.Tensor:
        """Decode codes back to approximate vectors."""
        codes = codes.to(self.device).long()
        norms = aux["norms"].to(self.device).unsqueeze(-1)  # (N, 1)
        y_hat = self._centroids[codes]                      # (N, d)
        x_hat = y_hat @ self.R                              # (N, d) inverse rotation
        return x_hat * norms

    @torch.no_grad()
    def score(self, query: torch.Tensor, codes: torch.Tensor, aux: dict,
              batch_size: int = 4096) -> torch.Tensor:
        """Asymmetric distance computation: query · x_hat for each stored vector.

        Avoids decoding all vectors at once by computing in batches.

        Args:
            query: (d,) float32.
            codes: (N, d) uint8/int16.
            aux:   dict with 'norms' of shape (N,).

        Returns:
            scores: (N,) float32.
        """
        query = query.to(self.device)
        norms = aux["norms"].to(self.device)  # (N,)
        q_rot = query @ self.R.T              # (d,) rotated query

        # Precompute per-coordinate score contribution via lookup table
        # For each level k, contribution = centroids[k] * q_rot[j]
        # codes[i,j] -> centroids[codes[i,j]] -> * q_rot[j] -> sum over j
        N = codes.shape[0]
        scores = torch.zeros(N, device=self.device)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            c = codes[start:end].to(self.device).long()  # (B, d)
            y_hat = self._centroids[c]                   # (B, d)
            s = y_hat @ q_rot                            # (B,)
            scores[start:end] = s * norms[start:end]
        return scores

    # ------------------------------------------------------------------
    # Distortion measurement
    # ------------------------------------------------------------------

    @torch.no_grad()
    def mse_distortion(self, x: torch.Tensor) -> float:
        """Normalised MSE distortion: mean(||x - x_hat||^2) / mean(||x||^2)."""
        codes, aux = self.encode(x)
        x_hat = self.decode(codes, aux)
        mse = ((x - x_hat) ** 2).sum(dim=-1).mean().item()
        var = (x ** 2).sum(dim=-1).mean().item()
        return mse / (var + 1e-12)

    @torch.no_grad()
    def ip_distortion(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """IP distortion: mean((x·y - x_hat·y_hat)^2) / mean((x·y)^2)."""
        cx, ax = self.encode(x)
        cy, ay = self.encode(y)
        x_hat = self.decode(cx, ax)
        y_hat = self.decode(cy, ay)
        ip_true = (x * y).sum(dim=-1)
        ip_hat = (x_hat * y_hat).sum(dim=-1)
        num = ((ip_true - ip_hat) ** 2).mean().item()
        denom = (ip_true ** 2).mean().item()
        return num / (denom + 1e-12)

    def memory_bytes(self, n: int) -> int:
        """Estimated index memory in bytes for n vectors."""
        bytes_per_code = 1 if self.bits <= 8 else 2
        code_bytes = n * self.dim * bytes_per_code
        norm_bytes = n * 4  # float32
        rotation_bytes = self.dim * self.dim * 4
        return code_bytes + norm_bytes + rotation_bytes

    def compression_ratio(self) -> float:
        """Bits used vs fp32 (32 bits/coord)."""
        return 32.0 / self.bits


# ---------------------------------------------------------------------------
# Algorithm 2 — Inner-product-optimal (two-stage QJL residual quantizer)
# ---------------------------------------------------------------------------

class TurboQuantIP:
    """Inner-product-optimal TurboQuant (Algorithm 2).

    Two-stage quantizer:
      Stage 1  QJL (1-bit Quantized Johnson-Lindenstrauss):
               b1 = sign(W x)  ∈ {0,1}^m   where W ∈ R^{m×d} is random Gaussian.
               Gives an unbiased estimator of x·y via Hamming distance:
               E[x·y] ≈ ||x|| ||y|| cos(pi/2 * hamming(b1_x, b1_y) / m).

      Stage 2  Residual MSE quantization:
               Compute residual r = x_unit - W^T b1_scaled,
               then apply TurboQuantMSE on r with (bits - 1) bits per coord.

    The final inner-product estimate combines both stages.

    Reference: QJL — Zandieh, Daliri, Han, arXiv:2406.03482.
    """

    def __init__(
        self,
        dim: int,
        bits: int,
        qjl_proj_dim: int | None = None,
        rotation_seed: int = 42,
        codebook_cache_dir: str = "./data/codebooks",
        device: str = "cpu",
        lloyd_max_iters: int = 200,
        lloyd_max_n_samples: int = 2_000_000,
    ):
        self.dim = dim
        self.bits = bits
        self.device = torch.device(device)

        # QJL projection dimension (defaults to dim; can be tuned)
        self.m = qjl_proj_dim if qjl_proj_dim is not None else dim

        # Stage 1: random Gaussian projection matrix W ∈ R^{m × d}, rows normalised
        rng = torch.Generator()
        rng.manual_seed(rotation_seed)
        W = torch.randn(self.m, dim, generator=rng)
        W = F.normalize(W, dim=1) * math.sqrt(dim)   # preserve expected inner product scale
        self.W = W.to(self.device)                    # (m, d)

        # Stage 2: residual quantizer (bits - 1 bits, minimum 1)
        residual_bits = max(1, bits - 1)
        self._residual_quant = TurboQuantMSE(
            dim=dim,
            bits=residual_bits,
            rotation_seed=rotation_seed + 1,
            codebook_cache_dir=codebook_cache_dir,
            device=device,
            lloyd_max_iters=lloyd_max_iters,
            lloyd_max_n_samples=lloyd_max_n_samples,
        )
        self.residual_bits = residual_bits

    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Encode vectors using two-stage QJL + residual scheme.

        Returns:
            codes: (N, d) uint8/int16  — residual codes (Stage 2)
            aux:   dict with 'norms', 'qjl_bits' (N, m) bool tensor
        """
        x = x.to(self.device)
        norms = x.norm(dim=-1, keepdim=True)          # (N, 1)
        x_unit = x / (norms + 1e-12)                  # (N, d)

        # Stage 1 — QJL
        proj = x_unit @ self.W.T                      # (N, m)
        qjl_bits = (proj >= 0)                        # (N, m) bool

        # Reconstruction from Stage 1: W^T * sign(proj) / m
        signed = torch.where(qjl_bits, torch.ones_like(proj), -torch.ones_like(proj))
        x_stage1 = signed @ self.W / self.m           # (N, d) approximate direction

        # Stage 2 — residual in unit-sphere space
        residual = x_unit - x_stage1                  # (N, d)
        res_codes, res_aux = self._residual_quant.encode(residual * norms)

        return res_codes, {"norms": norms.squeeze(-1), "qjl_bits": qjl_bits, "res_aux": res_aux}

    @torch.no_grad()
    def decode(self, codes: torch.Tensor, aux: dict) -> torch.Tensor:
        """Decode: stage1 reconstruction + residual reconstruction."""
        norms = aux["norms"].to(self.device).unsqueeze(-1)   # (N, 1)
        qjl_bits = aux["qjl_bits"].to(self.device)           # (N, m)

        signed = torch.where(qjl_bits, torch.ones_like(qjl_bits, dtype=torch.float32),
                             -torch.ones_like(qjl_bits, dtype=torch.float32))
        x_stage1 = signed @ self.W / self.m                  # (N, d)

        residual_hat = self._residual_quant.decode(codes, aux["res_aux"])  # (N, d)
        # residual_hat is in original (unnormalised) space; convert back to unit sphere contribution
        residual_dir = residual_hat / (norms + 1e-12)         # (N, d)

        x_unit_hat = x_stage1 + residual_dir
        # re-normalise direction (optional, minor correction)
        x_unit_hat = F.normalize(x_unit_hat, dim=-1)
        return x_unit_hat * norms

    @torch.no_grad()
    def score(self, query: torch.Tensor, codes: torch.Tensor, aux: dict,
              batch_size: int = 4096) -> torch.Tensor:
        """Asymmetric inner-product estimation combining QJL + residual.

        Stage-1 estimate via Hamming distance on query's QJL bits vs stored bits.
        Stage-2 adds residual correction.
        """
        query = query.to(self.device)
        norms = aux["norms"].to(self.device)    # (N,)
        qjl_bits = aux["qjl_bits"].to(self.device)  # (N, m)

        q_norm = query.norm()
        q_unit = query / (q_norm + 1e-12)

        # Stage 1: QJL estimate
        q_proj = q_unit @ self.W.T             # (m,)
        q_bits = (q_proj >= 0)                 # (m,) bool

        # Hamming-based cosine: cos(theta) ≈ 1 - 2 * hamming / m
        hamming = (qjl_bits != q_bits.unsqueeze(0)).float().sum(dim=-1)  # (N,)
        cos_est = 1.0 - 2.0 * hamming / self.m

        # Stage 2: residual score
        res_scores = self._residual_quant.score(query, codes, aux["res_aux"],
                                                batch_size=batch_size)  # (N,)

        # Combined estimate (weighted sum, stage-1 in direction space)
        stage1_scores = cos_est * q_norm * norms
        total = stage1_scores + res_scores
        return total

    # ------------------------------------------------------------------

    @torch.no_grad()
    def mse_distortion(self, x: torch.Tensor) -> float:
        codes, aux = self.encode(x)
        x_hat = self.decode(codes, aux)
        mse = ((x - x_hat) ** 2).sum(dim=-1).mean().item()
        var = (x ** 2).sum(dim=-1).mean().item()
        return mse / (var + 1e-12)

    @torch.no_grad()
    def ip_distortion(self, x: torch.Tensor, y: torch.Tensor) -> float:
        cx, ax = self.encode(x)
        cy, ay = self.encode(y)
        x_hat = self.decode(cx, ax)
        y_hat = self.decode(cy, ay)
        ip_true = (x * y).sum(dim=-1)
        ip_hat = (x_hat * y_hat).sum(dim=-1)
        num = ((ip_true - ip_hat) ** 2).mean().item()
        denom = (ip_true ** 2).mean().item()
        return num / (denom + 1e-12)

    def memory_bytes(self, n: int) -> int:
        bytes_per_code = 1 if self.residual_bits <= 8 else 2
        code_bytes = n * self.dim * bytes_per_code
        norm_bytes = n * 4
        qjl_bytes = n * self.m // 8 + 1  # packed bits
        proj_bytes = self.m * self.dim * 4
        return code_bytes + norm_bytes + qjl_bytes + proj_bytes

    def compression_ratio(self) -> float:
        # 1 bit QJL + residual_bits per coordinate
        effective_bits = (self.m + self.dim * self.residual_bits) / self.dim
        return 32.0 / effective_bits
