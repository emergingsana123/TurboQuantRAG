"""Unified RetrievalIndex abstraction for all quantization methods.

Wraps TurboQuantMSE, TurboQuantIP, FaissPQ, and FlatFP32Index under a common
interface so experiment scripts can iterate over methods without branching.

Usage
-----
index = build_index("turbo_mse", dim=384, bits=3, device="cuda")
index.add(embeddings)        # (N, 384) np.ndarray
D, I = index.search(queries, k=10)   # returns distances and passage ids
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from ..quantization.turboquant import TurboQuantMSE, TurboQuantIP
from ..quantization.faiss_pq import FaissPQ, FlatFP32Index

logger = logging.getLogger(__name__)

MethodName = Literal["flat_fp32", "turbo_mse", "turbo_ip", "faiss_pq"]


# ---------------------------------------------------------------------------
# Timing / profiling helper
# ---------------------------------------------------------------------------

@dataclass
class IndexProfile:
    method: str
    bits: int
    n_vectors: int
    build_time_s: float = 0.0
    query_latency_ms: float = 0.0   # per query, single-threaded
    memory_bytes: int = 0
    compression_ratio: float = 1.0


# ---------------------------------------------------------------------------
# Unified index
# ---------------------------------------------------------------------------

class RetrievalIndex:
    """Wraps any quantization backend and exposes add/search/profile."""

    def __init__(
        self,
        method: MethodName,
        dim: int,
        bits: int = 4,
        faiss_m: int = 48,
        faiss_nbits: int = 8,
        device: str = "cuda",
        rotation_seed: int = 42,
        codebook_cache_dir: str = "./data/codebooks",
    ):
        self.method = method
        self.dim = dim
        self.bits = bits
        self.device = device

        self._backend = _build_backend(
            method=method, dim=dim, bits=bits,
            faiss_m=faiss_m, faiss_nbits=faiss_nbits,
            device=device, rotation_seed=rotation_seed,
            codebook_cache_dir=codebook_cache_dir,
        )

        # Storage for TurboQuant codes (not needed for FAISS which has internal storage)
        self._codes: torch.Tensor | None = None
        self._aux: dict | None = None
        self._passage_ids: list[str] | None = None
        self._n_vectors: int = 0
        self._build_time: float = 0.0

    # ------------------------------------------------------------------

    def add(self, embeddings: np.ndarray, passage_ids: list[str] | None = None,
            train_ratio: float = 0.1) -> None:
        """Index embeddings (np.float32 array, shape N×d)."""
        t0 = time.time()

        if self.method == "flat_fp32":
            self._backend.add(embeddings)

        elif self.method in ("turbo_mse", "turbo_ip"):
            x = torch.from_numpy(embeddings).to(self.device)
            codes, aux = self._backend.encode(x)
            self._codes = codes.cpu()
            self._aux = {k: v.cpu() if isinstance(v, torch.Tensor) else v
                         for k, v in aux.items()}

        elif self.method == "faiss_pq":
            # Train on a random subset, then add all
            n_train = max(int(len(embeddings) * train_ratio), self._backend.m * 256)
            idx = np.random.choice(len(embeddings), size=min(n_train, len(embeddings)),
                                   replace=False)
            self._backend.train(embeddings[idx])
            self._backend.add(embeddings)

        self._passage_ids = passage_ids or [str(i) for i in range(len(embeddings))]
        self._n_vectors = len(embeddings)
        self._build_time = time.time() - t0
        logger.info("[%s b=%d] indexed %d vectors in %.1fs",
                    self.method, self.bits, self._n_vectors, self._build_time)

    def search(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, list[list[str]]]:
        """Return (distances (Q,k), passage_id_lists Q×k)."""
        if self.method == "flat_fp32":
            D, I = self._backend.search(queries, k)
            ids = [[self._passage_ids[i] for i in row] for row in I]
            return D, ids

        elif self.method == "faiss_pq":
            D, I = self._backend.search(queries, k)
            ids = [[self._passage_ids[i] if i >= 0 else "" for i in row] for row in I]
            return D, ids

        else:
            # TurboQuant: linear scan with asymmetric distance computation
            return self._turbo_linear_scan(queries, k)

    def _turbo_linear_scan(self, queries: np.ndarray, k: int,
                           query_batch: int = 256) -> tuple[np.ndarray, list[list[str]]]:
        """Batched asymmetric distance computation for all queries at once.

        Decodes all stored vectors once (N×d on GPU), then scores against query
        batches via matmul — orders of magnitude faster than one query at a time.
        """
        dev = torch.device(self.device)
        codes = self._codes.to(dev).long()       # (N, d)
        norms = self._aux["norms"].to(dev)        # (N,)

        if isinstance(self._backend, __import__("src.quantization.turboquant",
                                                  fromlist=["TurboQuantMSE"]).TurboQuantMSE):
            # Decode all vectors in rotated space: x_rot = centroids[codes], shape (N, d)
            x_rot = self._backend._centroids[codes]          # (N, d)
            R = self._backend.R                              # (d, d)

            Q = len(queries)
            all_D = np.zeros((Q, k), dtype=np.float32)
            all_I = [[] for _ in range(Q)]

            for start in range(0, Q, query_batch):
                q_batch = torch.from_numpy(queries[start:start + query_batch]).to(dev)  # (B, d)
                q_rot = q_batch @ R.T                        # (B, d)
                # (N, d) @ (d, B) -> (N, B), then scale by norms
                s = (x_rot @ q_rot.T) * norms.unsqueeze(-1)  # (N, B)
                top_s, top_i = torch.topk(s, k=min(k, s.shape[0]), dim=0)  # (k, B)
                for bi in range(q_rot.shape[0]):
                    qi = start + bi
                    all_D[qi] = top_s[:, bi].cpu().numpy()
                    all_I[qi] = [self._passage_ids[i] for i in top_i[:, bi].cpu().tolist()]

            return all_D, all_I

        else:
            # TurboQuantIP: fall back to per-query scoring (QJL hamming needs its own batching)
            return self._turbo_ip_scan(queries, k, query_batch)

    def _turbo_ip_scan(self, queries: np.ndarray, k: int,
                       query_batch: int = 128) -> tuple[np.ndarray, list[list[str]]]:
        """Batched scoring for TurboQuantIP.

        Hamming distance computed via signed-float matmul (no 3-D expansion):
            agreements = qjl_signed @ q_signed.T   shape (N, B)
            hamming    = (m - agreements) / 2
        """
        dev = torch.device(self.device)
        codes = self._codes.to(dev).long()
        norms = self._aux["norms"].to(dev)                    # (N,)
        # Convert stored bool bits to ±1 floats once
        qjl_signed = (self._aux["qjl_bits"].to(dev).float() * 2 - 1)  # (N, m)
        res_aux = {k2: v.to(dev) if isinstance(v, torch.Tensor) else v
                   for k2, v in self._aux["res_aux"].items()}

        backend = self._backend
        W = backend.W                                         # (m, d)
        m = backend.m
        centroids_res = backend._residual_quant._centroids
        R_res = backend._residual_quant.R

        # Decode residuals once: (N, d) in rotated space
        x_res_rot = centroids_res[codes]
        res_norms = res_aux["norms"].unsqueeze(-1)            # (N, 1)

        Q = len(queries)
        all_D = np.zeros((Q, k), dtype=np.float32)
        all_I = [[] for _ in range(Q)]

        for start in range(0, Q, query_batch):
            q_batch = torch.from_numpy(queries[start:start + query_batch]).to(dev)  # (B, d)
            q_norms_vec = q_batch.norm(dim=-1)                # (B,)
            q_unit = q_batch / (q_norms_vec.unsqueeze(-1) + 1e-12)

            # Stage 1: matmul-Hamming (N, m) @ (m, B) -> (N, B)
            q_signed = (q_unit @ W.T >= 0).float() * 2 - 1   # (B, m)
            agreements = qjl_signed @ q_signed.T              # (N, B)
            cos_est = (agreements / m)                        # (N, B) ≈ cos(theta)
            stage1 = cos_est * (q_norms_vec.unsqueeze(0) * norms.unsqueeze(-1))  # (N, B)

            # Stage 2: residual matmul (N, d) @ (d, B) -> (N, B)
            q_rot_res = q_batch @ R_res.T                     # (B, d)
            stage2 = (x_res_rot @ q_rot_res.T) * res_norms   # (N, B)

            s = stage1 + stage2                               # (N, B)
            top_s, top_i = torch.topk(s, k=min(k, s.shape[0]), dim=0)
            for bi in range(q_batch.shape[0]):
                qi = start + bi
                all_D[qi] = top_s[:, bi].cpu().numpy()
                all_I[qi] = [self._passage_ids[i] for i in top_i[:, bi].cpu().tolist()]

        return all_D, all_I

    # ------------------------------------------------------------------

    def profile(self) -> IndexProfile:
        cr = getattr(self._backend, "compression_ratio", lambda: 1.0)()
        mem = getattr(self._backend, "memory_bytes", lambda n: 0)(self._n_vectors)
        return IndexProfile(
            method=self.method,
            bits=self.bits,
            n_vectors=self._n_vectors,
            build_time_s=self._build_time,
            memory_bytes=mem,
            compression_ratio=cr,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def _build_backend(
    method: MethodName,
    dim: int,
    bits: int,
    faiss_m: int,
    faiss_nbits: int,
    device: str,
    rotation_seed: int,
    codebook_cache_dir: str,
):
    if method == "flat_fp32":
        return FlatFP32Index(dim=dim, use_gpu=(device != "cpu"))

    if method == "turbo_mse":
        return TurboQuantMSE(
            dim=dim, bits=bits, rotation_seed=rotation_seed,
            codebook_cache_dir=codebook_cache_dir, device=device,
        )

    if method == "turbo_ip":
        return TurboQuantIP(
            dim=dim, bits=bits, rotation_seed=rotation_seed,
            codebook_cache_dir=codebook_cache_dir, device=device,
        )

    if method == "faiss_pq":
        return FaissPQ(dim=dim, m=faiss_m, nbits=faiss_nbits,
                       use_gpu=(device != "cpu"))

    raise ValueError(f"Unknown method: {method}")


def build_index(
    method: MethodName,
    dim: int = 384,
    bits: int = 4,
    faiss_m: int = 48,
    faiss_nbits: int = 8,
    device: str = "cuda",
    rotation_seed: int = 42,
    codebook_cache_dir: str = "./data/codebooks",
) -> RetrievalIndex:
    return RetrievalIndex(
        method=method, dim=dim, bits=bits,
        faiss_m=faiss_m, faiss_nbits=faiss_nbits,
        device=device, rotation_seed=rotation_seed,
        codebook_cache_dir=codebook_cache_dir,
    )
