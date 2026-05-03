"""Retrieval evaluation metrics: Recall@k and MRR@k.

All functions operate on lists of retrieved passage IDs vs. ground-truth
relevant passage IDs.

Usage
-----
from src.retrieval.metrics import compute_retrieval_metrics

results = compute_retrieval_metrics(
    retrieved_ids=retrieved,        # list[list[str]]  Q × k
    relevant_ids=relevant,          # list[list[str]]  Q × (variable)
    ks=[1, 5, 10],
    mrr_k=10,
)
# results["Recall@5"] == 0.73, results["MRR@10"] == 0.61, ...
"""

from __future__ import annotations

import numpy as np


def recall_at_k(
    retrieved: list[str],
    relevant: list[str],
    k: int,
) -> float:
    """Binary relevance Recall@k for a single query.

    Returns 1.0 if any of the top-k retrieved IDs appears in relevant, else 0.
    """
    return float(any(r in relevant for r in retrieved[:k]))


def mrr_at_k(
    retrieved: list[str],
    relevant: list[str],
    k: int,
) -> float:
    """Reciprocal rank of the first relevant result within top-k."""
    for rank, r in enumerate(retrieved[:k], start=1):
        if r in relevant:
            return 1.0 / rank
    return 0.0


def average_precision(
    retrieved: list[str],
    relevant: list[str],
    k: int,
) -> float:
    """Mean average precision at k for a single query."""
    relevant_set = set(relevant)
    hits = 0
    score = 0.0
    for rank, r in enumerate(retrieved[:k], start=1):
        if r in relevant_set:
            hits += 1
            score += hits / rank
    if not relevant_set:
        return 0.0
    return score / min(len(relevant_set), k)


def compute_retrieval_metrics(
    retrieved_ids: list[list[str]],
    relevant_ids: list[list[str]],
    ks: list[int] = None,
    mrr_k: int = 10,
) -> dict[str, float]:
    """Aggregate retrieval metrics over all queries.

    Args:
        retrieved_ids: Q × retrieved_k lists of passage IDs.
        relevant_ids:  Q × variable lists of relevant passage IDs.
        ks:            List of cutoffs for Recall@k (default [1, 5, 10]).
        mrr_k:         Cutoff for MRR.

    Returns:
        Dict mapping metric name → float value.
    """
    if ks is None:
        ks = [1, 5, 10]

    Q = len(retrieved_ids)
    assert len(relevant_ids) == Q, "retrieved and relevant must have same length"

    recall_sums = {k: 0.0 for k in ks}
    mrr_sum = 0.0

    for retrieved, relevant in zip(retrieved_ids, relevant_ids):
        rel_set = set(relevant)
        for k in ks:
            recall_sums[k] += recall_at_k(retrieved, rel_set, k)
        mrr_sum += mrr_at_k(retrieved, rel_set, mrr_k)

    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"Recall@{k}"] = recall_sums[k] / Q
    metrics[f"MRR@{mrr_k}"] = mrr_sum / Q
    return metrics


def compute_distortion_metrics(
    x: "np.ndarray",          # (N, d) original embeddings
    x_hat: "np.ndarray",      # (N, d) reconstructed
) -> dict[str, float]:
    """MSE and inner-product distortion between x and x_hat.

    IP distortion is computed on random pairs (no cross product over N^2 pairs).
    """
    mse = float(((x - x_hat) ** 2).sum(axis=1).mean())
    norm_sq = float((x ** 2).sum(axis=1).mean())
    mse_norm = mse / (norm_sq + 1e-12)

    # IP distortion on random pairs
    idx = np.random.default_rng(0).permutation(len(x))
    x_a, x_b = x[idx[:len(x)//2]], x[idx[len(x)//2: len(x)//2 * 2]]
    xh_a = x_hat[idx[:len(x)//2]]
    xh_b = x_hat[idx[len(x)//2: len(x)//2 * 2]]
    ip_true = (x_a * x_b).sum(axis=1)
    ip_hat = (xh_a * xh_b).sum(axis=1)
    ip_distortion = float(((ip_true - ip_hat) ** 2).mean() / ((ip_true ** 2).mean() + 1e-12))

    return {"MSE": mse, "MSE_norm": mse_norm, "IP_distortion": ip_distortion}
