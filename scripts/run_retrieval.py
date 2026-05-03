#!/usr/bin/env python3
"""Step 2 — retrieval sweep: Recall@{1,5,10} and MRR@10 across all methods × bits.

Requires pre-built embeddings (scripts/build_index.py).

    python scripts/run_retrieval.py --config configs/experiment.yaml
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.msmarco import load_msmarco_qa_pairs
from src.retrieval.embedder import Embedder
from src.retrieval.index import build_index
from src.retrieval.metrics import compute_retrieval_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--n-queries", type=int, default=5_000,
                        help="Number of MS-MARCO validation queries to evaluate")
    parser.add_argument("--methods", nargs="+",
                        default=["flat_fp32", "turbo_mse", "turbo_ip", "faiss_pq"],
                        choices=["flat_fp32", "turbo_mse", "turbo_ip", "faiss_pq"])
    parser.add_argument("--bits", nargs="+", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    bits_list = args.bits or cfg["quantization"]["bit_widths"]
    dim = cfg["embedding"]["dim"]
    device = cfg["embedding"]["device"]
    ks = cfg["retrieval"]["top_k"]
    mrr_k = cfg["retrieval"]["mrr_cutoff"]

    # ------------------------------------------------------------------
    # Load pre-built embeddings
    # ------------------------------------------------------------------
    emb_path = Path(cfg["data"]["embeddings_path"])
    ids_path = Path(cfg["data"]["passage_ids_path"])
    if not emb_path.exists():
        logger.error("Run scripts/build_index.py first.")
        sys.exit(1)

    embs = np.load(emb_path).astype(np.float32)
    passage_ids = np.load(ids_path, allow_pickle=True).tolist()
    logger.info("Loaded %d passage embeddings", len(embs))

    # ------------------------------------------------------------------
    # Load validation queries
    # ------------------------------------------------------------------
    qa_pairs = load_msmarco_qa_pairs(
        n_pairs=args.n_queries,
        cache_dir=cfg["data"]["msmarco_cache_dir"],
        split="validation",
    )
    queries = [p["query"] for p in qa_pairs]
    relevant_ids = [
        [pid for pid, sel in zip(p["passage_ids"], p["is_selected"]) if sel]
        for p in qa_pairs
    ]
    # Filter out queries with no relevant passages
    valid = [(q, r) for q, r in zip(queries, relevant_ids) if r]
    queries, relevant_ids = zip(*valid) if valid else ([], [])
    logger.info("Using %d queries with at least one relevant passage", len(queries))

    embedder = Embedder(
        model_name=cfg["embedding"]["model_name"], device=device
    )
    q_embs = embedder.encode(list(queries), batch_size=cfg["embedding"]["batch_size"])

    # ------------------------------------------------------------------
    # Sweep
    # ------------------------------------------------------------------
    all_results: list[dict] = []

    for method in args.methods:
        if method == "flat_fp32":
            run_bits = [32]  # bit-width is irrelevant for oracle
        elif method == "faiss_pq":
            run_bits = [cfg["quantization"]["faiss_pq_nbits"]]
        else:
            run_bits = bits_list

        for bits in run_bits:
            logger.info("=== %s  bits=%d ===", method, bits)
            idx = build_index(
                method=method if method != "flat_fp32" else "flat_fp32",
                dim=dim, bits=bits,
                faiss_m=cfg["quantization"]["faiss_pq_m"],
                faiss_nbits=cfg["quantization"]["faiss_pq_nbits"],
                device=device,
                rotation_seed=cfg["quantization"]["rotation_seed"],
                codebook_cache_dir="./data/codebooks",
            )
            idx.add(embs, passage_ids=passage_ids)

            t0 = time.time()
            _, retrieved_ids = idx.search(q_embs, k=max(ks + [mrr_k]))
            query_time = time.time() - t0

            metrics = compute_retrieval_metrics(
                retrieved_ids=list(retrieved_ids),
                relevant_ids=list(relevant_ids),
                ks=ks, mrr_k=mrr_k,
            )
            profile = idx.profile()
            row = {
                "method": method,
                "bits": bits,
                "n_queries": len(queries),
                "query_time_s": query_time,
                "query_latency_ms": query_time / len(queries) * 1000,
                "build_time_s": profile.build_time_s,
                "memory_bytes": profile.memory_bytes,
                "compression_ratio": profile.compression_ratio,
                **metrics,
            }
            all_results.append(row)
            logger.info(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                    for k, v in row.items()}, indent=2))

    out_path = Path(cfg["output"]["results_dir"]) / "retrieval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Retrieval results saved to %s", out_path)


if __name__ == "__main__":
    main()
