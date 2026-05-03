#!/usr/bin/env python3
"""Step 3 — end-to-end QA sweep: EM and Token F1 on NQ-open with Flan-T5-base.

For each method × bits, retrieves top-k passages, runs Flan-T5-base, and
measures exact match and F1 against NQ-open reference answers.

    python scripts/run_qa.py --config configs/experiment.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.nq_open import load_nq_open
from src.data.msmarco import load_msmarco_passages
from src.retrieval.embedder import Embedder
from src.retrieval.index import build_index
from src.qa.reader import FlanT5Reader
from src.qa.metrics import compute_qa_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--n-questions", type=int, default=3_000)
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
    top_k_reader = cfg["qa"]["top_k_passages"]

    # ------------------------------------------------------------------
    # Load passage index
    # ------------------------------------------------------------------
    emb_path = Path(cfg["data"]["embeddings_path"])
    ids_path = Path(cfg["data"]["passage_ids_path"])
    if not emb_path.exists():
        logger.error("Run scripts/build_index.py first.")
        sys.exit(1)

    embs = np.load(emb_path).astype(np.float32)
    passage_ids = np.load(ids_path, allow_pickle=True).tolist()

    # Build passage ID → text lookup
    passages = load_msmarco_passages(
        n_passages=cfg["data"]["msmarco_subset"],
        cache_dir=cfg["data"]["msmarco_cache_dir"],
    )
    id_to_text = {p["id"]: p["passage"] for p in passages}

    # ------------------------------------------------------------------
    # Load NQ-open evaluation set
    # ------------------------------------------------------------------
    nq = load_nq_open(
        split="validation",
        n_examples=args.n_questions,
        cache_dir=cfg["data"]["nq_open_cache_dir"],
    )
    questions = [e["question"] for e in nq]
    references = [e["answers"] for e in nq]

    embedder = Embedder(model_name=cfg["embedding"]["model_name"], device=device)
    q_embs = embedder.encode(questions, batch_size=cfg["embedding"]["batch_size"])

    reader = FlanT5Reader(
        model_name=cfg["qa"]["reader_model"],
        device=device,
        max_input_length=cfg["qa"]["max_input_length"],
        max_new_tokens=cfg["qa"]["max_new_tokens"],
    )

    # ------------------------------------------------------------------
    # Sweep
    # ------------------------------------------------------------------
    all_results: list[dict] = []

    for method in args.methods:
        run_bits = [32] if method == "flat_fp32" else (
            [cfg["quantization"]["faiss_pq_nbits"]] if method == "faiss_pq" else bits_list
        )

        for bits in run_bits:
            logger.info("=== QA eval: %s bits=%d ===", method, bits)

            idx = build_index(
                method=method, dim=dim, bits=bits,
                faiss_m=cfg["quantization"]["faiss_pq_m"],
                faiss_nbits=cfg["quantization"]["faiss_pq_nbits"],
                device=device,
                rotation_seed=cfg["quantization"]["rotation_seed"],
                codebook_cache_dir="./data/codebooks",
            )
            idx.add(embs, passage_ids=passage_ids)

            _, retrieved_ids = idx.search(q_embs, k=top_k_reader)

            passages_per_q = [
                [id_to_text.get(pid, "") for pid in ids[:top_k_reader]]
                for ids in retrieved_ids
            ]
            predictions = reader.generate(questions, passages_per_q,
                                           batch_size=cfg["qa"]["batch_size"])

            qa_metrics = compute_qa_metrics(predictions, references)
            profile = idx.profile()
            row = {
                "method": method,
                "bits": bits,
                "n_questions": len(questions),
                "memory_bytes": profile.memory_bytes,
                "compression_ratio": profile.compression_ratio,
                **qa_metrics,
            }
            all_results.append(row)
            logger.info(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                    for k, v in row.items()}, indent=2))

    out_path = Path(cfg["output"]["results_dir"]) / "qa_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("QA results saved to %s", out_path)


if __name__ == "__main__":
    main()
