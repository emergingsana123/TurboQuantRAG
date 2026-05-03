#!/usr/bin/env python3
"""Step 1 — embed MS-MARCO passages and save embeddings to disk.

Run once; all subsequent experiment scripts reuse the saved embeddings.

    python scripts/build_index.py --config configs/experiment.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.msmarco import load_msmarco_passages
from src.retrieval.embedder import Embedder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--n-passages", type=int, default=None,
                        help="Override n_passages from config")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    n = args.n_passages or cfg["data"]["msmarco_subset"]
    emb_path = Path(cfg["data"]["embeddings_path"])
    ids_path = Path(cfg["data"]["passage_ids_path"])

    if emb_path.exists() and ids_path.exists():
        logger.info("Embeddings already exist at %s — skipping.", emb_path)
        return

    # ------------------------------------------------------------------
    # Load passages
    # ------------------------------------------------------------------
    passages = load_msmarco_passages(
        n_passages=n, cache_dir=cfg["data"]["msmarco_cache_dir"]
    )
    texts = [p["passage"] for p in passages]
    ids = [p["id"] for p in passages]

    # ------------------------------------------------------------------
    # Embed
    # ------------------------------------------------------------------
    embedder = Embedder(
        model_name=cfg["embedding"]["model_name"],
        device=cfg["embedding"]["device"],
        normalize=True,
    )
    embs = embedder.encode(texts, batch_size=cfg["embedding"]["batch_size"])

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, embs)
    np.save(ids_path, np.array(ids))
    logger.info("Saved %d embeddings (shape %s) to %s", len(embs), embs.shape, emb_path)


if __name__ == "__main__":
    main()
