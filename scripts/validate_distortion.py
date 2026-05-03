#!/usr/bin/env python3
"""Validate TurboQuant distortion against Figure 3 of the paper.

Computes MSE distortion and IP distortion for all methods × bit-widths on a
random subset of the MS-MARCO embeddings.  Prints a table and saves results.

    python scripts/validate_distortion.py --config configs/experiment.yaml --n-eval 10000
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.quantization.turboquant import TurboQuantMSE, TurboQuantIP
from src.retrieval.metrics import compute_distortion_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--n-eval", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    emb_path = Path(cfg["data"]["embeddings_path"])
    if not emb_path.exists():
        logger.error("Embeddings not found at %s. Run scripts/build_index.py first.", emb_path)
        sys.exit(1)

    embs = np.load(emb_path)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(embs), size=min(args.n_eval, len(embs)), replace=False)
    x = torch.from_numpy(embs[idx]).float()

    device = cfg["embedding"]["device"]
    dim = cfg["embedding"]["dim"]
    bits_list = cfg["quantization"]["bit_widths"]

    results = []
    header = f"{'Method':<15} {'bits':>4} {'MSE_norm':>10} {'IP_distortion':>14}"
    print(header)
    print("-" * len(header))

    for bits in bits_list:
        for Method, cls in [("turbo_mse", TurboQuantMSE), ("turbo_ip", TurboQuantIP)]:
            quant = cls(
                dim=dim, bits=bits, device=device,
                codebook_cache_dir="./data/codebooks",
                rotation_seed=cfg["quantization"]["rotation_seed"],
            )
            codes, aux = quant.encode(x.to(device))
            x_hat = quant.decode(codes, aux).cpu().numpy()
            x_np = x.numpy()
            dm = compute_distortion_metrics(x_np, x_hat)
            row = {"method": Method, "bits": bits, **dm}
            results.append(row)
            print(f"{Method:<15} {bits:>4} {dm['MSE_norm']:>10.4f} {dm['IP_distortion']:>14.4f}")

    out_path = Path(cfg["output"]["results_dir"]) / "distortion_validation.json"
    import json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Distortion results saved to %s", out_path)


if __name__ == "__main__":
    main()
