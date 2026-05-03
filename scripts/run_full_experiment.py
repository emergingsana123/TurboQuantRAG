#!/usr/bin/env python3
"""Master experiment runner — runs all steps in sequence.

Steps:
  1. build_index   — embed MS-MARCO passages
  2. validate_distortion — compare distortion to paper's Figure 3
  3. run_retrieval — Recall@k, MRR@10 sweep
  4. run_qa        — EM, F1 sweep on NQ-open

Usage:
    python scripts/run_full_experiment.py --config configs/experiment.yaml

Add --steps to run a subset: --steps distortion retrieval
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SCRIPTS = {
    "build":      "scripts/build_index.py",
    "distortion": "scripts/validate_distortion.py",
    "retrieval":  "scripts/run_retrieval.py",
    "qa":         "scripts/run_qa.py",
}
DEFAULT_ORDER = ["build", "distortion", "retrieval", "qa"]


def run(script: str, config: str, extra: list[str]) -> None:
    cmd = [sys.executable, script, "--config", config] + extra
    logger.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        logger.error("Script failed: %s", script)
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--steps", nargs="+",
        choices=list(SCRIPTS.keys()),
        default=DEFAULT_ORDER,
        help="Which steps to run (default: all)",
    )
    parser.add_argument("--n-passages", type=int, default=None)
    parser.add_argument("--n-queries", type=int, default=None)
    parser.add_argument("--n-questions", type=int, default=None)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--bits", nargs="+", type=int, default=None)
    args = parser.parse_args()

    for step in args.steps:
        extra: list[str] = []
        if step == "build" and args.n_passages:
            extra += ["--n-passages", str(args.n_passages)]
        if step == "retrieval":
            if args.n_queries:
                extra += ["--n-queries", str(args.n_queries)]
            if args.methods:
                extra += ["--methods"] + args.methods
            if args.bits:
                extra += ["--bits"] + list(map(str, args.bits))
        if step == "qa":
            if args.n_questions:
                extra += ["--n-questions", str(args.n_questions)]
            if args.methods:
                extra += ["--methods"] + args.methods
            if args.bits:
                extra += ["--bits"] + list(map(str, args.bits))

        run(SCRIPTS[step], args.config, extra)
        logger.info("Step '%s' complete.", step)

    logger.info("All steps complete. Results in experiments/results/")
    logger.info("Open notebooks/analysis.ipynb to generate plots.")


if __name__ == "__main__":
    main()
