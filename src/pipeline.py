"""End-to-end RAG pipeline: retrieve → read → evaluate.

The pipeline is parameterised by a quantization method and bit-width so that
all experimental conditions can be run with the same code path.

Usage
-----
from src.pipeline import RAGPipeline

pipe = RAGPipeline.from_config("configs/experiment.yaml", method="turbo_mse", bits=3)
pipe.build_index(passage_texts, passage_ids)
results = pipe.evaluate(questions, reference_answers, relevant_ids)
# results: dict with Recall@k, MRR@10, EM, F1, memory_bytes, build_time_s, ...
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml

from .retrieval.embedder import Embedder
from .retrieval.index import RetrievalIndex, build_index
from .retrieval.metrics import compute_retrieval_metrics
from .qa.reader import FlanT5Reader
from .qa.metrics import compute_qa_metrics

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Full retrieve-then-read pipeline with pluggable quantization."""

    def __init__(
        self,
        method: str,
        bits: int,
        dim: int = 384,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        reader_model: str = "google/flan-t5-base",
        device: str = "cuda",
        top_k_retrieval: int = 10,
        top_k_for_reader: int = 5,
        max_input_length: int = 512,
        max_new_tokens: int = 50,
        faiss_m: int = 48,
        faiss_nbits: int = 8,
        rotation_seed: int = 42,
        codebook_cache_dir: str = "./data/codebooks",
        embedding_batch_size: int = 512,
        reader_batch_size: int = 32,
    ):
        self.method = method
        self.bits = bits
        self.device = device
        self.top_k_retrieval = top_k_retrieval
        self.top_k_for_reader = top_k_for_reader

        self.embedder = Embedder(model_name=embedding_model, device=device)
        self.index: RetrievalIndex = build_index(
            method=method, dim=dim, bits=bits,
            faiss_m=faiss_m, faiss_nbits=faiss_nbits,
            device=device, rotation_seed=rotation_seed,
            codebook_cache_dir=codebook_cache_dir,
        )
        self.reader = FlanT5Reader(
            model_name=reader_model, device=device,
            max_input_length=max_input_length, max_new_tokens=max_new_tokens,
        )

        self._passage_texts: list[str] | None = None
        self._passage_ids: list[str] | None = None
        self._id_to_text: dict[str, str] = {}

        self.embedding_batch_size = embedding_batch_size
        self.reader_batch_size = reader_batch_size

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def build_index(
        self,
        passage_texts: list[str],
        passage_ids: list[str] | None = None,
        precomputed_embeddings: np.ndarray | None = None,
    ) -> None:
        """Embed and index passages.

        If precomputed_embeddings is given, skip the embedding step.
        """
        self._passage_texts = passage_texts
        self._passage_ids = passage_ids or [str(i) for i in range(len(passage_texts))]
        self._id_to_text = dict(zip(self._passage_ids, passage_texts))

        if precomputed_embeddings is not None:
            embs = precomputed_embeddings
        else:
            logger.info("Embedding %d passages …", len(passage_texts))
            embs = self.embedder.encode(passage_texts, batch_size=self.embedding_batch_size)

        self.index.add(embs, passage_ids=self._passage_ids)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        queries: Sequence[str],
        k: int | None = None,
    ) -> tuple[np.ndarray, list[list[str]]]:
        """Embed queries and return top-k passage IDs.

        Returns:
            scores:      (Q, k) float32 distances
            passage_ids: Q × k lists of passage IDs
        """
        k = k or self.top_k_retrieval
        q_embs = self.embedder.encode(list(queries), batch_size=self.embedding_batch_size,
                                      show_progress=False)
        scores, ids = self.index.search(q_embs, k=k)
        return scores, ids

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------

    def answer(
        self,
        questions: Sequence[str],
        retrieved_ids: list[list[str]],
    ) -> list[str]:
        """Run the reader over top-k_for_reader retrieved passages per question."""
        passages_per_q: list[list[str]] = []
        for ids in retrieved_ids:
            texts = [self._id_to_text.get(pid, "") for pid in ids[: self.top_k_for_reader]]
            passages_per_q.append(texts)

        return self.reader.generate(
            list(questions), passages_per_q, batch_size=self.reader_batch_size
        )

    # ------------------------------------------------------------------
    # Full evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        questions: Sequence[str],
        reference_answers: list[list[str]],
        relevant_passage_ids: list[list[str]],
        ks: list[int] = None,
        mrr_k: int = 10,
    ) -> dict:
        """End-to-end evaluate: retrieval metrics + QA metrics + profiling.

        Args:
            questions:             Q question strings.
            reference_answers:     Q × |answers| reference answer lists.
            relevant_passage_ids:  Q × |relevant| relevant passage ID lists.
            ks:                    Recall cutoffs (default [1, 5, 10]).
            mrr_k:                 MRR cutoff (default 10).

        Returns:
            Dict with all metric values and profiling info.
        """
        if ks is None:
            ks = [1, 5, 10]

        logger.info("[%s b=%d] Retrieving for %d questions …",
                    self.method, self.bits, len(questions))
        t_retr = time.time()
        _, retrieved_ids = self.retrieve(questions, k=max(ks + [mrr_k]))
        retr_time = time.time() - t_retr

        logger.info("[%s b=%d] Running reader …", self.method, self.bits)
        t_read = time.time()
        predictions = self.answer(questions, retrieved_ids)
        read_time = time.time() - t_read

        retr_metrics = compute_retrieval_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_passage_ids,
            ks=ks, mrr_k=mrr_k,
        )
        qa_metrics = compute_qa_metrics(predictions, reference_answers)

        profile = self.index.profile()
        results = {
            "method": self.method,
            "bits": self.bits,
            **retr_metrics,
            **qa_metrics,
            "retrieval_time_s": retr_time,
            "reader_time_s": read_time,
            "query_latency_ms": retr_time / len(questions) * 1000,
            "memory_bytes": profile.memory_bytes,
            "compression_ratio": profile.compression_ratio,
            "build_time_s": profile.build_time_s,
        }
        return results

    # ------------------------------------------------------------------
    # Config constructor
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config_path: str, method: str, bits: int) -> "RAGPipeline":
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        return cls(
            method=method,
            bits=bits,
            dim=cfg["embedding"]["dim"],
            embedding_model=cfg["embedding"]["model_name"],
            reader_model=cfg["qa"]["reader_model"],
            device=cfg["embedding"]["device"],
            top_k_retrieval=max(cfg["retrieval"]["top_k"]),
            top_k_for_reader=cfg["qa"]["top_k_passages"],
            max_input_length=cfg["qa"]["max_input_length"],
            max_new_tokens=cfg["qa"]["max_new_tokens"],
            faiss_m=cfg["quantization"]["faiss_pq_m"],
            faiss_nbits=cfg["quantization"]["faiss_pq_nbits"],
            rotation_seed=cfg["quantization"]["rotation_seed"],
            codebook_cache_dir="./data/codebooks",
            embedding_batch_size=cfg["embedding"]["batch_size"],
            reader_batch_size=cfg["qa"]["batch_size"],
        )

    # ------------------------------------------------------------------
    # Results I/O
    # ------------------------------------------------------------------

    @staticmethod
    def save_results(results: dict | list[dict], path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Results saved to %s", path)

    @staticmethod
    def load_results(path: str | Path) -> list[dict]:
        with open(path) as f:
            return json.load(f)
