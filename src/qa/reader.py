"""Flan-T5-base reader for open-domain QA.

Given a question and a list of retrieved passage texts, the reader concatenates
them into a prompt and generates an answer using Flan-T5-base.

Prompt format (matching the paper's setup):
    question: {question} context: {passage1} {passage2} ...

Usage
-----
reader = FlanT5Reader(device="cuda")
answers = reader.generate(questions, passages_per_query, batch_size=32)
"""

from __future__ import annotations

import logging
from typing import Sequence

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

logger = logging.getLogger(__name__)

MODEL_NAME = "google/flan-t5-base"


class FlanT5Reader:
    """Seq2seq QA reader backed by Flan-T5-base."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str = "cuda",
        max_input_length: int = 512,
        max_new_tokens: int = 50,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens

        logger.info("Loading reader: %s", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, torch_dtype=torch.float16 if "cuda" in str(self.device) else torch.float32
        ).to(self.device)
        self.model.eval()
        logger.info("Reader loaded on %s", self.device)

    # ------------------------------------------------------------------

    def _format_prompt(self, question: str, passages: list[str]) -> str:
        ctx = " ".join(p.strip() for p in passages)
        return f"question: {question} context: {ctx}"

    @torch.no_grad()
    def generate(
        self,
        questions: Sequence[str],
        passages_per_query: Sequence[list[str]],
        batch_size: int = 32,
    ) -> list[str]:
        """Generate answers for a list of (question, passages) pairs.

        Args:
            questions:          Q questions.
            passages_per_query: Q lists of retrieved passage texts.
            batch_size:         Tokenisation + generation batch size.

        Returns:
            Q generated answer strings.
        """
        assert len(questions) == len(passages_per_query)
        prompts = [self._format_prompt(q, ps) for q, ps in zip(questions, passages_per_query)]
        answers: list[str] = []

        for start in range(0, len(prompts), batch_size):
            batch = prompts[start: start + batch_size]
            enc = self.tokenizer(
                batch,
                max_length=self.max_input_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                num_beams=4,
                early_stopping=True,
            )
            decoded = self.tokenizer.batch_decode(out, skip_special_tokens=True)
            answers.extend(decoded)

        return answers

    @torch.no_grad()
    def generate_single(self, question: str, passages: list[str]) -> str:
        """Convenience wrapper for a single example."""
        return self.generate([question], [passages])[0]
