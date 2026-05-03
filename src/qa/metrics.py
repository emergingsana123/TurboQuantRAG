"""QA evaluation metrics: Exact Match (EM) and Token-level F1.

Implementations follow the original SQuAD / NQ evaluation scripts:
  - Normalise: lowercase, remove punctuation and articles, collapse whitespace.
  - EM: 1 if normalised prediction equals any normalised reference.
  - F1: token-level precision-recall F1 against the best-matching reference.

Usage
-----
from src.qa.metrics import compute_qa_metrics

results = compute_qa_metrics(predictions=["Barack Obama"], references=[["Obama", "Barack Obama"]])
# results == {"EM": 1.0, "F1": 1.0}
"""

from __future__ import annotations

import re
import string
from collections import Counter


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def _normalise(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = ARTICLES_RE.sub(" ", text)
    text = " ".join(text.split())
    return text


# ---------------------------------------------------------------------------
# Single-example metrics
# ---------------------------------------------------------------------------

def exact_match(prediction: str, references: list[str]) -> float:
    """1.0 if normalised prediction matches any normalised reference."""
    pred_norm = _normalise(prediction)
    return float(any(pred_norm == _normalise(ref) for ref in references))


def token_f1(prediction: str, references: list[str]) -> float:
    """Max token-level F1 over all references."""
    pred_tokens = _normalise(prediction).split()

    best = 0.0
    for ref in references:
        ref_tokens = _normalise(ref).split()
        common = Counter(pred_tokens) & Counter(ref_tokens)
        n_common = sum(common.values())
        if n_common == 0:
            continue
        precision = n_common / len(pred_tokens) if pred_tokens else 0.0
        recall = n_common / len(ref_tokens) if ref_tokens else 0.0
        f1 = 2 * precision * recall / (precision + recall)
        best = max(best, f1)
    return best


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

def compute_qa_metrics(
    predictions: list[str],
    references: list[list[str]],
) -> dict[str, float]:
    """Aggregate EM and F1 over a list of predictions vs. reference sets.

    Args:
        predictions: Q predicted answer strings.
        references:  Q lists of acceptable reference answer strings.

    Returns:
        {"EM": float, "F1": float}
    """
    assert len(predictions) == len(references)
    em_sum = 0.0
    f1_sum = 0.0
    for pred, refs in zip(predictions, references):
        em_sum += exact_match(pred, refs)
        f1_sum += token_f1(pred, refs)
    n = len(predictions)
    return {"EM": em_sum / n, "F1": f1_sum / n}
