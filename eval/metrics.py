"""Retrieval and answer-quality metrics for the RAG evaluation harness."""

from __future__ import annotations

from typing import Any


def hit_at_k(retrieved_docs: list[str], gold_docs: list[str], k: int) -> float:
    """Return 1.0 if any gold doc appears in the top k retrieved docs, else 0.0."""
    if not gold_docs:
        return 0.0
    top_k = set(retrieved_docs[:k])
    return 1.0 if any(doc in top_k for doc in gold_docs) else 0.0


def all_docs_at_k(retrieved_docs: list[str], gold_docs: list[str], k: int) -> float:
    """Return 1.0 if every gold doc appears in the top k retrieved docs, else 0.0."""
    if not gold_docs:
        return 0.0
    top_k = set(retrieved_docs[:k])
    return 1.0 if all(doc in top_k for doc in gold_docs) else 0.0


def mrr(retrieved_docs: list[str], gold_docs: list[str], max_rank: int = 10) -> float:
    """Reciprocal rank of the first gold doc within top max_rank chunks (0.0 if none)."""
    if not gold_docs:
        return 0.0
    gold_set = set(gold_docs)
    for rank, doc in enumerate(retrieved_docs[:max_rank], start=1):
        if doc in gold_set:
            return 1.0 / rank
    return 0.0


def faithfulness_score(claims: list[dict[str, Any]]) -> float | None:
    """Fraction of claims marked supported=True, or None if there are no claims."""
    if not claims:
        return None
    supported = sum(1 for c in claims if bool(c.get("supported", False)))
    return supported / len(claims)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute run-level summary metrics from per-question evaluation rows."""
    answerable = [r for r in rows if r.get("type") != "unanswerable" and r.get("gold_docs")]
    multi = [r for r in rows if r.get("type") == "multi" and r.get("gold_docs")]
    unanswerable = [r for r in rows if r.get("type") == "unanswerable"]

    faith_vals = [
        float(r["faithfulness"])
        for r in answerable
        if not r.get("refused") and r.get("faithfulness") is not None
    ]

    return {
        "n_total": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "hit@1": _mean([float(r["hit@1"]) for r in answerable]),
        "hit@3": _mean([float(r["hit@3"]) for r in answerable]),
        "hit@5": _mean([float(r["hit@5"]) for r in answerable]),
        "all_docs@3": _mean([float(r["all_docs@3"]) for r in multi]),
        "all_docs@5": _mean([float(r["all_docs@5"]) for r in multi]),
        "mrr": _mean([float(r["mrr"]) for r in answerable]),
        "faithfulness": _mean(faith_vals),
        "refusal_accuracy": _mean([1.0 if r.get("refused") else 0.0 for r in unanswerable]),
        "false_refusal_rate": _mean([1.0 if r.get("refused") else 0.0 for r in answerable]),
        "judge_errors": sum(1 for r in rows if r.get("judge_error")),
        "llm_errors": sum(1 for r in rows if r.get("llm_error")),
    }
