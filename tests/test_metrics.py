"""Unit tests for RAG evaluation metrics, chunking, judge parsing, and dataset integrity."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from eval.judge import parse_claims_json, strip_code_fences
from eval.metrics import (
    aggregate_metrics,
    all_docs_at_k,
    faithfulness_score,
    hit_at_k,
    mrr,
)
from eval.run_eval import check_min_scores
from src.generate import is_refusal
from src.ingest import chunk

ROOT = Path(__file__).resolve().parent.parent


def test_hit_at_k():
    retrieved = ["a.md", "b.md", "c.md", "d.md"]
    assert hit_at_k(retrieved, ["b.md"], k=1) == 0.0
    assert hit_at_k(retrieved, ["b.md"], k=2) == 1.0
    assert hit_at_k(retrieved, ["z.md"], k=4) == 0.0
    assert hit_at_k(retrieved, [], k=3) == 0.0


def test_all_docs_at_k():
    retrieved = ["a.md", "b.md", "c.md", "d.md"]
    assert all_docs_at_k(retrieved, ["a.md", "c.md"], k=2) == 0.0
    assert all_docs_at_k(retrieved, ["a.md", "c.md"], k=3) == 1.0
    assert all_docs_at_k(retrieved, [], k=3) == 0.0


def test_mrr():
    retrieved = ["x.md", "y.md", "b.md", "a.md"]
    assert mrr(retrieved, ["x.md"]) == pytest.approx(1.0)
    assert mrr(retrieved, ["b.md"]) == pytest.approx(1 / 3)
    assert mrr(retrieved, ["z.md"]) == pytest.approx(0.0)
    assert mrr(["x.md"] * 10 + ["gold.md"], ["gold.md"], max_rank=10) == 0.0


def test_faithfulness_score():
    assert faithfulness_score([]) is None
    claims = [
        {"claim": "c1", "supported": True},
        {"claim": "c2", "supported": False},
        {"claim": "c3", "supported": True},
        {"claim": "c4", "supported": True},
    ]
    assert faithfulness_score(claims) == pytest.approx(0.75)


def test_chunk_overlap_whitespace():
    text = "# Heading\n" + " ".join(f"w{i}" for i in range(10))
    pieces = chunk(text, size=5, overlap=2, tokenizer=None)
    assert len(pieces) >= 3
    first_words = pieces[0].split()
    second_words = pieces[1].split()
    assert first_words[-2:] == second_words[:2]


def test_is_refusal():
    assert is_refusal("I don't know based on these documents.")
    assert is_refusal("  i don't know based on these documents! ")
    assert not is_refusal("Use CORSMiddleware [cors.md].")


def test_judge_json_fences():
    raw = '```json\n[{"claim": "FastAPI supports CORS.", "supported": true}]\n```'
    assert strip_code_fences(raw).startswith("[")
    claims = parse_claims_json(raw)
    assert claims == [{"claim": "FastAPI supports CORS.", "supported": True}]


def test_check_min_scores():
    metrics = {"hit@3": 0.9, "faithfulness": 0.85, "refusal_accuracy": None}
    failures = check_min_scores(
        metrics,
        {"hit@3": 0.85, "faithfulness": 0.90, "refusal_accuracy": 0.80},
    )
    assert len(failures) == 2
    assert any("faithfulness" in f for f in failures)
    assert any("refusal_accuracy" in f for f in failures)


def test_aggregate_metrics():
    rows = [
        {
            "type": "single",
            "gold_docs": ["a.md"],
            "refused": False,
            "hit@1": 1.0,
            "hit@3": 1.0,
            "hit@5": 1.0,
            "all_docs@3": 1.0,
            "all_docs@5": 1.0,
            "mrr": 1.0,
            "faithfulness": 1.0,
            "judge_error": False,
            "llm_error": False,
        },
        {
            "type": "unanswerable",
            "gold_docs": [],
            "refused": True,
            "hit@1": None,
            "hit@3": None,
            "hit@5": None,
            "all_docs@3": None,
            "all_docs@5": None,
            "mrr": None,
            "faithfulness": None,
            "judge_error": False,
            "llm_error": False,
        },
    ]
    summary = aggregate_metrics(rows)
    assert summary["hit@3"] == pytest.approx(1.0)
    assert summary["faithfulness"] == pytest.approx(1.0)
    assert summary["refusal_accuracy"] == pytest.approx(1.0)
    assert summary["false_refusal_rate"] == pytest.approx(0.0)


def test_questions_dataset_integrity():
    q_path = ROOT / "data" / "questions.jsonl"
    docs_dir = ROOT / "data" / "docs"
    existing_docs = {p.name for p in docs_dir.iterdir() if p.is_file()}

    rows = [
        json.loads(line)
        for line in q_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 40
    assert Counter(r["split"] for r in rows) == {"dev": 20, "test": 20}
    assert Counter(r["type"] for r in rows) == {
        "single": 16,
        "multi": 8,
        "vague": 6,
        "unanswerable": 6,
        "false_premise": 4,
    }
    for r in rows:
        if r["type"] == "unanswerable":
            assert r["gold_docs"] == []
        else:
            assert r["gold_docs"], f"{r['id']} missing gold_docs"
            for doc in r["gold_docs"]:
                assert doc in existing_docs, f"{r['id']} references missing doc {doc}"
