"""Run RAG evaluation over data/questions.jsonl and write CSV + summary table."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from eval.judge import judge
from eval.metrics import (
    aggregate_metrics,
    all_docs_at_k,
    faithfulness_score,
    hit_at_k,
    mrr,
)
from src.generate import build_prompt, is_refusal
from src.llm import DEFAULT_CONFIG_PATH, complete, load_config
from src.retrieve import DEFAULT_INDEX_DIR, Retriever

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS_PATH = ROOT / "data" / "questions.jsonl"
DEFAULT_RESULTS_DIR = ROOT / "results"


def load_questions(path: Path, split: str = "all") -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if split == "all" or item.get("split") == split:
                questions.append(item)
    return questions


def _fmt(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "split",
        "type",
        "question",
        "gold_docs",
        "retrieved_docs",
        "refused",
        "hit@1",
        "hit@3",
        "hit@5",
        "all_docs@3",
        "all_docs@5",
        "mrr",
        "faithfulness",
        "judge_error",
        "llm_error",
        "answer",
        "claims_json",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["gold_docs"] = ",".join(row["gold_docs"])
            csv_row["retrieved_docs"] = ",".join(row["retrieved_docs"])
            writer.writerow(csv_row)


def append_summary(
    summary_path: Path,
    run_name: str,
    split: str,
    cfg: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "| Run | Split | Retriever | Chunk | Overlap | Top-k | hit@1 | hit@3 | hit@5 "
        "| all@3 | MRR | Faithful | Refusal Acc | False Refusal | Judge Err |\n"
        "|-----|-------|-----------|-------|---------|-------|-------|-------|-------"
        "|-------|-----|----------|-------------|---------------|-----------|\n"
    )
    row_line = (
        f"| {run_name} | {split} | {cfg.get('retriever', 'dense')} "
        f"| {cfg.get('chunk_tokens', 300)} | {cfg.get('chunk_overlap', 50)} "
        f"| {cfg.get('top_k', 3)} | {_fmt(metrics['hit@1'])} | {_fmt(metrics['hit@3'])} "
        f"| {_fmt(metrics['hit@5'])} | {_fmt(metrics['all_docs@3'])} "
        f"| {_fmt(metrics['mrr'])} | {_fmt(metrics['faithfulness'])} "
        f"| {_fmt(metrics['refusal_accuracy'])} | {_fmt(metrics['false_refusal_rate'])} "
        f"| {metrics['judge_errors']} |\n"
    )

    if not summary_path.exists():
        summary_path.write_text("# Evaluation Summary\n\n" + header + row_line, encoding="utf-8")
        return

    content = summary_path.read_text(encoding="utf-8")
    summary_path.write_text(content.rstrip() + "\n" + row_line, encoding="utf-8")


def check_min_scores(metrics: dict[str, Any], min_scores: dict[str, float]) -> list[str]:
    failures: list[str] = []
    for metric_name, threshold in min_scores.items():
        actual = metrics.get(metric_name)
        if actual is None:
            failures.append(f"{metric_name}: missing (min {threshold:.3f})")
        elif float(actual) < float(threshold):
            failures.append(f"{metric_name}: {float(actual):.3f} < {float(threshold):.3f}")
    return failures


def run_evaluation(
    cfg: dict[str, Any],
    questions: list[dict[str, Any]],
    retriever: Retriever,
    no_judge: bool = False,
    retrieval_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    top_k = int(cfg.get("top_k", 3))
    mode = str(cfg.get("retriever", "dense"))
    retrieve_k = max(10, top_k)

    rows: list[dict[str, Any]] = []
    for idx, q in enumerate(questions, start=1):
        q_text = str(q["question"])
        gold_docs = list(q.get("gold_docs", []))
        all_hits = retriever.retrieve(q_text, k=retrieve_k, mode=mode)
        retrieved_docs = [h.doc for h in all_hits]
        gen_hits = all_hits[:top_k]

        row: dict[str, Any] = {
            "id": q["id"],
            "split": q["split"],
            "type": q["type"],
            "question": q_text,
            "gold_docs": gold_docs,
            "retrieved_docs": retrieved_docs[:top_k],
            "refused": False,
            "hit@1": hit_at_k(retrieved_docs, gold_docs, 1) if gold_docs else None,
            "hit@3": hit_at_k(retrieved_docs, gold_docs, 3) if gold_docs else None,
            "hit@5": hit_at_k(retrieved_docs, gold_docs, 5) if gold_docs else None,
            "all_docs@3": all_docs_at_k(retrieved_docs, gold_docs, 3) if gold_docs else None,
            "all_docs@5": all_docs_at_k(retrieved_docs, gold_docs, 5) if gold_docs else None,
            "mrr": mrr(retrieved_docs, gold_docs, max_rank=10) if gold_docs else None,
            "faithfulness": None,
            "judge_error": False,
            "llm_error": False,
            "answer": "",
            "claims_json": "[]",
        }

        if not retrieval_only:
            try:
                prompt = build_prompt(q_text, gen_hits)
                ans = complete(prompt, cfg=cfg)
                row["answer"] = ans
                row["refused"] = is_refusal(ans)
            except Exception as exc:
                row["llm_error"] = True
                row["answer"] = f"LLM_ERROR: {exc}"
                print(f"[{idx}/{len(questions)}] {q['id']} LLM error: {exc}", file=sys.stderr)

            if not no_judge and not row["llm_error"] and not row["refused"] and gold_docs:
                try:
                    claims, j_err = judge(row["answer"], gen_hits, cfg=cfg)
                    row["judge_error"] = j_err
                    row["claims_json"] = json.dumps(claims, ensure_ascii=False)
                    if not j_err:
                        row["faithfulness"] = faithfulness_score(claims)
                except Exception as exc:
                    row["judge_error"] = True
                    print(f"[{idx}/{len(questions)}] {q['id']} Judge error: {exc}", file=sys.stderr)

        rows.append(row)
        print(
            f"[{idx}/{len(questions)}] {q['id']} ({q['type']}) "
            f"hit@3={_fmt(row['hit@3'])} mrr={_fmt(row['mrr'])} "
            f"refused={row['refused']} faith={_fmt(row['faithfulness'])}"
        )

    metrics = aggregate_metrics(rows)
    if retrieval_only:
        metrics["refusal_accuracy"] = None
        metrics["false_refusal_rate"] = None
    return rows, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and answer quality")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--retriever", choices=["dense", "hybrid"], default=None)
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM judge calls")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip answer generation and judge")
    parser.add_argument("--check", action="store_true", help="Fail with exit code 1 if below min_scores")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.k is not None:
        cfg["top_k"] = args.k
    if args.retriever is not None:
        cfg["retriever"] = args.retriever

    run_name = args.run_name or (
        f"{cfg.get('retriever', 'dense')}_c{cfg.get('chunk_tokens', 300)}_k{cfg.get('top_k', 3)}_{args.split}"
    )

    try:
        retriever = Retriever(
            embed_model=cfg.get("embed_model", "BAAI/bge-small-en-v1.5"),
            index_dir=args.index_dir,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    questions = load_questions(args.questions, split=args.split)
    if not questions:
        print(f"Error: No questions found for split={args.split!r} in {args.questions}", file=sys.stderr)
        sys.exit(1)

    rows, metrics = run_evaluation(
        cfg=cfg,
        questions=questions,
        retriever=retriever,
        no_judge=args.no_judge,
        retrieval_only=args.retrieval_only,
    )

    csv_path = args.results_dir / f"{run_name}.csv"
    summary_path = args.results_dir / "summary.md"
    write_csv(rows, csv_path)
    append_summary(summary_path, run_name, args.split, cfg, metrics)

    print("\nSummary:")
    for key in (
        "hit@1",
        "hit@3",
        "hit@5",
        "all_docs@3",
        "all_docs@5",
        "mrr",
        "faithfulness",
        "refusal_accuracy",
        "false_refusal_rate",
        "judge_errors",
        "llm_errors",
    ):
        print(f"  {key}: {_fmt(metrics[key])}")
    print(f"\nWrote {csv_path} and updated {summary_path}")

    if args.check:
        min_scores = cfg.get("min_scores") or {}
        failures = check_min_scores(metrics, min_scores)
        if failures:
            print("\nREGRESSION CHECK FAILED:", file=sys.stderr)
            for msg in failures:
                print(f"  - {msg}", file=sys.stderr)
            sys.exit(1)
        print("\nREGRESSION CHECK PASSED.")


if __name__ == "__main__":
    main()
