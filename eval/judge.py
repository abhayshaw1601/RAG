"""Claim-level faithfulness judge using the configured LLM."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.generate import format_context
from src.llm import complete, load_config
from src.retrieve import Hit

JUDGE_PROMPT_TEMPLATE = """Split the answer into factual claims. For each, say whether the context
supports it. Do not use outside knowledge. Return only JSON:
[{{"claim": "...", "supported": true}}]
Context: {context}
Answer: {answer}"""

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def strip_code_fences(raw: str) -> str:
    """Extract JSON body if wrapped in markdown code fences."""
    text = raw.strip()
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text


def parse_claims_json(raw: str) -> list[dict[str, Any]]:
    """Parse judge output into a list of {'claim': str, 'supported': bool} dicts."""
    cleaned = strip_code_fences(raw)
    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise ValueError("Judge output must be a JSON list")

    claims: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict) or "claim" not in item or "supported" not in item:
            raise ValueError(f"Invalid claim entry: {item!r}")
        claims.append({"claim": str(item["claim"]), "supported": bool(item["supported"])})
    return claims


def judge(
    answer_text: str,
    hits: list[Hit],
    cfg: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Judge each factual claim in answer_text against hits.

    Uses the same llm_provider/llm_model at temperature=0 via complete().
    Returns (claims, judge_error). On invalid JSON, retries once with a
    stricter instruction so it does not hit the same cached bad response.
    """
    if cfg is None:
        cfg = load_config()

    judge_cfg = dict(cfg)
    judge_cfg["temperature"] = 0

    context = format_context(hits)
    prompt = JUDGE_PROMPT_TEMPLATE.format(context=context, answer=answer_text.strip())

    prompts = [
        prompt,
        prompt + "\n\nRespond with ONLY a valid JSON array and no extra text.",
    ]

    for attempt_prompt in prompts:
        raw = complete(attempt_prompt, cfg=judge_cfg)
        try:
            return parse_claims_json(raw), False
        except (json.JSONDecodeError, ValueError):
            continue

    return [], True


def compute_judge_agreement(labels_path: Path) -> dict[str, Any]:
    """Compare human labels against judge verdicts stored in judge_labels.jsonl.

    Each line expects: {"claim": "...", "human_supported": bool, "judge_supported": bool}
    """
    rows = [
        json.loads(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        return {"n": 0, "agreement": None}

    matches = sum(
        1
        for r in rows
        if bool(r["human_supported"]) == bool(r["judge_supported"])
    )
    return {"n": len(rows), "matches": matches, "agreement": matches / len(rows)}
