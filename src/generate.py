"""Build grounded prompts and generate cited answers from retrieved chunks."""

from __future__ import annotations

import re
from typing import Any

from src.llm import complete, load_config
from src.retrieve import Hit, Retriever, retrieve

REFUSAL_PHRASE = "i don't know based on these documents"

ANSWER_PROMPT_TEMPLATE = """Answer using only the context below. Cite file names in [brackets].
If the context does not contain the answer, reply exactly:
I don't know based on these documents.
Context: {context}
Question: {question}"""


def format_context(hits: list[Hit]) -> str:
    """Format retrieved chunks with their source filenames for the prompt."""
    parts = [f"[{hit.doc}] ({hit.id})\n{hit.text}" for hit in hits]
    return "\n\n---\n\n".join(parts)


def build_prompt(question: str, hits: list[Hit]) -> str:
    context = format_context(hits)
    return ANSWER_PROMPT_TEMPLATE.format(context=context, question=question.strip())


def is_refusal(answer_text: str) -> bool:
    """Case-insensitive refusal detection ignoring outer whitespace/punctuation."""
    normalized = re.sub(r"\s+", " ", answer_text.strip().lower()).rstrip(".!?")
    return REFUSAL_PHRASE in normalized


def answer(
    question: str,
    k: int | None = None,
    mode: str | None = None,
    cfg: dict[str, Any] | None = None,
    retriever: Retriever | None = None,
) -> tuple[str, list[Hit]]:
    """Retrieve top-k chunks, build the grounded prompt, and call the LLM."""
    if cfg is None:
        cfg = load_config()
    if k is None:
        k = int(cfg.get("top_k", 3))
    if mode is None:
        mode = str(cfg.get("retriever", "dense"))

    if retriever is not None:
        hits = retriever.retrieve(question, k=k, mode=mode)
    else:
        hits = retrieve(question, k=k, mode=mode, cfg=cfg)

    prompt = build_prompt(question, hits)
    text = complete(prompt, cfg=cfg)
    return text, hits
