"""Ingest Markdown/text documents into a normalized NumPy vector index."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"
DEFAULT_DOCS_DIR = ROOT / "data" / "docs"
DEFAULT_INDEX_DIR = ROOT / "index"

_HEADING_RE = re.compile(r"(?m)^(?=#{1,4}\s)")
_INCLUDE_RE = re.compile(r"^\{\*\s*.*?\s*\*\}\s*$")
_ADMONITION_RE = re.compile(r'^(\?\?\?\+?|!!!)\s+\w+(?:\s+"([^"]*)")?\s*$')
_TAB_RE = re.compile(r'^===\s+"([^"]*)"\s*$')


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_markdown(text: str) -> str:
    """Strip FastAPI-specific include directives and tidy tab/admonition headers."""
    lines: list[str] = []
    for raw in text.splitlines():
        if _INCLUDE_RE.match(raw):
            continue
        adm = _ADMONITION_RE.match(raw)
        if adm:
            if adm.group(2):
                lines.append(f"**{adm.group(2)}**")
            continue
        tab = _TAB_RE.match(raw)
        if tab:
            lines.append(f"### {tab.group(1)}")
            continue
        lines.append(raw)
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _split_tokens_with_overlap(
    token_ids: list[int], size: int, overlap: int
) -> list[list[int]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and < chunk size")
    if not token_ids:
        return []
    if len(token_ids) <= size:
        return [token_ids]

    step = size - overlap
    windows: list[list[int]] = []
    for start in range(0, len(token_ids), step):
        window = token_ids[start : start + size]
        if window:
            windows.append(window)
        if start + size >= len(token_ids):
            break
    return windows


def chunk(
    text: str,
    size: int,
    overlap: int,
    tokenizer: Any | None = None,
) -> list[str]:
    """Split text on Markdown headings, then by token count with overlap.

    If `tokenizer` is provided (Hugging Face tokenizer from `embed_model`),
    chunk sizes are measured in model tokens so chunks stay within 512 tokens.
    Otherwise falls back to whitespace tokens (useful for fast unit tests).
    """
    sections = [s.strip() for s in _HEADING_RE.split(text) if s.strip()]
    if not sections:
        return []

    chunks: list[str] = []
    for section in sections:
        if tokenizer is None:
            words = section.split()
            if len(words) <= size:
                chunks.append(section)
                continue
            step = size - overlap
            for start in range(0, len(words), step):
                window = words[start : start + size]
                if window:
                    chunks.append(" ".join(window))
                if start + size >= len(words):
                    break
        else:
            encoded = tokenizer(
                section,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
            )
            offsets: list[tuple[int, int]] = encoded["offset_mapping"]
            indices = list(range(len(offsets)))
            for window in _split_tokens_with_overlap(indices, size, overlap):
                start_char = offsets[window[0]][0]
                end_char = offsets[window[-1]][1]
                piece = section[start_char:end_char].strip()
                if piece:
                    chunks.append(piece)

    return chunks


def build_index(
    cfg: dict[str, Any],
    docs_dir: Path = DEFAULT_DOCS_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
) -> tuple[int, int]:
    """Chunk all .md/.txt files in docs_dir, embed, normalize, and save."""
    from sentence_transformers import SentenceTransformer

    doc_paths = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    if not doc_paths:
        raise FileNotFoundError(f"No .md or .txt documents found in {docs_dir}")

    embed_model = cfg.get("embed_model", "BAAI/bge-small-en-v1.5")
    chunk_tokens = int(cfg.get("chunk_tokens", 300))
    chunk_overlap = int(cfg.get("chunk_overlap", 50))

    print(f"Loading embedding model: {embed_model}")
    model = SentenceTransformer(embed_model)
    tokenizer = model.tokenizer

    records: list[dict[str, str]] = []
    for path in doc_paths:
        raw = path.read_text(encoding="utf-8")
        cleaned = clean_markdown(raw) if path.suffix.lower() == ".md" else raw.strip()
        pieces = chunk(cleaned, chunk_tokens, chunk_overlap, tokenizer=tokenizer)
        for i, text in enumerate(pieces):
            records.append({"id": f"{path.name}#{i}", "doc": path.name, "text": text})

    print(f"Embedding {len(records)} chunks from {len(doc_paths)} documents...")
    texts = [r["text"] for r in records]
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    index_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = index_dir / "chunks.jsonl"
    vectors_path = index_dir / "vectors.npy"

    with chunks_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    np.save(vectors_path, vectors)

    print(f"Saved {len(records)} chunks to {chunks_path} and {vectors_path}")
    return len(doc_paths), len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RAG vector index from data/docs/")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--chunk-tokens", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.chunk_tokens is not None:
        cfg["chunk_tokens"] = args.chunk_tokens
    if args.chunk_overlap is not None:
        cfg["chunk_overlap"] = args.chunk_overlap

    build_index(cfg, docs_dir=args.docs_dir, index_dir=args.index_dir)


if __name__ == "__main__":
    main()
