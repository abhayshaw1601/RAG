"""Retrieve top-k chunks using dense cosine similarity or hybrid dense+BM25 (RRF)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"
DEFAULT_INDEX_DIR = ROOT / "index"

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_TOKEN_RE = re.compile(r"\w+")


@dataclass(frozen=True)
class Hit:
    id: str
    doc: str
    text: str
    score: float


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _tokenize_bm25(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Retriever:
    def __init__(
        self,
        embed_model: str = "BAAI/bge-small-en-v1.5",
        index_dir: Path = DEFAULT_INDEX_DIR,
    ) -> None:
        chunks_path = index_dir / "chunks.jsonl"
        vectors_path = index_dir / "vectors.npy"
        if not chunks_path.exists() or not vectors_path.exists():
            raise FileNotFoundError(
                f"Index not found in {index_dir}. Run `python -m src.ingest` first."
            )

        self.embed_model_name = embed_model
        self.chunks: list[dict[str, str]] = []
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.chunks.append(json.loads(line))

        self.vectors: np.ndarray = np.load(vectors_path).astype(np.float32)
        if len(self.chunks) != self.vectors.shape[0]:
            raise ValueError(
                f"Index mismatch: {len(self.chunks)} chunks vs {self.vectors.shape[0]} vectors"
            )

        self._model: Any = None
        self._bm25: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.embed_model_name)
        return self._model

    def _get_bm25(self) -> Any:
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            corpus = [_tokenize_bm25(c["text"]) for c in self.chunks]
            self._bm25 = BM25Okapi(corpus)
        return self._bm25

    def _format_query(self, question: str) -> str:
        if self.embed_model_name.lower().startswith("baai/bge-"):
            return BGE_QUERY_PREFIX + question
        return question

    def _dense_scores(self, question: str) -> np.ndarray:
        model = self._get_model()
        q_vec = model.encode(
            [self._format_query(question)],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].astype(np.float32)
        return self.vectors @ q_vec

    def retrieve(
        self,
        question: str,
        k: int = 3,
        mode: str = "dense",
        rrf_k: int = 60,
    ) -> list[Hit]:
        if mode not in {"dense", "hybrid"}:
            raise ValueError(f"Unknown retriever mode: {mode!r} (expected 'dense' or 'hybrid')")

        dense_scores = self._dense_scores(question)
        n = len(self.chunks)
        k = min(k, n)

        if mode == "dense":
            top_idx = np.argsort(-dense_scores)[:k]
            return [
                Hit(
                    id=self.chunks[i]["id"],
                    doc=self.chunks[i]["doc"],
                    text=self.chunks[i]["text"],
                    score=float(dense_scores[i]),
                )
                for i in top_idx
            ]

        bm25_scores = self._get_bm25().get_scores(_tokenize_bm25(question))
        dense_order = np.argsort(-dense_scores)
        bm25_order = np.argsort(-bm25_scores)

        rrf_scores = np.zeros(n, dtype=np.float64)
        for rank, idx in enumerate(dense_order, start=1):
            rrf_scores[idx] += 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(bm25_order, start=1):
            rrf_scores[idx] += 1.0 / (rrf_k + rank)

        top_idx = np.argsort(-rrf_scores)[:k]
        return [
            Hit(
                id=self.chunks[i]["id"],
                doc=self.chunks[i]["doc"],
                text=self.chunks[i]["text"],
                score=float(rrf_scores[i]),
            )
            for i in top_idx
        ]


_DEFAULT_RETRIEVER: Retriever | None = None


def retrieve(
    question: str,
    k: int | None = None,
    mode: str | None = None,
    cfg: dict[str, Any] | None = None,
) -> list[Hit]:
    """Convenience function matching the LLD signature."""
    global _DEFAULT_RETRIEVER
    if cfg is None:
        cfg = load_config()
    if k is None:
        k = int(cfg.get("top_k", 3))
    if mode is None:
        mode = str(cfg.get("retriever", "dense"))
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = Retriever(embed_model=cfg.get("embed_model", "BAAI/bge-small-en-v1.5"))
    return _DEFAULT_RETRIEVER.retrieve(question, k=k, mode=mode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve top-k chunks for a question")
    parser.add_argument("question", type=str, help="Question to search for")
    parser.add_argument("--k", type=int, default=None, help="Number of chunks to return")
    parser.add_argument("--retriever", choices=["dense", "hybrid"], default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    args = parser.parse_args()

    cfg = load_config(args.config)
    k = args.k if args.k is not None else int(cfg.get("top_k", 3))
    mode = args.retriever if args.retriever is not None else str(cfg.get("retriever", "dense"))

    try:
        retriever = Retriever(
            embed_model=cfg.get("embed_model", "BAAI/bge-small-en-v1.5"),
            index_dir=args.index_dir,
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    hits = retriever.retrieve(args.question, k=k, mode=mode)
    for rank, hit in enumerate(hits, start=1):
        snippet = hit.text.replace("\n", " ")[:220]
        print(f"[{rank}] {hit.id} (score={hit.score:.4f})")
        print(f"    {snippet}{'...' if len(hit.text) > 220 else ''}\n")


if __name__ == "__main__":
    main()
