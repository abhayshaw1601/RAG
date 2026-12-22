"""CLI entrypoint for asking grounded questions over the indexed corpus."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.generate import answer
from src.llm import DEFAULT_CONFIG_PATH, load_config
from src.retrieve import DEFAULT_INDEX_DIR, Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question over the RAG corpus")
    parser.add_argument("question", type=str, help="Question to answer")
    parser.add_argument("--k", type=int, default=None, help="Number of chunks to retrieve")
    parser.add_argument("--retriever", choices=["dense", "hybrid"], default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--show-context", action="store_true", help="Print retrieved chunk text")
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        retriever = Retriever(
            embed_model=cfg.get("embed_model", "BAAI/bge-small-en-v1.5"),
            index_dir=args.index_dir,
        )
        text, hits = answer(
            args.question,
            k=args.k,
            mode=args.retriever,
            cfg=cfg,
            retriever=retriever,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(text)
    print("\nSources:")
    for rank, hit in enumerate(hits, start=1):
        print(f"  [{rank}] {hit.id} (score={hit.score:.4f})")
        if args.show_context:
            print(f"      {hit.text[:300].replace(chr(10), ' ')}...")


if __name__ == "__main__":
    main()
