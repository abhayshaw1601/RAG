# RAG Answer Quality Lab

A small, framework-free retrieval-augmented Q&A pipeline and evaluation harness over 25 FastAPI tutorial Markdown docs. Built to run on a standard laptop with no GPU.

## What is inside
- Plain Python pipeline (no RAG framework): heading-aware + model-token chunking (`offset_mapping` preserves casing and Markdown), `BAAI/bge-small-en-v1.5` embeddings, normalized NumPy cosine similarity, and optional BM25 + RRF hybrid search.
- Grounded answering with `[filename]` citations and explicit refusal when context lacks the answer.
- Evaluation harness measuring `hit@1`, `hit@3`, `hit@5`, `all_docs@3`, `all_docs@5`, `MRR@10`, claim-level `faithfulness`, `refusal_accuracy`, `false_refusal_rate`, and `judge_errors`.
- SHA-256 disk caching in `cache/`, rate-limit retries with backoff, and 60s request timeout for Gemini (plus local Ollama support).
- Regression gate via `eval/run_eval.py --check` using `min_scores` in `config.yaml`.

## Repository layout
```text
.
|-- HLD.md                 # High-level design
|-- LLD.md                 # Low-level design
|-- WRITEUP.md             # One-page failure analysis
|-- config.yaml            # Chunking, retrieval, model, and min_scores config
|-- requirements.txt
|-- .env.example           # Template for GEMINI_API_KEY / OLLAMA_HOST
|-- data/
|   |-- SOURCE.md          # Corpus source, commit SHA, and license
|   |-- docs/              # 25 FastAPI tutorial Markdown pages
|   |-- questions.jsonl    # 40 questions (20 dev / 20 test)
|   `-- judge_labels.jsonl # 30 extracted claims ready for hand-labeling
|-- src/
|   |-- ingest.py          # Chunk, embed, normalize, save index/
|   |-- retrieve.py        # Dense cosine or hybrid BM25 + RRF retrieval
|   |-- llm.py             # Gemini / Ollama client with disk cache and retries
|   |-- generate.py        # Grounded prompt builder and refusal detection
|   |-- ask.py             # CLI Q&A entrypoint
|   `-- api.py             # Optional FastAPI server with Swagger UI at /docs
|-- eval/
|   |-- metrics.py         # Retrieval and faithfulness metrics
|   |-- judge.py           # Claim-level LLM judge and agreement helper
|   `-- run_eval.py        # Eval runner, CSV/summary writer, --check gate
|-- results/               # Per-run CSVs and summary.md
`-- tests/
    `-- test_metrics.py    # Unit tests (metrics, chunk overlap, dataset integrity)
```

## Corpus source
- Repository: https://github.com/fastapi/fastapi (`docs/en/docs/tutorial/`)
- Commit: `2d6a88492474311028f2e5d98b7995a6b3b7f114`
- License: MIT
- See `data/SOURCE.md` for details.

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt
Copy-Item .env.example .env
```
Set `GEMINI_API_KEY` in `.env` (or use local Ollama and set `llm_provider: ollama` in `config.yaml`). Never commit `.env`.

## Run commands

Build the vector index (`index/` is gitignored):
```powershell
python -m src.ingest
```

Ask a question:
```powershell
python -m src.ask "How do I configure CORS in FastAPI?"
python -m src.ask "How do I train a ResNet model in PyTorch?"
```

Retrieve chunks only (no LLM call):
```powershell
python -m src.retrieve "How do I configure CORS in FastAPI?" --k 3
```

Optional HTTP API + interactive Swagger UI (`/docs`):
```powershell
uvicorn src.api:app --reload
```
Open `http://127.0.0.1:8000/docs` to test `/health`, `/retrieve`, and `/ask` directly in the browser.

Run unit tests:
```powershell
python -m pytest -v
```

Run evaluation:
```powershell
# Retrieval-only (0 LLM tokens)
python -m eval.run_eval --split dev --retrieval-only --run-name dev_ret

# Full eval with generation + claim-level judge
python -m eval.run_eval --split dev --k 5 --run-name topk_c300_k5_dense_dev

# Regression check against min_scores in config.yaml
python -m eval.run_eval --split dev --retrieval-only --check
```

Check judge agreement after filling `human_supported` in `data/judge_labels.jsonl`:
```powershell
python -c "from pathlib import Path; from eval.judge import compute_judge_agreement; print(compute_judge_agreement(Path('data/judge_labels.jsonl')))"
```

## Results summary
| Run | Split | Retriever | Chunk | Overlap | Top-k | hit@1 | hit@3 | hit@5 | all@3 | MRR | Faithful | Refusal Acc | False Refusal | Judge Err |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_c300_k3_dense_dev` | dev | dense | 300 | 50 | 3 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | 1.000 | 1.000 | 0.176 | 0 |
| `topk_c300_k5_dense_dev` | dev | dense | 300 | 50 | 5 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | 1.000 | 1.000 | 0.118 | 1 |
| `hybrid_c300_k3_hybrid_dev` | dev | hybrid | 300 | 50 | 3 | 0.765 | 0.941 | 1.000 | 0.500 | 0.865 | 1.000 | 1.000 | 0.235 | 1 |
| `chunk_c150_k3_dense_dev_ret` | dev | dense | 150 | 25 | 3 | 0.882 | 0.941 | 0.941 | 0.250 | 0.919 | - | - | - | 0 |
| `chunk_c450_k3_dense_dev_ret` | dev | dense | 450 | 75 | 3 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | - | - | - | 0 |
| `baseline_c300_k3_dense_test_ret` | test | dense | 300 | 50 | 3 | 0.647 | 0.882 | 0.882 | 0.500 | 0.784 | - | - | - | 0 |
| `best_c300_k5_dense_test_ret` | test | dense | 300 | 50 | 5 | 0.647 | 0.882 | 0.882 | 0.500 | 0.784 | - | - | - | 0 |

See `WRITEUP.md` for failure analysis and takeaways.
