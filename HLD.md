# High-Level Design

## 1. Architecture
```mermaid
flowchart LR
  subgraph Indexing
    D[Documents] --> C[Chunker] --> E[Embedder] --> I[(Index)]
  end
  subgraph Answering
    Q[Question] --> R[Retriever] --> P[Prompt builder] --> L[LLM] --> A[Answer + sources]
  end
  I --> R
  subgraph Evaluation
    T[Test questions] --> H[Eval runner]
    H --> M[Metrics] --> O[Results table]
  end
  H --> R
  H --> L
```

## 2. Components
| Component | Responsibility |
|-----------|----------------|
| Ingest | Load files, split into chunks, embed, save |
| Retriever | Find the top-k chunks for a question |
| Generator | Build the grounded prompt and call the LLM |
| Judge | Check each claim in an answer against the retrieved text |
| Eval runner | Run all questions, compute metrics, write results |

## 3. Technology choices
| Area | Choice | Reason |
|------|--------|--------|
| Language | Python 3.10+ | Good library support |
| Embeddings | `BAAI/bge-small-en-v1.5` | Small, runs on CPU, accepts up to 512 tokens |
| Vector search | NumPy cosine similarity | Corpus is small; no database needed |
| Keyword search (experiment) | `rank-bm25` | Catches exact names such as function names |
| LLM | Gemini free tier or Ollama | Free; chosen in config |

## 4. Corpus
20-30 Markdown pages from the FastAPI documentation. Record the source, commit and license in the README. Note that FastAPI docs use custom Markdown directives (`===` tabs, `???` admonitions, `{* ... *}` file-include snippets), so prefer clean pages or strip/skip those directives during ingestion.

## 5. Key decisions
- **No RAG framework.** Every step is visible and easy to explain in an interview.
- **Document-level hit-rate.** Labels stay valid when chunk size changes.
- **Claim-level faithfulness.** More informative than one yes/no per answer.
- **The judge is tested too.** Its verdicts are compared with 30 hand labels.
- **Failures are sorted by stage** (retrieval, generation, judge), so fixes target the biggest group.
- **Faithful is not the same as correct.** An answer can follow the retrieved text and still miss the question, so failures are also read by hand.
