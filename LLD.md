# Low-Level Design

## 1. Repository layout
```
rag-lab/
  README.md  AI_USAGE.md  PRD.md  HLD.md  LLD.md  PLAN.md  WRITEUP.md
  requirements.txt  config.yaml  .env.example  .gitignore
  data/docs/            # 20+ .md files
  data/questions.jsonl
  src/ingest.py  retrieve.py  llm.py  generate.py  ask.py
  eval/run_eval.py  judge.py  metrics.py
  data/judge_labels.jsonl
  index/                # gitignored; built by src/ingest.py
  cache/                # gitignored; LLM response cache
  results/
  tests/test_metrics.py
```

## 2. Config (config.yaml)
```yaml
chunk_tokens: 300
chunk_overlap: 50
top_k: 3
retriever: dense        # dense | hybrid
embed_model: BAAI/bge-small-en-v1.5
llm_provider: gemini    # gemini | ollama
llm_model: ""           # set to a model your account offers
temperature: 0
min_scores:             # used by run_eval.py --check; set just below best run
  hit@3: 0.85
  faithfulness: 0.90
  refusal_accuracy: 0.80
```

## 3. Data formats
Chunk (`index/chunks.jsonl`, vectors in `index/vectors.npy`, same order):
```json
{"id": "cors.md#2", "doc": "cors.md", "text": "..."}
```
Question (`data/questions.jsonl`):
```json
{"id": "q01", "split": "dev", "type": "single", "question": "...", "gold_docs": ["cors.md"]}
```
`type` is `single`, `multi`, `vague`, `unanswerable` or `false_premise`. Unanswerable questions have `"gold_docs": []`. `single`, `multi`, `vague` and `false_premise` questions list their relevant `gold_docs` (for `false_premise`, the docs that refute the false assumption).

## 4. Modules
| Function | Behavior |
|----------|----------|
| `chunk(text, size, overlap) -> list[str]` | Split on headings, then by token count using the `embed_model` tokenizer (so chunks stay under 512 tokens) |
| `build_index(cfg)` | Chunk all docs, embed, normalize, save |
| `retrieve(question, k) -> list[Hit]` | Prepend BGE query prefix (`"Represent this sentence for searching relevant passages: "`) to the query only, embed, dot product on normalized vectors |
| `complete(prompt) -> str` | Call provider; cache in `cache/` by hash of provider, model, temperature, prompt; retry on rate limit |
| `answer(question) -> (text, hits)` | Retrieve top `k`, build prompt, call `complete` |
| `judge(answer, hits) -> list[Claim]` | Call `complete` with the same `llm_provider`/`llm_model` at `temperature: 0`; return each claim with `supported: true/false` (skip refused answers) |

Hybrid retrieval merges dense and BM25 rankings with reciprocal rank fusion: `score = sum(1 / (60 + rank))`.

## 5. Prompts
**Answer**
```
Answer using only the context below. Cite file names in [brackets].
If the context does not contain the answer, reply exactly:
I don't know based on these documents.
Context: {context}
Question: {question}
```
**Judge**
```
Split the answer into factual claims. For each, say whether the context
supports it. Do not use outside knowledge. Return only JSON:
[{"claim": "...", "supported": true}]
Context: {context}
Answer: {answer}
```

## 6. Metrics
| Metric | Definition |
|--------|------------|
| hit@k | Share of answerable questions with any gold doc in the top k chunks |
| all-docs@k | For `multi` questions, share with every gold doc in the top k |
| MRR | Mean of 1 / rank of the first gold chunk in the top 10 (0 if none) |
| Faithfulness | Mean of supported claims / total claims, over non-refused answers |
| Refusal accuracy | Share of unanswerable questions refused |
| False refusal rate | Share of answerable questions refused |

Evaluation notes:
- `run_eval.py` always retrieves `max(10, top_k)` chunks so `hit@5` and `MRR@10` work even when `top_k: 3`; only the top `top_k` chunks are passed to generation and the judge.
- `hit@k`, `MRR`, `Faithfulness` and `False refusal rate` run on answerable questions (`single`, `multi`, `vague`, and `false_premise` when it has `gold_docs`). `false_premise` correction is also scored by hand.
- Refusal detection is case-insensitive and ignores surrounding whitespace and trailing punctuation: an answer counts as refused if it contains `"i don't know based on these documents"`.

Judge agreement is the share of 30 claims where the judge matches my label. Label them before seeing the judge's verdicts, and include some unsupported ones.

**Failure stages** (check in this order)
- `judge`: the verdict is wrong on manual reading
- `retrieval`: the needed text was not in the top k
- `generation`: the text was retrieved, but the answer is wrong, unsupported or refused

**Regression check:** `run_eval.py --check` reads `min_scores` from `config.yaml` and exits with code 1 if any score is lower. Set the minimums just below the best run.

## 7. Error handling
- Invalid judge JSON: strip markdown code fences (```` ```json ... ``` ````) before `json.loads`; if still invalid, retry once, then mark the row `judge_error` and report the count.
- Missing index or API key: exit with a clear message.
- LLM failure after retries: record the error and continue.

## 8. Outputs
- `results/<run>.csv`: question, retrieved docs, answer, scores, refused.
- `results/summary.md`: one row per configuration.

## 9. Tests
Unit-test hit@k, MRR and chunk overlap with tiny hand-made inputs.
