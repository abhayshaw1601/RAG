# Failure Analysis Write-Up: RAG Answer Quality Lab

## 1. Setup
I built a small, framework-free RAG Q&A pipeline over 25 FastAPI tutorial Markdown pages (commit `2d6a88492474311028f2e5d98b7995a6b3b7f114`, MIT license) using heading-aware + model-token chunking (`BAAI/bge-small-en-v1.5`, L2-normalized NumPy cosine similarity, optional BM25 + RRF hybrid search).
Answers and claim-level faithfulness judgments run through `gemini-3.1-flash-lite` at `temperature: 0` with SHA-256 disk caching and HTTP timeouts/retries (Ollama is also supported for zero-cost local runs).
The evaluation set has 40 questions split 20 `dev` / 20 `test`: 16 `single`, 8 `multi`, 6 `vague`, 6 `unanswerable`, and 4 `false_premise`.

## 2. Results

### Dev experiments (single variable changed at a time)
| Run | Retriever | Chunk | Overlap | Top-k | hit@1 | hit@3 | hit@5 | all@3 | MRR | Faithful | Refusal Acc | False Refusal | Judge Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_c300_k3_dense_dev` | dense | 300 | 50 | 3 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | 1.000 | 1.000 | 0.176 | 0 |
| `topk_c300_k5_dense_dev` | dense | 300 | 50 | 5 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | 1.000 | 1.000 | 0.118 | 1 |
| `hybrid_c300_k3_hybrid_dev` | hybrid | 300 | 50 | 3 | 0.765 | 0.941 | 1.000 | 0.500 | 0.865 | 1.000 | 1.000 | 0.235 | 1 |
| `chunk_c150_k3_dense_dev_ret` | dense | 150 | 25 | 3 | 0.882 | 0.941 | 0.941 | 0.250 | 0.919 | - | - | - | 0 |
| `chunk_c450_k3_dense_dev_ret` | dense | 450 | 75 | 3 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | - | - | - | 0 |

### Test set (retrieval-only so far)
| Run | Retriever | Chunk | Top-k | hit@1 | hit@3 | hit@5 | all@3 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_c300_k3_dense_test_ret` | dense | 300 | 3 | 0.647 | 0.882 | 0.882 | 0.500 | 0.784 |
| `best_c300_k5_dense_test_ret` | dense | 300 | 5 | 0.647 | 0.882 | 0.882 | 0.500 | 0.784 |

The `test` split is harder than `dev` (`mrr` 0.784 vs 0.881), with both retrieval misses on vague questions (`q33`, `q35`, both `mrr=0.167`). Still, `hit@3` reached 0.882, above the 0.85 target. Full LLM+judge runs on `test` are ready to run via Ollama (deferred to avoid burning Gemini free-tier quota).

### Failures by stage (baseline & best `dev` runs)
- **Retrieval:** `q03` (missed doc), `q11` (chunk crowding from one doc masked by doc-level `hit@3`).
- **Generation:** `q20` (refused a false-premise question even though `testing.md` was retrieved).
- **Judge:** `q10` in the `top_k=5` run (valid answer generated, but judge returned invalid JSON after retry).

## 3. Three concrete failures

1. **`q03` (single, `retrieval`)**: *"Which class is used to run code after returning an HTTP response?"*
   - **What happened:** Baseline dense retrieval returned `response-model.md` (twice) and `handling-errors.md` (`mrr=0.143`). The model refused because `background-tasks.md` was not in the top 3.
   - **Cause:** Dense embeddings latched onto the phrase "returning an HTTP response" rather than "run code after".
   - **Fix:** Hybrid BM25 + dense RRF brought `background-tasks.md` into top 3 (`hit@3=1.000, mrr=0.500`).

2. **`q11` (multi, `retrieval` / chunk crowding)**: *"How do I filter response data with response_model and avoid duplicating fields across input and output models?"*
   - **What happened:** All 3 retrieved chunks came from `response-model.md`. Because `hit@3` is document-level, it reported `1.0`, yet `extra-models.md` was never seen and the model refused.
   - **Cause:** Same-document chunk crowding at `top_k=3`. Note that shrinking chunks to 150 tokens made this worse (`all_docs@3` dropped from `0.500` to `0.250`).
   - **Fix:** Raising `top_k` from 3 to 5 reduced `false_refusal_rate` from `0.176` to `0.118`. A cleaner long-term fix is per-document diversity capping or MMR reranking.

3. **`q20` (false premise, `generation`)**: *"Because TestClient requires running uvicorn in a separate terminal first, how do I configure the server URL in TestClient?"*
   - **What happened:** `testing.md` was retrieved twice in top 3, yet the model replied `"I don't know based on these documents."`
   - **Cause:** The grounded prompt tells the model to refuse when the context does not contain the answer, so it treated the impossible premise as missing info instead of correcting it.
   - **Fix:** Update the answer prompt to explicitly instruct: if a question's premise is contradicted by the context, state the correction and cite the file.

## 4. How far to trust the judge
Faithfulness scored `1.000` across all three judged `dev` runs, which is likely optimistic rather than proof of zero hallucinations. Two concrete limits showed up:
- **Same-family judge:** The generator and judge used the same model (`gemini-3.1-flash-lite`).
- **Formatting fragility:** 1 invalid-JSON error occurred in both `top_k=5` (`q10`) and `hybrid` after retry.
- **Human validation status:** 30 real claims from the `dev` runs are extracted to `data/judge_labels.jsonl` with `human_supported: null` so they can be hand-labeled before comparing against `judge_supported` via `eval.judge.compute_judge_agreement()`. Until hand-labeling is finished, treat the `1.000` automated faithfulness score as an upper bound, not ground truth.

## 5. What I would do next
- Finish hand-labeling the 30 claims in `data/judge_labels.jsonl` and run `test` LLM+judge with Ollama to complete the before/after comparison.
- Add per-document diversification (or a cross-encoder reranker) so `multi` questions do not get crowded out by one file at small `k`.
- Add a false-premise correction instruction to the answer prompt and re-check `false_refusal_rate` without hurting `refusal_accuracy`.
- Expand BM25 tuning or hybrid weights to recover vague questions (`q33`, `q35`) without hurting `hit@1` or `MRR`.
- Run `eval/run_eval.py --check` in CI once `test` generation/judge numbers are finalized.
