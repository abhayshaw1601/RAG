# Evaluation Summary

| Run | Split | Retriever | Chunk | Overlap | Top-k | hit@1 | hit@3 | hit@5 | all@3 | MRR | Faithful | Refusal Acc | False Refusal | Judge Err |
|-----|-------|-----------|-------|---------|-------|-------|-------|-------|-------|-----|----------|-------------|---------------|-----------|
| smoke_retrieval_dev | dev | dense | 300 | 50 | 3 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | - | 0.000 | 0.000 | 0 |
| baseline_dev | dev | dense | 300 | 50 | 3 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | 1.000 | 1.000 | 0.176 | 0 |
