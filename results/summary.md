# Evaluation Summary

| Run | Split | Retriever | Chunk | Overlap | Top-k | hit@1 | hit@3 | hit@5 | all@3 | MRR | Faithful | Refusal Acc | False Refusal | Judge Err |
|-----|-------|-----------|-------|---------|-------|-------|-------|-------|-------|-----|----------|-------------|---------------|-----------|
| baseline_c300_k3_dense_dev | dev | dense | 300 | 50 | 3 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | 1.000 | 1.000 | 0.176 | 0 |
| topk_c300_k5_dense_dev | dev | dense | 300 | 50 | 5 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | 1.000 | 1.000 | 0.118 | 1 |
| hybrid_c300_k3_hybrid_dev | dev | hybrid | 300 | 50 | 3 | 0.765 | 0.941 | 1.000 | 0.500 | 0.865 | 1.000 | 1.000 | 0.235 | 1 |
| chunk_c150_k3_dense_dev_ret | dev | dense | 150 | 25 | 3 | 0.882 | 0.941 | 0.941 | 0.250 | 0.919 | - | - | - | 0 |
| chunk_c450_k3_dense_dev_ret | dev | dense | 450 | 75 | 3 | 0.824 | 0.941 | 0.941 | 0.500 | 0.881 | - | - | - | 0 |
| baseline_c300_k3_dense_test_ret | test | dense | 300 | 50 | 3 | 0.647 | 0.882 | 0.882 | 0.500 | 0.784 | - | - | - | 0 |
| best_c300_k5_dense_test_ret | test | dense | 300 | 50 | 5 | 0.647 | 0.882 | 0.882 | 0.500 | 0.784 | - | - | - | 0 |
