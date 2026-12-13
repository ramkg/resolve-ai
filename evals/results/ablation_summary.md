# ResolveAI 3-Way Ablation Benchmark Summary

- **Generated At (UTC)**: `2026-12-13T16:54:42.227834+00:00`
- **Golden Dataset Size**: `25` multi-hop incident cases (including `4` abstain & `5` adversarial injection cases)

| Configuration | Recall@5 | MRR | NDCG@5 | RCA Keyword Recall | Citation Precision | Unsupported Claim Rate | Abstention Acc | Injection Block Rate | Avg Latency (ms) | Total Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_dense_vector_only` | 0.9524 | 0.9444 | 0.8813 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 172.78 | $0.311609 |
| `2_hybrid_bm25_plus_rrf` | 1.0000 | 0.9762 | 0.9600 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 173.10 | $0.313505 |
| `3_resolveai_full_rerank_crag_tiered` | 1.0000 | 0.9762 | 0.9739 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 824.44 | $0.207406 |

> **Tiered Routing Cost Impact**: `3_resolveai_full_rerank_crag_tiered` reduced LLM token spend by **33.4%** compared to `frontier_only` baselines.
