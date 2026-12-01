| Retrieval | Hit@1 | Hit@4 | MRR@10 | Median latency |
|---|---|---|---|---|
| Vector only (original) | 33.3% | 57.8% | 0.475 | 4 ms |
| BM25 only | 64.4% | 88.9% | 0.761 | <1 ms |
| Hybrid (BM25 + vector) | 51.1% | 77.8% | 0.630 | 4 ms |
| Vector + reranker | 66.7% | 86.7% | 0.736 | 91 ms |
| Hybrid + reranker (new default) | 73.3% | 91.1% | 0.796 | 89 ms |
