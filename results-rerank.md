# Sweep results: rerank (30 questions, public MIT 6.0001 captions)

| Change | Embedding model | Retrieval | Reranker | Chunks cut off | Window (s) | k | Hit@1 | Hit@3 | Hit@k | MRR | Answer accuracy | Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multilingual-e5-small | multilingual-e5-small | dense | – | 0% | 30 | 5 | 73% | 87% | 87% | 0.79 | not run | 0 |
| Hybrid (BM25 + e5-small) | multilingual-e5-small | hybrid | – | 0% | 30 | 5 | 57% | 87% | 90% | 0.71 | not run | 0 |
| e5-small + mMiniLMv2 reranker | multilingual-e5-small | dense | mmarco-mMiniLMv2-L12-H384-v1 | 0% | 30 | 5 | 73% | 90% | 97% | 0.82 | not run | 0 |
| e5-small + bge-reranker-v2-m3 | multilingual-e5-small | dense | bge-reranker-v2-m3 | 0% | 30 | 5 | 77% | 93% | 100% | 0.86 | not run | 0 |
| Hybrid (BM25 + e5-small) + bge-reranker-v2-m3 | multilingual-e5-small | hybrid | bge-reranker-v2-m3 | 0% | 30 | 5 | 77% | 93% | 97% | 0.86 | not run | 0 |

Hit@n: share of questions whose reference passage (same lecture, overlapping time span) is among the top n retrieved chunks. MRR: mean of 1/rank of the first such chunk in the top k (0 when it is missed). Longer windows cover more seconds, so they overlap the reference more easily; compare windows on answer accuracy, not on hit rate alone.
Chunks cut off: share of chunks longer than the embedding model reads; only the start of those is embedded. BM25 reads every word, so it does not apply there.
Reranker: a cross-encoder re-scores the first-stage top 20 by reading the question and each chunk together; the top k of its order are used.
Answer accuracy: judged by claude-haiku-5-5 against the reference answer with a JSON schema, not by a person. The same model also writes the answers, so treat it as a rough signal.
Total API cost of this run: $0.0000.
