# Sweep results: retrieval (30 questions, public MIT 6.0001 captions)

| Change | Embedding model | Retrieval | Chunks cut off | Window (s) | k | Hit@1 | Hit@3 | Hit@k | MRR | Answer accuracy | Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | paraphrase-multilingual-MiniLM-L12-v2 | dense | 12% | 30 | 5 | 53% | 73% | 77% | 0.63 | not run | 0 |
| BM25 only | paraphrase-multilingual-MiniLM-L12-v2 | bm25 | n/a | 30 | 5 | 53% | 87% | 90% | 0.68 | not run | 0 |
| Hybrid (BM25 + MiniLM) | paraphrase-multilingual-MiniLM-L12-v2 | hybrid | 12% | 30 | 5 | 57% | 83% | 90% | 0.71 | not run | 0 |
| multilingual-e5-small | multilingual-e5-small | dense | 0% | 30 | 5 | 73% | 87% | 87% | 0.79 | not run | 0 |
| bge-m3 | bge-m3 | dense | 0% | 30 | 5 | 67% | 87% | 90% | 0.77 | not run | 0 |
| bge-m3, window 60 s | bge-m3 | dense | 0% | 60 | 5 | 77% | 87% | 93% | 0.83 | not run | 0 |
| Hybrid (BM25 + bge-m3) | bge-m3 | hybrid | 0% | 30 | 5 | 60% | 87% | 93% | 0.74 | not run | 0 |

Hit@n: share of questions whose reference passage (same lecture, overlapping time span) is among the top n retrieved chunks. MRR: mean of 1/rank of the first such chunk in the top k (0 when it is missed). Longer windows cover more seconds, so they overlap the reference more easily; compare windows on answer accuracy, not on hit rate alone.
Chunks cut off: share of chunks longer than the embedding model reads; only the start of those is embedded. BM25 reads every word, so it does not apply there.
Answer accuracy: judged by claude-haiku-5-5 against the reference answer with a JSON schema, not by a person. The same model also writes the answers, so treat it as a rough signal.
Total API cost of this run: $0.0000.
