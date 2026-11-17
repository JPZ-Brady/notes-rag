# Sweep results (30 questions, public MIT 6.0001 captions)

| Change | Window (s) | k | Hit@1 | Hit@3 | Hit@k | Answer accuracy | Cost (USD) |
|---|---|---|---|---|---|---|---|
| Baseline | 30 | 5 | 53% | 73% | 77% | 87% | 0.0135 |
| Window 60 s | 60 | 5 | 57% | 73% | 93% | 93% | 0.0177 |
| Window 90 s | 90 | 5 | 43% | 57% | 70% | 100% | 0.0221 |
| k=3 | 30 | 3 | 53% | 73% | 73% | 83% | 0.0111 |
| k=8 | 30 | 8 | 53% | 73% | 87% | 90% | 0.0164 |

Hit@n: share of questions whose reference passage (same lecture, overlapping time span) is among the top n retrieved chunks. Longer windows cover more seconds, so they overlap the reference more easily; compare windows on answer accuracy, not on hit rate alone.
Answer accuracy: judged by claude-haiku-5-5 against the reference answer with a JSON schema, not by a person. The same model also writes the answers, so treat it as a rough signal.
Total API cost of this run: $0.0807.
