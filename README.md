# notes-rag

English | [中文](README.zh-CN.md)

[![tests](https://github.com/JPZ-Brady/notes-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/JPZ-Brady/notes-rag/actions/workflows/tests.yml)

Question answering over lecture recordings with timestamped citations. The model is told to cite, after
every sentence, the course, date and time in the recording it is based on, so an answer can be checked
against the source; it does so for most sentences, and `ask.py` lists the ones without a citation.
Retrieval-augmented generation (RAG) is implemented directly on top of the
[lecture-notes](https://github.com/JPZ-Brady/lecture-notes) pipeline, without a RAG framework, and
evaluated on public MIT OpenCourseWare lectures.

**Results at a glance:** on a 30-question public evaluation, replacing the original 128-token
embedding model (multilingual MiniLM) with multilingual-e5-small (512 tokens) raised Hit@1 from 53%
to 73% and answer accuracy from 87% to 97% (LLM-judged), with the same chunks and prompt
([details](#retrieval-keywords-hybrid-search-and-longer-input-embedding-models)). e5-small is now
the default; it was chosen on these same 30 questions, so these figures are likely a little
optimistic. On a small set of 20 questions about my own lecture notes, the strict prompt refused
none of the 11 answerable ones and answered none of the 9 unanswerable ones, with either embedding
model ([caveats](#limitations-and-next-steps)).

## Example output

Answers from the evaluation runs, reproduced verbatim from the logs. Q15 and the first Q23 answer
come from the first run, with the original MiniLM model; the second Q23 answer comes from the judged
run with multilingual-e5-small (log
[`logs/2026-12-07-judged/sweep_answers_w30_k5_multilingual-e5-small_dense.jsonl`](logs/2026-12-07-judged/sweep_answers_w30_k5_multilingual-e5-small_dense.jsonl)):

```
Q15  What is the difference between a single equals sign and a double equals sign?
     A single equals sign is an assignment: it takes a value and assigns it to a variable.
     [MIT6001 2016-09-02 14:41] A double equals sign is a test for equality: it checks whether
     two values are the same and gives a Boolean, true or false. [MIT6001 2016-09-02 14:41]
     Using a single equals sign inside an if statement causes a syntax error, so you should use
     the double equals sign when checking equality. [MIT6001 2016-09-02 25:36]
     judge: correct (reference passage 14:44-15:02)

Q23  For s = 'abcdefgh', what does the slice s[3:6] return?
     MiniLM:
     The sources do not cover this. The closest is the lecture segment on indexing strings with
     square brackets [MIT6001 2016-09-03 04:43], which explains single-character indexing but
     not slicing.
     judge: incorrect (retrieval missed the passage at 08:31-09:14; the strict prompt refused
     instead of guessing "def")

     multilingual-e5-small:
     The slice `s[3:6]` returns `'def'`. It starts at index 3 (d), takes e and f, and stops
     before index 6, so g is not included [MIT6001 2016-09-03 08:31]. The lecture explains that
     the slice goes up to stop minus 1, so the character at position 6 is excluded
     [MIT6001 2016-09-03 08:31].
     judge: correct (both citations point into the reference passage 08:31-09:14)
```

## Architecture

```
lecture notes (JSON) + transcripts (SRT)
        │  load_notes.py      one record per note section, key point, Q&A and subtitle,
        ▼                     each keeping course · date · time
   docs.jsonl
        │  build_index.py     transcript lines merged into 30 s windows; long note sections
        ▼                     split at sentence ends; multilingual-e5-small embeddings
   index/ (chunks.json, embeddings.npy, meta.json)
        │  ask.py             top-k by cosine similarity → neighbouring 30 s windows added
        ▼                     → Claude (claude-haiku-5-5) answers only from the sources
   answer with [COURSE date mm:ss] tags, checked in code; sentences without a tag are listed
```

Design decisions:

- **Small chunks for retrieval, wider context for generation.** Retrieval works on 30-second
  transcript windows; each retrieved window is passed to the model together with the windows
  before and after it.
- **Answers grounded only in the retrieved sources.** When no source answers the question directly,
  the model must say so and point to the closest source. `refusal_eval.py` measures both failure
  modes: refusing an answerable question and answering an unanswerable one.
- **Citations checked in code.** A warning is printed for any citation that does not match a retrieved
  source, and for any answer that has no citation and is not a refusal. This checks that a cited source
  was retrieved, not that it supports the sentence.
- **A citation after every sentence is a request, not a guarantee.** In the 120 judged answers in
  [`logs/2026-12-07-judged/`](logs/2026-12-07-judged/) (30 questions under 4 retrieval settings), every
  answer has at least one citation, and 240 of 283 sentences (85%) have their own, leaving out sentences
  that say the sources do not cover the question; 39 answers have a sentence without one. It is often a
  short opening answer, with the citation on the detail after it, as in the last example above. `ask.py`
  lists these sentences under the answer. The split into sentences is by punctuation, so the counts are
  approximate.
- **Time-overlap scoring.** A retrieved chunk counts as a hit when it comes from the correct lecture
  and its time span overlaps the reference span, so different window sizes can be compared on the
  same question set.
- **Hybrid search without a framework.** `bm25.py` scores keywords (Chinese is split into
  overlapping two-character pieces, so no word segmenter is needed) and reciprocal rank fusion
  merges the keyword and embedding rankings, so their scores never need a common scale.
  `--mode dense | bm25 | hybrid` works in `search.py`, `ask.py` and `eval.py`.

## Evaluation

Dataset: `eval_public.jsonl`, 30 questions on MIT 6.0001 (Fall 2016) lectures 1–3, each with a
reference answer and the time span in the recording that answers it. The questions were drafted by
an AI assistant from the captions and have not been individually reviewed by a person.

The first sweep ([`results.md`](results.md)) used the original embedding model, multilingual MiniLM:

| Change | Window (s) | k | Hit@1 | Hit@3 | Hit@k | Answer accuracy | Cost (USD) |
|---|---|---|---|---|---|---|---|
| Baseline | 30 | 5 | 53% | 73% | 77% | 87% | 0.0135 |
| Window 60 s | 60 | 5 | 57% | 73% | 93% | 93% | 0.0177 |
| Window 90 s | 90 | 5 | 43% | 57% | 70% | 100% | 0.0221 |
| k=3 | 30 | 3 | 53% | 73% | 73% | 83% | 0.0111 |
| k=8 | 30 | 8 | 53% | 73% | 87% | 90% | 0.0164 |

Findings, and why the defaults remain 30-second windows with k=5:

- The settings differ by 1 to 4 questions out of 30, which is too small a sample to declare a winner.
- The 60 s and 90 s rows overstate retrieval quality. The embedding model (multilingual MiniLM)
  reads at most 128 tokens, and 99% of 60 s chunks and 98% of 90 s chunks are longer, so only the
  start of each window is embedded. Their higher answer accuracy most likely comes from sending
  more text per chunk to the model (at 30–60% higher cost), not from better retrieval.
- k=8 raises Hit@k to 87% without improving Hit@1 or Hit@3: the relevant passage is retrieved but
  ranked low.
- The same model (claude-haiku-5-5) writes and grades the answers, and the questions are
  unreviewed, so answer accuracy is an approximate signal only.
- On my own lecture notes (`refusal_eval.py`, 20 questions), the strict prompt refused 0 of 11
  answerable questions and answered 0 of 9 unanswerable ones, with MiniLM and with e5-small. The
  set first had 10 and 10: one question listed as unanswerable (the late-submission penalty) turned
  out to be stated in the notes, and every run answered it, so these numbers count it as answerable.
  The less strict prompt was counted as refusing 2 answerable questions with MiniLM and none with
  e5-small, but both MiniLM answers did answer from the notes and only added that the notes say no
  more, so that difference is mostly wording.

### Retrieval: keywords, hybrid search and longer-input embedding models

Run on 2026-12-07, same 30 questions, k=5. Hit rates come from `python sweep.py --group retrieval`
(no API calls, full output in [`results-retrieval.md`](results-retrieval.md)). Four settings were
then re-run with `--judge`, which answers and grades every question ($0.053 in total, output in
[`results-retrieval-judged.md`](results-retrieval-judged.md), every answer and grade in
[`logs/2026-12-07-judged/`](logs/2026-12-07-judged/)); the re-run reproduced every hit rate.
"Chunks cut off" is the share of chunks longer than the embedding model reads; only their start is
embedded. Re-running the window/k sweep above on the same code also reproduced its hit rates exactly.

| Change | Embedding model (reads up to) | Retrieval | Chunks cut off | Window (s) | Hit@1 | Hit@3 | Hit@5 | MRR | Answer accuracy |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | MiniLM (128 tokens) | dense | 12% | 30 | 53% | 73% | 77% | 0.63 | 87% |
| BM25 only | – | keywords | – | 30 | 53% | 87% | 90% | 0.68 | not judged |
| Hybrid | MiniLM (128 tokens) | BM25 + dense, RRF | 12% | 30 | 57% | 83% | 90% | 0.71 | not judged |
| **Longer input (new default)** | multilingual-e5-small (512 tokens) | dense | 0% | 30 | **73%** | 87% | 87% | **0.79** | **97%** |
| Longer input | bge-m3 (8192 tokens) | dense | 0% | 30 | 67% | 87% | 90% | 0.77 | 93% |
| Longer input, 60 s windows | bge-m3 (8192 tokens) | dense | 0% | 60 | 77% | 87% | 93% | 0.83 | not judged |
| Hybrid | bge-m3 (8192 tokens) | BM25 + dense, RRF | 0% | 30 | 60% | 87% | 93% | 0.74 | **97%** |

What this shows:

- **Better retrieval became better answers.** e5-small answers 29 of 30 questions correctly, against
  26 for the baseline. The three it gains (Q3 on the square-root update, Q23 and Q24 on slicing) are
  questions the baseline answered with "the sources do not cover this"; no question went the other
  way. In all four judged settings, every answer judged wrong says that the sources do not cover the
  question or its key point, which points to retrieval rather than to the prompt.
- **The embedding model was the bottleneck.** On the same 30-second chunks, multilingual-e5-small
  (118M parameters, a 0.47 GB download) ranks the right passage first for 22 of 30 questions instead
  of 16. It reads 512 tokens, so no chunk is cut off.
- **Keywords matter for lecture captions.** BM25 alone matches the baseline at Hit@1 and beats it at
  Hit@3 and Hit@5. Part of this is the question set: the questions were drafted from the captions,
  so they reuse the lecturer's words.
- **Hybrid search helps a weak embedding model, not a strong one.** With MiniLM it lifts MRR from
  0.63 to 0.71 and finds the slicing question Q23 that the baseline missed. With bge-m3 it raises
  Hit@5 (90% to 93%) but lowers Hit@1 (67% to 60%): equal-weight fusion lets the keyword ranking's
  top chunk, often the wrong one, outrank a correct embedding match.
- **The 60-second row is not a fair win.** A longer window overlaps the reference span more easily,
  as in the first table. Now that bge-m3 reads whole 60-second windows, the window size can be
  settled on answer accuracy instead.
- **Sample size.** One question is 3.3 points. e5-small and bge-m3 are 2 questions apart at Hit@1
  and 1 apart in answer accuracy, which is noise; the gap to the baseline (6 questions at Hit@1, 3 in
  answer accuracy) is the clearest result here.
- **Chosen and scored on the same questions.** The default was picked by comparing these seven
  settings on the 30 questions it is scored on, so 73% and 97% are best-of-seven figures and likely a
  little optimistic. A held-out set of questions, written after the choice, would give an unbiased
  figure.

**multilingual-e5-small with dense retrieval is now the default.** It ties hybrid bge-m3 for the best
answer accuracy, has the highest Hit@1 and MRR at 30-second windows, needs no fusion step, and is a
0.47 GB model instead of about 2.3 GB. An index records the model it was built with in `meta.json`,
so an index built with MiniLM keeps working; running `build_index.py` again re-embeds it with
e5-small.

### Reranking

A cross-encoder reads the question and one chunk together, so it can judge relevance more closely
than comparing two separately computed vectors, at the cost of one model call per candidate. With
`--rerank MODEL`, the first stage returns its top 20 and the cross-encoder re-orders them. Run on
2026-12-07 with `python sweep.py --group rerank` (retrieval only, no API calls, on a 4 GB laptop GPU;
full output in [`results-rerank.md`](results-rerank.md)), e5-small, 30-second windows, k=5:

| Change | Reranker | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| e5-small (default) | – | 73% | 87% | 87% | 0.79 |
| Hybrid (BM25 + e5-small) | – | 57% | 87% | 90% | 0.71 |
| e5-small + reranker | mmarco-mMiniLMv2 (118M parameters, 0.47 GB) | 73% | 90% | 97% | 0.82 |
| e5-small + reranker | bge-reranker-v2-m3 (568M parameters, 2.3 GB) | **77%** | **93%** | **100%** | **0.86** |
| Hybrid + reranker | bge-reranker-v2-m3 | 77% | 93% | 97% | 0.86 |

- With bge-reranker-v2-m3, every reference passage is in the top 5, including Q29 and Q30, which earlier
  settings missed. The gap to e5-small alone is 4 questions at Hit@5 and 1 at
  Hit@1, so it is a real but small-sample gain.
- Hybrid search does not help e5-small: like bge-m3, it lowers Hit@1 (73% to 57%) because equal-weight
  fusion promotes keyword matches, and it adds nothing in front of the reranker.
- The reranker stays off by default until its answers are judged; it also adds a 2.3 GB download.

## Limitations and next steps

- `refusal_eval.py` counts an answer as a refusal when it contains a fixed phrase ("资料里没有",
  "The sources do not"), so an answer that adds "the notes say no more" is counted as refusing; an
  LLM judge, as in `eval.py`, would be more reliable. 10 of the 11 answerable questions come from
  Q&A records that are themselves in the index, so they are on the easy side, and the unanswerable
  ones are guesses.
- e5-small still misses 4 of 30 reference passages at k=5. Q29 is answered wrongly in all four judged
  settings, and Q30 by bge-m3. Their reference spans were checked against the captions and are right
  (2035-2071 s: the guesses hop over epsilon; 2589-2601 s: k = log2 N), so these are retrieval
  misses. The bge-reranker-v2-m3 reranker puts both passages in the top 5 (see Reranking); judging its
  answers is the next step before it becomes the default.
- The strict prompt can over-refuse: in a 3-question spot check on my own notes, it declined one
  question whose answer was in the notes.
- Prompt injection: every source is text someone else wrote or said (a caption file, a shared note),
  so it can carry instructions aimed at the model. `ask.py --spotlight` (off by default) wraps each
  source in `<untrusted_data id=...>` with a random id and tells the model that nothing inside is an
  instruction; that lowers the risk but does not remove it. How often a planted sentence changes the
  answer, with and without it, is measured in
  [injection-lab](https://github.com/JPZ-Brady/injection-lab).

## Quick start

```powershell
python -m pip install -r requirements.txt

# public demo (no private data needed)
python fetch_public.py                                   # MIT OCW 6.0001 captions, lectures 1-3
python load_notes.py --src public_data --out public_docs.jsonl
python build_index.py --docs public_docs.jsonl --index public_index
python search.py "what is a bisection search" --index public_index
python eval.py                                           # retrieval hit rate, free
$env:ANTHROPIC_API_KEY = "..."
python ask.py --index public_index "What does a computer do?"
python eval.py --judge                                   # answer accuracy, a few cents
python sweep.py --judge                                  # results table (my run: $0.08)
python sweep.py --group retrieval                        # BM25, hybrid, e5-small, bge-m3; free, but the
                                                         # first run downloads about 5 GB of models
python sweep.py --group retrieval --judge --only "Baseline" "multilingual-e5-small"   # about $0.03
python ask.py --index public_index --mode hybrid "What does s[::-1] do?"
python ask.py --index public_index --spotlight "What does s[::-1] do?"   # sources marked as data, not instructions
python -m unittest -v test_notes_rag                     # 32 offline tests: no key, no model download

# your own lectures (output of the lecture-notes pipeline)
python load_notes.py --src ..\lecture-notes
python build_index.py
python ask.py "your question"
python refusal_eval.py --compare
```

## Data and privacy

- Private lecture material (notes, transcripts, the index built from them, answers and question
  lists) is excluded via `.gitignore`; the repository contains only code and the public evaluation
  set.
- Each query sends the retrieved chunks to the Claude API.
- Public demo data: MIT OpenCourseWare 6.0001 Introduction to Computer Science and Programming in
  Python, Fall 2016, captions from the Internet Archive item `MIT6.0001F16`, licensed
  CC BY-NC-SA 4.0 by MIT OCW. The data is not redistributed here; `fetch_public.py` downloads it.
  Date folders in `public_data/` are placeholders (2016-09-0N = lecture N).

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The evaluation questions are
derived from CC BY-NC-SA material and are shared under CC BY-NC-SA 4.0.
