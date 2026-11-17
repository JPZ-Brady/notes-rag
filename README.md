# notes-rag

English | [中文](README.zh-CN.md)

Question answering over lecture recordings with timestamped citations. Every sentence of an answer
cites the course, date and time in the recording it is based on, so it can be checked against the
source. Retrieval-augmented generation (RAG) is implemented directly on top of the
[lecture-notes](https://github.com/JPZ-Brady/lecture-notes) pipeline, without a RAG framework, and
evaluated on public MIT OpenCourseWare lectures.

**Results at a glance:** on a 30-question public evaluation with the default settings, Hit@5 is 77%
and answer accuracy is 87% (LLM-judged). On my own lecture notes, the strict prompt refused 0 of 10
answerable questions and answered 1 of 10 unanswerable ones.

## Example output

Two answers from the evaluation run (`sweep.py --judge`, default settings, log
`sweep_answers_w30_k5.jsonl`), reproduced verbatim:

```
Q15  What is the difference between a single equals sign and a double equals sign?
     A single equals sign is an assignment: it takes a value and assigns it to a variable.
     [MIT6001 2016-09-02 14:41] A double equals sign is a test for equality: it checks whether
     two values are the same and gives a Boolean, true or false. [MIT6001 2016-09-02 14:41]
     Using a single equals sign inside an if statement causes a syntax error, so you should use
     the double equals sign when checking equality. [MIT6001 2016-09-02 25:36]
     judge: correct (reference passage 14:44-15:02)

Q23  For s = 'abcdefgh', what does the slice s[3:6] return?
     The sources do not cover this. The closest is the lecture segment on indexing strings with
     square brackets [MIT6001 2016-09-03 04:43], which explains single-character indexing but
     not slicing.
     judge: incorrect (retrieval missed the passage at 08:31-09:14; the strict prompt refused
     instead of guessing "def")
```

## Architecture

```
lecture notes (JSON) + transcripts (SRT)
        │  load_notes.py      one record per note section, key point, Q&A and subtitle,
        ▼                     each keeping course · date · time
   docs.jsonl
        │  build_index.py     transcript lines merged into 30 s windows; long note sections
        ▼                     split at sentence ends; multilingual MiniLM embeddings
   index/ (chunks.json, embeddings.npy, meta.json)
        │  ask.py             top-k by cosine similarity → neighbouring 30 s windows added
        ▼                     → Claude (claude-haiku-5-5) answers only from the sources
   answer + [COURSE date mm:ss] tag after every sentence, checked in code
```

Design decisions:

- **Small chunks for retrieval, wider context for generation.** Retrieval works on 30-second
  transcript windows; each retrieved window is passed to the model together with the windows
  before and after it.
- **Answers grounded only in the retrieved sources.** When no source answers the question directly,
  the model must say so and point to the closest source. `refusal_eval.py` measures both failure
  modes: refusing an answerable question and answering an unanswerable one.
- **Citations verified in code.** A warning is printed for any citation that does not match a
  retrieved source, and for any answer that has no citation and is not a refusal.
- **Time-overlap scoring.** A retrieved chunk counts as a hit when it comes from the correct lecture
  and its time span overlaps the reference span, so different window sizes can be compared on the
  same question set.

## Evaluation

Dataset: `eval_public.jsonl`, 30 questions on MIT 6.0001 (Fall 2016) lectures 1–3, each with a
reference answer and the time span in the recording that answers it. The questions were drafted by
an AI assistant from the captions and have not been individually reviewed by a person.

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
- On my own lecture notes, the strict prompt refused 0 of 10 answerable questions and answered 1
  of 10 unanswerable ones; a less strict prompt refused 2 of 10 answerable questions
  (`refusal_eval.py`).

## Limitations and next steps

- The 128-token embedding limit also affects 56% of the chunks from my own notes. The next
  experiment is an embedding model with a longer input window, followed by a re-run of `sweep.py`.
- At k=5, retrieval misses 7 of 30 questions, including exact-syntax questions such as string
  slicing (Q23, Q24). Hybrid search (BM25 + embeddings) or a reranker are the next candidates.
- The strict prompt can over-refuse: in a 3-question spot check on my own notes, it declined one
  question whose answer was in the notes.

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
