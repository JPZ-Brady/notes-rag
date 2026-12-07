"""Change one setting at a time on the public evaluation set and write a results table.

Baseline: MiniLM embeddings (reads 128 tokens), dense retrieval, 30 s windows, k=5, neighbouring
windows on. MiniLM was the default until the judged comparison; the baseline stays MiniLM so new
runs remain comparable with results.md and results-retrieval.md. Two groups of settings:
  window      transcript window 60 / 90 s and k = 3 / 8 (writes results.md)
  retrieval   BM25, hybrid, and embedding models that read longer input (writes results-retrieval.md)
  rerank      e5-small (the default) with hybrid search and cross-encoder rerankers (writes results-rerank.md)

python sweep.py                              window group, retrieval hit rates only (free)
python sweep.py --group retrieval            retrieval group, free; the first run downloads the
                                             embedding models (multilingual-e5-small, bge-m3)
python sweep.py --judge                      also answer + judge every question per setting (calls the
                                             API; 30 questions x 2 calls, about $0.01-0.02 per setting
                                             with Haiku 5.5, measured 2026-11)
The judged comparison behind results-retrieval-judged.md ($0.05), as one command:
python sweep.py --group retrieval --judge --out results-retrieval-judged.md
    --only "Baseline" "multilingual-e5-small" "bge-m3" "Hybrid (BM25 + bge-m3)"
"""
import argparse
import os

import anthropic

from ask import NO_KEY
from build_index import build
from eval import EVAL_FILE, answers, load_eval, retrieval

MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # reads 128 tokens, the old default
E5 = "intfloat/multilingual-e5-small"  # reads 512 tokens, 118M parameters, build_index.DEFAULT_MODEL
BGE = "BAAI/bge-m3"                    # reads 8192 tokens, 568M parameters
MMARCO = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # multilingual reranker, 118M parameters
BGE_RERANK = "BAAI/bge-reranker-v2-m3"                 # multilingual reranker, 568M parameters
BASE = {"window": 30, "k": 5, "model": MINILM, "mode": "dense", "rerank": None}
GROUPS = {
    "window": [("Baseline", {}), ("Window 60 s", {"window": 60}), ("Window 90 s", {"window": 90}),
               ("k=3", {"k": 3}), ("k=8", {"k": 8})],
    "retrieval": [("Baseline", {}),
                  ("BM25 only", {"mode": "bm25"}),
                  ("Hybrid (BM25 + MiniLM)", {"mode": "hybrid"}),
                  ("multilingual-e5-small", {"model": E5}),
                  ("bge-m3", {"model": BGE}),
                  ("bge-m3, window 60 s", {"model": BGE, "window": 60}),
                  ("Hybrid (BM25 + bge-m3)", {"model": BGE, "mode": "hybrid"})],
    "rerank": [("multilingual-e5-small", {"model": E5}),
               ("Hybrid (BM25 + e5-small)", {"model": E5, "mode": "hybrid"}),
               ("e5-small + mMiniLMv2 reranker", {"model": E5, "rerank": MMARCO}),
               ("e5-small + bge-reranker-v2-m3", {"model": E5, "rerank": BGE_RERANK}),
               ("Hybrid (BM25 + e5-small) + bge-reranker-v2-m3", {"model": E5, "mode": "hybrid", "rerank": BGE_RERANK})],
}
DEFAULT_OUT = {"window": "results.md", "retrieval": "results-retrieval.md", "rerank": "results-rerank.md"}


def short_name(model):
    return model.split("/")[-1]


def index_for(window, model, docs):
    """Build (or reuse) one index folder per window size and embedding model.
    Returns (folder, share of chunks longer than the model reads)."""
    # MiniLM keeps the folder names of the first runs, so existing indexes are reused
    folder = f"public_index_w{window}" if model == MINILM else f"public_index_w{window}_{short_name(model)}"
    cut = build(docs, window, model, rebuild=False, index_dir=folder)
    return folder, cut


def main():
    ap = argparse.ArgumentParser(description="One-change-at-a-time sweep on the public eval set")
    ap.add_argument("--group", choices=sorted(GROUPS), default="window")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="run only these settings of the group")
    ap.add_argument("--docs", default="public_docs.jsonl")
    ap.add_argument("--eval", default=EVAL_FILE)
    ap.add_argument("--judge", action="store_true", help="also answer and judge (calls the API)")
    ap.add_argument("--out", help="results file (default: results.md or results-retrieval.md)")
    args = ap.parse_args()
    settings = GROUPS[args.group]
    if args.only:
        unknown = sorted(set(args.only) - {name for name, _ in settings})
        if unknown:
            raise SystemExit(f"--only 里有这组没有的设置：{unknown}，可选：{[name for name, _ in settings]}")
        settings = [(name, change) for name, change in settings if name in args.only]
    out = args.out or DEFAULT_OUT[args.group]
    if not os.path.exists(args.docs):
        raise SystemExit(f"找不到 {args.docs}：先 python fetch_public.py，再 python load_notes.py --src public_data --out {args.docs}")
    if args.judge and not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(NO_KEY)
    items = load_eval(args.eval)
    client = anthropic.Anthropic() if args.judge else None
    rows, total = [], 0.0
    for name, change in settings:
        s = {**BASE, **change}
        folder, cut = index_for(s["window"], s["model"], args.docs)
        m = retrieval(items, s["k"], folder, s["mode"], s["rerank"])
        acc, cost = None, 0.0
        if args.judge:
            print(f"\n{name}：回答并判分")
            log = f"sweep_answers_w{s['window']}_k{s['k']}" + (
                "" if s["model"] == MINILM and s["mode"] == "dense" else f"_{short_name(s['model'])}_{s['mode']}") + (
                f"_rerank-{short_name(s['rerank'])}" if s["rerank"] else "")
            try:
                acc, cost, _ = answers(client, items, s["k"], True, folder, log=log + ".jsonl", mode=s["mode"],
                                       rerank=s["rerank"])
            except anthropic.APIError as e:
                raise SystemExit(f"调用 Claude 失败：{type(e).__name__}: {e}") from e
            total += cost
        rows.append((name, s, cut, m, acc, cost))
        print(f"{name}：hit@1 {m['hit@1']:.0%}  hit@3 {m['hit@3']:.0%}  hit@k {m['hit@' + str(s['k'])]:.0%}"
              f"  MRR {m['mrr']:.2f}" + (f"  正确率 {acc:.0%}  ${cost:.4f}" if acc is not None else ""))

    reranked = any(s["rerank"] for _, s, *_ in rows)  # the Reranker column only when a row uses one
    lines = [f"# Sweep results: {args.group} ({len(items)} questions, public MIT 6.0001 captions)", "",
             "| Change | Embedding model | Retrieval | " + ("Reranker | " if reranked else "")
             + "Chunks cut off | Window (s) | k | Hit@1 | Hit@3 | Hit@k | MRR | Answer accuracy | Cost (USD) |",
             "|---|---|---|" + ("---|" if reranked else "") + "---|---|---|---|---|---|---|---|---|"]
    for name, s, cut, m, acc, cost in rows:
        a = f"{acc:.0%}" if acc is not None else "not run"
        c = f"{cost:.4f}" if acc is not None else "0"
        cut_cell = "n/a" if s["mode"] == "bm25" else f"{cut:.0%}"
        rr = (f"{short_name(s['rerank']) if s['rerank'] else '–'} | ") if reranked else ""
        lines.append(f"| {name} | {short_name(s['model'])} | {s['mode']} | {rr}{cut_cell} | {s['window']} | {s['k']} | "
                     f"{m['hit@1']:.0%} | {m['hit@3']:.0%} | {m['hit@' + str(s['k'])]:.0%} | {m['mrr']:.2f} | {a} | {c} |")
    lines += ["", "Hit@n: share of questions whose reference passage (same lecture, overlapping time span) "
              "is among the top n retrieved chunks. MRR: mean of 1/rank of the first such chunk in the top k "
              "(0 when it is missed). Longer windows cover more seconds, so they overlap the reference more "
              "easily; compare windows on answer accuracy, not on hit rate alone.",
              "Chunks cut off: share of chunks longer than the embedding model reads; only the start of "
              "those is embedded. BM25 reads every word, so it does not apply there.",
              *(["Reranker: a cross-encoder re-scores the first-stage top 20 by reading the question and "
                 "each chunk together; the top k of its order are used."] if reranked else []),
              "Answer accuracy: judged by claude-haiku-5-5 against the reference answer with a JSON schema, "
              "not by a person. The same model also writes the answers, so treat it as a rough signal.",
              f"Total API cost of this run: ${total:.4f}."]
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n写进了 {out}" + (f"，一共约 ${total:.4f}" if args.judge else ""))


if __name__ == "__main__":
    main()
