"""Change one setting at a time on the public evaluation set and write results.md.

Settings tried (baseline: 30 s windows, k=5, neighbouring windows on):
  transcript window 30 / 60 / 90 s, and k = 3 / 5 / 8 chunks.

python sweep.py            retrieval hit rates only (free)
python sweep.py --judge    also answer + judge every question per setting (calls the API;
                           5 settings x 30 questions x 2 calls, roughly $0.10-0.20 with Haiku 5.5)
"""
import argparse
import os

import anthropic

from build_index import DEFAULT_MODEL, build
from eval import EVAL_FILE, answers, load_eval, retrieval

BASE = {"window": 30, "k": 5}
SETTINGS = [("Baseline", {}), ("Window 60 s", {"window": 60}), ("Window 90 s", {"window": 90}),
            ("k=3", {"k": 3}), ("k=8", {"k": 8})]


def index_for(window, docs):
    """Build (or reuse) one index folder per window size."""
    folder = f"public_index_w{window}"
    build(docs, window, DEFAULT_MODEL, rebuild=False, index_dir=folder)
    return folder


def main():
    ap = argparse.ArgumentParser(description="One-change-at-a-time sweep on the public eval set")
    ap.add_argument("--docs", default="public_docs.jsonl")
    ap.add_argument("--eval", default=EVAL_FILE)
    ap.add_argument("--judge", action="store_true", help="also answer and judge (calls the API)")
    ap.add_argument("--out", default="results.md")
    args = ap.parse_args()
    if not os.path.exists(args.docs):
        raise SystemExit(f"找不到 {args.docs}：先 python fetch_public.py，再 python load_notes.py --src public_data --out {args.docs}")
    if args.judge and not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("没找到 ANTHROPIC_API_KEY：先 conda activate zth")
    items = load_eval(args.eval)
    client = anthropic.Anthropic() if args.judge else None
    rows, total = [], 0.0
    for name, change in SETTINGS:
        s = {**BASE, **change}
        folder = index_for(s["window"], args.docs)
        m = retrieval(items, s["k"], folder)
        acc, cost = None, 0.0
        if args.judge:
            print(f"\n{name}：回答并判分")
            try:
                acc, cost, _ = answers(client, items, s["k"], True, folder,
                                       log=f"sweep_answers_w{s['window']}_k{s['k']}.jsonl")
            except anthropic.APIError as e:
                raise SystemExit(f"调用 Claude 失败：{type(e).__name__}: {e}")
            total += cost
        rows.append((name, s, m, acc, cost))
        print(f"{name}：hit@1 {m['hit@1']:.0%}  hit@3 {m['hit@3']:.0%}  hit@k {m['hit@' + str(s['k'])]:.0%}"
              + (f"  正确率 {acc:.0%}  ${cost:.4f}" if acc is not None else ""))

    lines = [f"# Sweep results ({len(items)} questions, public MIT 6.0001 captions)", "",
             "| Change | Window (s) | k | Hit@1 | Hit@3 | Hit@k | Answer accuracy | Cost (USD) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s, m, acc, cost in rows:
        a = f"{acc:.0%}" if acc is not None else "not run"
        c = f"{cost:.4f}" if acc is not None else "0"
        lines.append(f"| {name} | {s['window']} | {s['k']} | {m['hit@1']:.0%} | {m['hit@3']:.0%} | "
                     f"{m['hit@' + str(s['k'])]:.0%} | {a} | {c} |")
    lines += ["", "Hit@n: share of questions whose reference passage (same lecture, overlapping time span) "
              "is among the top n retrieved chunks. Longer windows cover more seconds, so they overlap the "
              "reference more easily; compare windows on answer accuracy, not on hit rate alone.",
              "Answer accuracy: judged by claude-haiku-5-5 against the reference answer with a JSON schema, "
              "not by a person. The same model also writes the answers, so treat it as a rough signal.",
              f"Total API cost of this run: ${total:.4f}."]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n写进了 {args.out}" + (f"，一共约 ${total:.4f}" if args.judge else ""))


if __name__ == "__main__":
    main()
