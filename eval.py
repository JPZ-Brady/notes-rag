"""Score retrieval (and optionally answers) on the public evaluation set.

eval_public.jsonl has one question per line:
  {"id": 1, "question": "...", "answer": "...", "course": "MIT6001", "date": "2016-09-01",
   "t_start": 754, "t_end": 790}
A retrieved chunk is a hit when it comes from the same lecture and its time span overlaps
[t_start, t_end]; this works for any window size.

python eval.py                         hit rate in the top 1 / 3 / k chunks (no API calls, free)
python eval.py --judge                 also answer each question and let claude-haiku-5-5 judge it
python eval.py --index public_index_w60 -k 8
python eval.py --mode hybrid           retrieve with keywords (BM25) and embeddings together
python eval.py --rerank BAAI/bge-reranker-v2-m3   re-score the first 20 chunks with a cross-encoder
"""
import argparse
import json
import os

import anthropic

from ask import MODEL, NO_KEY, PRICE_IN, PRICE_OUT, ask
from build_index import MODES, search

EVAL_FILE = "eval_public.jsonl"
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"correct": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["correct", "reason"],
    "additionalProperties": False,
}
JUDGE_RULES = """You grade answers from a question-answering system about lecture recordings.
Compare the system's answer with the reference answer. Mark it correct when it states the key fact
of the reference answer and says nothing that contradicts it; extra correct detail is fine and
citation tags in square brackets should be ignored. An answer saying the sources do not cover the
question is incorrect. Give a one-sentence reason."""


def load_eval(path=EVAL_FILE):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_hit(c, item):
    """Same lecture and the chunk's time span overlaps the reference span."""
    if c["id"].split("@")[0] != item["course"] or c["date"] != item["date"] or c["t"] is None:
        return False
    end = c["t_end"] if c.get("t_end") is not None else c["t"]
    return c["t"] <= item["t_end"] and end >= item["t_start"]


def first_hit(item, k, index_dir, mode="dense", rerank=None):
    """Rank (1-based) of the first hit in the top k, or None."""
    for rank, (_, c) in enumerate(search(item["question"], k, index_dir, mode, rerank), 1):
        if is_hit(c, item):
            return rank
    return None


def retrieval(items, k, index_dir, mode="dense", rerank=None):
    """Hit rates at 1, 3 and k, MRR (mean of 1/rank of the first hit, 0 when missed) and the
    per-question first-hit rank."""
    ranks = [first_hit(it, k, index_dir, mode, rerank) for it in items]

    def rate(n):
        return sum(r is not None and r <= n for r in ranks) / len(items)

    mrr = sum(1 / r for r in ranks if r is not None) / len(items)
    return {"hit@1": rate(1), "hit@3": rate(3), f"hit@{k}": rate(k), "mrr": mrr, "ranks": ranks}


def judge(client, item, answer):
    """Return ({'correct': bool, 'reason': str}, cost) from claude-haiku-5-5 with a JSON schema."""
    user = (f"Question: {item['question']}\n\nReference answer: {item['answer']}\n\n"
            f"System answer: {answer or '(empty)'}")
    resp = client.messages.create(
        model=MODEL, max_tokens=1024, system=JUDGE_RULES,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": JUDGE_SCHEMA}})
    cost = (resp.usage.input_tokens * PRICE_IN + resp.usage.output_tokens * PRICE_OUT) / 1_000_000
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        return json.loads(text), cost
    except json.JSONDecodeError:
        return {"correct": False, "reason": f"判分输出不是 JSON（stop_reason={resp.stop_reason}）"}, cost


def answers(client, items, k, expand, index_dir, log=None, mode="dense", rerank=None):
    """Answer and judge every item. Returns (accuracy, total cost, rows)."""
    rows, cost = [], 0.0
    for i, it in enumerate(items, 1):
        r = ask(client, it["question"], k=k, expand=expand, index_dir=index_dir, mode=mode, rerank=rerank)
        verdict, jcost = judge(client, it, r["answer"])
        cost += r["cost"] + jcost
        rows.append({"id": it["id"], "question": it["question"], "answer": r["answer"], **verdict})
        print(f"  [{i}/{len(items)}] {'对' if verdict['correct'] else '错'}  {it['question'][:60]}")
    if log:
        with open(log, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return sum(r["correct"] for r in rows) / len(rows), cost, rows


def main():
    ap = argparse.ArgumentParser(description="Evaluate on the public question set")
    ap.add_argument("--eval", default=EVAL_FILE)
    ap.add_argument("--index", default="public_index")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--no-expand", action="store_true")
    ap.add_argument("--mode", choices=MODES, default="dense", help="dense, bm25 or hybrid retrieval")
    ap.add_argument("--rerank", metavar="MODEL", help="cross-encoder that re-scores the first 20 results, "
                    "e.g. BAAI/bge-reranker-v2-m3 (off by default)")
    ap.add_argument("--judge", action="store_true", help="also answer and judge (calls the API)")
    args = ap.parse_args()
    items = load_eval(args.eval)
    m = retrieval(items, args.k, args.index, args.mode, args.rerank)
    print(f"{len(items)} 题，索引 {args.index}，k={args.k}，检索方式 {args.mode}"
          + (f"，重排序 {args.rerank}" if args.rerank else ""))
    print("  ".join(f"{name} {m[name]:.0%}" for name in m if name.startswith("hit@")) + f"  MRR {m['mrr']:.2f}")
    missed = [it["id"] for it, r in zip(items, m["ranks"], strict=True) if r is None]
    print(f"前 {args.k} 块里都没有正确出处的题：{missed or '无'}")
    if args.judge:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit(NO_KEY)
        try:
            acc, cost, _ = answers(anthropic.Anthropic(), items, args.k, not args.no_expand, args.index,
                                   log="eval_answers.jsonl", mode=args.mode, rerank=args.rerank)
        except anthropic.APIError as e:
            raise SystemExit(f"调用 Claude 失败：{type(e).__name__}: {e}") from e
        print(f"回答正确率 {acc:.0%}（claude-haiku-5-5 对照标准答案判的，不是人判的），花费约 ${cost:.4f}")
        print("每题的回答和判分理由在 eval_answers.jsonl")


if __name__ == "__main__":
    main()
