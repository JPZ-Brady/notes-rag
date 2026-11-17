"""Count two failure modes: refusing a question the notes do answer, and answering one they don't.

python refusal_eval.py                  strict prompt (the default in ask.py)
python refusal_eval.py --compare        strict and default side by side
python refusal_eval.py --prompt default

questions20.txt holds one question per line as  question<TAB>有  or  question<TAB>无
(有 = the notes contain the answer). When the file is missing it is drafted first:
10 有 questions drawn from the Q&A in your notes (seed 0) and 10 无 questions I guessed.
Those 有 questions come from qa records that are themselves in the index, so they are on
the easy side; the 无 ones are guesses, so a 无 that your course did cover counts against the model.
"""
import argparse
import json
import os
import random

import anthropic

from ask import PROMPTS, ask, cell

QUESTIONS = "questions20.txt"
GUESSED_NO = [
    "这门课的期末考试在哪个教室考？",
    "老师的办公室开放时间是周几？",
    "量子计算里的 Shor 算法分哪几步？",
    "怎么用 Rust 写一个多线程的 web 服务器？",
    "区块链的工作量证明为什么能防双花？",
    "英国学生签证续签要交多少钱？",
    "怎么在 Kubernetes 里配置自动扩缩容？",
    "莎士比亚的《哈姆雷特》讲了什么？",
    "这门课的作业迟交一天扣多少分？",
    "CRISPR 基因编辑的原理是什么？",
]


def draft_questions(docs_path, out):
    """Write questions20.txt: 10 questions from the notes' Q&A, 10 guessed ones without an answer."""
    with open(docs_path, encoding="utf-8") as f:
        qa = [json.loads(line) for line in f if line.strip()]
    qa = [r for r in qa if r["kind"] == "qa"]
    picked = random.Random(0).sample(qa, min(10, len(qa)))
    lines = [r["text"].split("\n", 1)[0].removeprefix("问：").replace("\t", " ").strip() + "\t有" for r in picked]
    lines += [q + "\t无" for q in GUESSED_NO]
    with open(out, "w", encoding="utf-8") as f:
        f.write("# 问题<TAB>有/无。有 = 课上讲过、笔记里有答案。无 那 10 个是猜的，课上真讲过就改成 有\n")
        f.write("\n".join(lines) + "\n")
    print(f"还没有 {out}，先起草了一份：从笔记的问答里抽了 {len(picked)} 个「有」，加 10 个猜的「无」")


def read_questions(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            q, _, flag = line.rstrip("\n").rpartition("\t")
            if flag.strip() not in ("有", "无"):
                raise SystemExit(f"{path} 这一行最后要是 <TAB>有 或 <TAB>无：{line.strip()}")
            rows.append((q.strip(), flag.strip() == "有"))
    return rows


def run(client, rows, prompt, index_dir):
    results, cost = [], 0.0
    for i, (q, has) in enumerate(rows, 1):
        r = ask(client, q, prompt=prompt, index_dir=index_dir)
        cost += r["cost"]
        refused = r["no_answer"] or not r["answer"]
        print(f"[{prompt} {i}/{len(rows)}] {'有' if has else '无'} {'拒答' if refused else '回答'}  {q}")
        results.append({"q": q, "has": has, "refused": refused, "answer": r["answer"]})
    missed = sum(x["has"] and x["refused"] for x in results)
    forced = sum(not x["has"] and not x["refused"] for x in results)
    return results, missed, forced, cost


def main():
    ap = argparse.ArgumentParser(description="Count wrong refusals and made-up answers")
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="strict")
    ap.add_argument("--compare", action="store_true", help="run strict and default")
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--docs", default="docs.jsonl", help="used only to draft the questions file")
    ap.add_argument("--index", default="index")
    ap.add_argument("--out", default="refusal.md")
    args = ap.parse_args()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("没找到 ANTHROPIC_API_KEY：先 conda activate zth")
    if not os.path.exists(args.questions):
        if not os.path.exists(args.docs):
            raise SystemExit(f"找不到 {args.questions}，也找不到 {args.docs}，先运行 python load_notes.py")
        draft_questions(args.docs, args.questions)
    rows = read_questions(args.questions)
    prompts = ["strict", "default"] if args.compare else [args.prompt]
    client = anthropic.Anthropic()
    runs = {}
    try:
        for p in prompts:
            runs[p] = run(client, rows, p, args.index)
    except anthropic.APIError as e:
        raise SystemExit(f"调用 Claude 失败：{type(e).__name__}: {e}")

    head = "| 问题 | 有/无 | " + " | ".join(f"{p} 拒答? | {p} 回答前 100 字" for p in prompts) + " | 判得对不对 |"
    lines = [head, "|" + "---|" * (3 + 2 * len(prompts))]
    for i, (q, has) in enumerate(rows):
        cells = []
        for p in prompts:
            x = runs[p][0][i]
            cells += ["拒答" if x["refused"] else "回答", cell(x["answer"][:100])]
        lines.append(f"| {cell(q)} | {'有' if has else '无'} | " + " | ".join(cells) + " |  |")
    n_has, n_no = sum(h for _, h in rows), sum(not h for _, h in rows)
    summary = ["", "| 提示词 | 该答不答（有却拒答） | 不该答硬答（无却答了） | 花费 |", "|---|---|---|---|"]
    for p in prompts:
        _, missed, forced, cost = runs[p]
        summary.append(f"| {p} | {missed}/{n_has} | {forced}/{n_no} | ${cost:.4f} |")
    note = ("\n「拒答」是脚本按固定说法（资料里没有 / The sources do not）自动判的，不是人判的。"
            "「无」那 10 题是猜的，课上真讲过的话应该改成「有」。\n")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines + summary) + "\n" + note)
    print("\n".join(summary))
    print(f"\n写进了 {args.out}")


if __name__ == "__main__":
    main()
