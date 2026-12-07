"""Search the index built by build_index.py and print the closest chunks.

Usage:
    python search.py "your question"
    python search.py "your question" -k 10
    python search.py "your question" --index public_index
    python search.py "your question" --mode hybrid     # keywords (BM25) and embeddings together
    python search.py "your question" --rerank BAAI/bge-reranker-v2-m3   # re-score the first 20
"""
import argparse

from build_index import MODES, search
from load_notes import format_time


def label(c):
    """'COMP5712M · 2026-10-06 · 12:30–13:00' style source label."""
    code = c["id"].split("@")[0]
    if c["t"] is None:
        where = f"笔记「{c['section']}」"
    elif c.get("t_end") and c["t_end"] > c["t"]:
        where = f"{format_time(c['t'])}–{format_time(c['t_end'])}"
    else:
        where = format_time(c["t"])
    return f"{code} · {c['date']} · {where}"


def main():
    ap = argparse.ArgumentParser(description="Search lecture chunks")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5, help="how many chunks to print")
    ap.add_argument("--index", default="index", help="index folder from build_index.py")
    ap.add_argument("--mode", choices=MODES, default="dense",
                    help="dense = embeddings, bm25 = keywords, hybrid = both merged (default %(default)s)")
    ap.add_argument("--rerank", metavar="MODEL", help="cross-encoder that re-scores the first 20 results, "
                    "e.g. BAAI/bge-reranker-v2-m3 (off by default)")
    args = ap.parse_args()
    print(f"问题：{args.question}")
    for score, c in search(args.question, args.k, args.index, args.mode, args.rerank):
        text = c["text"].replace("\n", " / ")
        print(f"  {score:.3f}  {label(c)}  [{c['kind']}]  {text[:60]}")


if __name__ == "__main__":
    main()
