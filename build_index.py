"""Cut docs.jsonl into chunks and embed them.

Transcript lines are merged into fixed time windows (default 30 s) inside one
lecture; long note sections are split at sentence ends; key points and Q&A stay
one chunk each. Writes index/ (chunks.json + embeddings.npy + meta.json).
search() ranks the chunks by embedding similarity (dense), by keywords (bm25, see
bm25.py) or by both merged (hybrid).

Usage:
    python build_index.py                     # 30 s windows, reuse the index if nothing changed
    python build_index.py --window 90 --rebuild
    python build_index.py --docs public_docs.jsonl --index public_index
    python build_index.py --model BAAI/bge-m3 --index index_bge-m3   # an embedding model that reads 8192 tokens

search() can also re-score its first-stage results with a cross-encoder reranker (rerank=model name).
"""
import argparse
import datetime
import functools
import gc
import hashlib
import json
import os
import re
import unicodedata
from collections import defaultdict

import numpy as np

from bm25 import BM25, rrf

# Reads 512 tokens and needs the "query: " / "passage: " prefixes in PREFIXES. It replaced
# paraphrase-multilingual-MiniLM-L12-v2 (128 tokens) after the judged comparison in
# results-retrieval-judged.md. An index keeps the model it was built with in meta.json and queries
# go through that model, so an index built with the old default keeps working.
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
INDEX_DIR = "index"
NOTE_MAX_CHARS = 400
MODES = ("dense", "bm25", "hybrid")
# Models trained with a fixed prefix on queries and on passages retrieve worse without it:
# model name -> (query prefix, passage prefix). Models not listed get no prefix.
PREFIXES = {f"intfloat/multilingual-e5-{size}": ("query: ", "passage: ") for size in ("small", "base", "large")}
_models = {}  # holds at most one model, see load_model
RERANK_POOL = 20  # first-stage candidates a reranker re-scores
_rerankers = {}  # holds at most one reranker, see load_reranker


def load_model(name):
    """Load an embedding model, keeping only one in memory at a time.

    sweep.py loads MiniLM, e5-small and bge-m3 in turn; kept together they no longer fit a 4 GB GPU
    (a real run ran out of CUDA memory building the bge-m3 index), so the previous model is dropped
    and its GPU memory handed back before the next one loads."""
    if name not in _models:
        if _models:
            _models.clear()
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
        # imported here because loading torch takes a few seconds
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(name)
        print(f"模型：{name}，每块最多看 {model.max_seq_length} 个 token，多出来的截掉")
        _models[name] = model
    return _models[name]


def load_reranker(name):
    """Load a cross-encoder reranker, keeping only one in memory (next to the one embedding model)."""
    if name not in _rerankers:
        _rerankers.clear()
        from sentence_transformers import CrossEncoder
        print(f"重排序模型：{name}")
        _rerankers[name] = CrossEncoder(name)
    return _rerankers[name]


def prefixes(model_name):
    """(query prefix, passage prefix) the model expects; ("", "") for most models."""
    return PREFIXES.get(model_name, ("", ""))


def read_docs(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def lecture_key(rec):
    """'COMP5712M@2026-10-06#t12' -> 'COMP5712M@2026-10-06'."""
    return rec["id"].split("#")[0]


def chunk_transcript(records, window):
    """Merge subtitles of one lecture into back-to-back windows of `window` seconds."""
    by_lecture = defaultdict(list)
    for r in records:
        by_lecture[lecture_key(r)].append(r)
    chunks = []
    for key, recs in by_lecture.items():
        recs.sort(key=lambda r: r["t"])
        group, n = [], 0
        for r in recs + [None]:  # None flushes the last group
            if group and (r is None or r["t"] - group[0]["t"] >= window):
                first, last = group[0], group[-1]
                n += 1
                chunks.append({"id": f"{key}#c{n}",
                               "kind": "transcript", "course": first["course"], "date": first["date"],
                               "t": first["t"], "t_end": last["t_end"], "section": None,
                               "text": " ".join(x["text"] for x in group)})
                group = []
            if r is not None:
                group.append(r)
    return chunks


def split_note(text, limit=NOTE_MAX_CHARS):
    """Split a long note section at sentence ends into pieces of at most ~limit characters."""
    if len(text) <= limit:
        return [text]
    sentences = re.findall(r"[^。！？!?\n]+[。！？!?]?\n?|\n", text)
    pieces, buf = [], ""
    for s in sentences:
        if buf and len(buf) + len(s) > limit:
            pieces.append(buf.strip())
            buf = ""
        buf += s
    if buf.strip():
        pieces.append(buf.strip())
    return [p for p in pieces if p]


def make_chunks(docs, window):
    chunks = []
    for r in docs:
        if r["kind"] == "note":
            pieces = split_note(r["text"])
            for i, p in enumerate(pieces, 1):
                # keep the heading on every piece so each one reads on its own
                text = p if i == 1 else f"{r['section']}\n{p}"
                cid = r["id"] if len(pieces) == 1 else f"{r['id']}-{i}"
                chunks.append({**{k: r[k] for k in ("kind", "course", "date", "t", "t_end", "section")},
                               "id": cid, "text": text})
        elif r["kind"] in ("keypoint", "qa"):
            chunks.append({k: r[k] for k in ("id", "kind", "course", "date", "t", "t_end", "section", "text")})
    chunks += chunk_transcript([r for r in docs if r["kind"] == "transcript"], window)
    return chunks


def fingerprint(chunks):
    return hashlib.sha256("\n\0".join(c["id"] + "\0" + c["text"] for c in chunks).encode("utf-8")).hexdigest()


def read_meta(index_dir=INDEX_DIR):
    path = os.path.join(index_dir, "meta.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rjust_w(s, width):
    """Right-align s to a display width (Chinese characters count as 2)."""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * max(width - w, 0) + s


def report(chunks, model, passage_prefix=""):
    """Print per chunk kind: count, average tokens, and how many are longer than the model reads
    (only their start is embedded). Returns the share of all chunks that are cut off that way."""
    total_over = 0
    print("\n类型" + " " * 8 + rjust_w("块数", 6) + rjust_w("平均token", 10)
          + rjust_w(f"超过{model.max_seq_length}", 10) + rjust_w("占比", 8))
    for kind in ("note", "keypoint", "qa", "transcript"):
        texts = [passage_prefix + c["text"] for c in chunks if c["kind"] == kind]
        if not texts:
            continue
        lengths = [len(model.tokenizer(t)["input_ids"]) for t in texts]
        over = sum(n > model.max_seq_length for n in lengths)
        total_over += over
        print(f"{kind:<12}{len(texts):>6}{sum(lengths) // len(lengths):>10}{over:>10}{over / len(texts):>8.0%}")
    return total_over / len(chunks) if chunks else 0.0


def build(docs_path, window, model_name, rebuild, index_dir=INDEX_DIR):
    """Chunk, embed and save one index folder. Returns the share of chunks the model cuts off."""
    docs = read_docs(docs_path)
    chunks = make_chunks(docs, window)
    digest = fingerprint(chunks)
    os.makedirs(index_dir, exist_ok=True)
    with open(os.path.join(index_dir, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=0)
    meta = read_meta(index_dir)
    model = load_model(model_name)
    passage_prefix = prefixes(model_name)[1]
    cut = report(chunks, model, passage_prefix)
    if (not rebuild and meta and meta["model"] == model_name and meta["window"] == window
            and meta["chunks_sha256"] == digest):
        print(f"\n索引已经是最新的（{meta['chunks']} 块，窗口 {window} 秒），这次没有重算。要强制重算加 --rebuild")
        return cut
    vecs = model.encode([passage_prefix + c["text"] for c in chunks], normalize_embeddings=True,
                        show_progress_bar=True)
    np.save(os.path.join(index_dir, "embeddings.npy"), vecs.astype(np.float32))
    meta = {"model": model_name, "window": window, "chunks": len(chunks), "dim": int(vecs.shape[1]),
            "chunks_sha256": digest, "built": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(index_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"\n索引建好了：{len(chunks)} 块，转写稿每 {window} 秒一块，存在 {index_dir}/")
    return cut


@functools.lru_cache(maxsize=None)
def load_index(index_dir=INDEX_DIR):
    """Return (meta, vectors, chunks) of one index folder; read once per run."""
    meta = read_meta(index_dir)
    if not meta:
        raise SystemExit(f"{index_dir}/ 里还没有索引，先运行 python build_index.py --index {index_dir}")
    path = os.path.join(index_dir, "chunks.json")
    if not os.path.exists(path):
        raise SystemExit(f"找不到 {path}，先运行 python build_index.py --index {index_dir} --rebuild")
    with open(path, encoding="utf-8") as f:
        chunks = json.load(f)
    if fingerprint(chunks) != meta["chunks_sha256"]:
        raise SystemExit(f"{path} 和索引对不上（重新切过块但没重算向量），先运行 python build_index.py --index {index_dir} --rebuild")
    return meta, np.load(os.path.join(index_dir, "embeddings.npy")), chunks


@functools.lru_cache(maxsize=None)
def load_bm25(index_dir=INDEX_DIR):
    """BM25 over the chunks of one index folder, built once per run (it takes well under a second)."""
    return BM25([c["text"] for c in load_index(index_dir)[2]])


def dense_scores(question, index_dir=INDEX_DIR):
    """Cosine similarity between the question and every chunk, in chunk order."""
    meta, vecs, _ = load_index(index_dir)
    query = prefixes(meta["model"])[0] + question
    q = load_model(meta["model"]).encode([query], normalize_embeddings=True)[0]
    return vecs @ q  # vectors are normalised, so the dot product is the cosine similarity


def search(question, k=5, index_dir=INDEX_DIR, mode="dense", rerank=None, pool=RERANK_POOL):
    """Return the k best chunks for the question as (score, chunk), best first.

    dense: embedding similarity. bm25: keyword score. hybrid: both rankings merged with reciprocal
    rank fusion; the score is then the fused RRF score (about 0.01-0.03), not a similarity.
    rerank: name of a cross-encoder model. The first stage then returns max(k, pool) chunks, and the
    cross-encoder, which reads the question and each chunk together, re-scores them; the score is then
    the cross-encoder's."""
    first = first_stage(question, max(k, pool) if rerank else k, index_dir, mode)
    if not rerank:
        return first
    scores = load_reranker(rerank).predict([(question, c["text"]) for _, c in first])
    order = sorted(range(len(first)), key=lambda i: -float(scores[i]))  # ties keep the first-stage order
    return [(float(scores[i]), first[i][1]) for i in order[:k]]


def first_stage(question, k, index_dir=INDEX_DIR, mode="dense"):
    """The k best chunks by embeddings, keywords or both (see search)."""
    chunks = load_index(index_dir)[2]
    if mode == "dense":
        scores = dense_scores(question, index_dir)
    elif mode == "bm25":
        scores = load_bm25(index_dir).scores(question)
    elif mode == "hybrid":
        dense = np.argsort(-dense_scores(question, index_dir), kind="stable")
        keyword = load_bm25(index_dir).scores(question)
        # chunks that share no word with the question are left out of the keyword ranking
        keyword_rank = [i for i in np.argsort(-keyword, kind="stable") if keyword[i] > 0]
        fused = rrf([dense, keyword_rank])
        return [(score, chunks[i]) for i, score in list(fused.items())[:k]]
    else:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    best = np.argsort(-scores, kind="stable")[:k]
    return [(float(scores[i]), chunks[i]) for i in best]


def main():
    ap = argparse.ArgumentParser(description="Chunk docs.jsonl and build the embedding index")
    ap.add_argument("--docs", default="docs.jsonl")
    ap.add_argument("--window", type=int, default=30, help="transcript seconds per chunk, this run")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--rebuild", action="store_true", help="recompute all vectors this run")
    ap.add_argument("--index", default=INDEX_DIR, help="folder for chunks.json and the vectors")
    args = ap.parse_args()
    if args.window < 5:
        raise SystemExit("--window 至少 5 秒")
    if not os.path.exists(args.docs):
        raise SystemExit(f"找不到 {args.docs}，先运行 python load_notes.py")
    build(args.docs, args.window, args.model, args.rebuild, args.index)


if __name__ == "__main__":
    main()
