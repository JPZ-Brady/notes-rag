"""Keyword search (BM25) over the same chunks as the embedding index, and rank fusion of two rankings.

Embeddings find passages that mean the same thing in other words; BM25 finds passages that use the
same rare words, which helps with exact terms such as a function name or "s[::-1]". Hybrid search
ranks the chunks both ways and merges the two rankings with reciprocal rank fusion (RRF), so the two
scores, which are on different scales, never have to be compared.

No extra dependency. English is split into words (a short list of very common words is dropped);
Chinese has no spaces, so each run of Chinese characters is split into overlapping two-character
pieces ("梯度下降" -> 梯度 度下 下降), a common substitute for a word segmenter.
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np

K1, B = 1.5, 0.75  # the usual BM25 settings: term-frequency saturation and length normalisation
RRF_K = 60         # the constant from the original RRF paper; larger values flatten the rank differences
TOKEN_RE = re.compile(r"[a-z0-9_]+|[㐀-鿿]+")
STOP_WORDS = frozenset("""a an and are as at be but by can do does for from how if in into is it its of on
or so than that the then there these this to was what when where which who why will with you your""".split())


def tokenize(text):
    """Lower-cased English words (stop words dropped) and two-character pieces of Chinese text."""
    tokens = []
    for m in TOKEN_RE.finditer(text.lower()):
        word = m.group()
        if "㐀" <= word[0] <= "鿿":
            tokens += [word[i:i + 2] for i in range(len(word) - 1)] or [word]
        elif word not in STOP_WORDS:
            tokens.append(word)
    return tokens


class BM25:
    """Okapi BM25 over a fixed list of texts. scores(query) gives one score per text, in input order."""

    def __init__(self, texts, k1=K1, b=B):
        self.k1, self.b = k1, b
        docs = [Counter(tokenize(t)) for t in texts]
        self.n = len(docs)
        self.lengths = np.array([sum(d.values()) for d in docs], dtype=np.float32)
        self.avg_len = float(self.lengths.mean()) if self.n and self.lengths.sum() else 1.0
        self.postings = defaultdict(list)  # term -> [(text index, count in that text)]
        for i, d in enumerate(docs):
            for term, count in d.items():
                self.postings[term].append((i, count))
        # Lucene's form of IDF: never negative, even for a term found in more than half of the texts
        self.idf = {term: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
                    for term, p in self.postings.items()}

    def scores(self, query):
        out = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avg_len)
        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, ()):
                out[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[i])
        return out


def rrf(rankings, k=RRF_K):
    """Merge rankings (each a list of item indices, best first) into one {index: score}, best first.

    Each ranking gives an item 1 / (k + rank); an item ranked high by either list ends up high."""
    fused = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            fused[int(i)] += 1.0 / (k + rank)
    return dict(sorted(fused.items(), key=lambda kv: (-kv[1], kv[0])))
