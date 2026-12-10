"""Recuperadores: BM25 (lexical) e vetorial com embedding local simulado."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .text import CODE, stem, tokens, words


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str

    @property
    def full(self) -> str:
        return f"{self.title}. {self.text}"


Ranking = list[tuple[str, float]]


def _sorted(scores: dict[str, float], k: int) -> Ranking:
    # Empate desfeito pelo id para o ranking ser estável.
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


class BM25:
    """Okapi BM25 clássico."""

    def __init__(self, docs: list[Doc], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids = [d.doc_id for d in docs]
        self.tf = [Counter(tokens(d.full)) for d in docs]
        self.len = [sum(tf.values()) for tf in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df: Counter[str] = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int) -> Ranking:
        q = tokens(query)
        scores: dict[str, float] = {}
        for doc_id, tf, length in zip(self.ids, self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
            if s > 0:
                scores[doc_id] = s
        return _sorted(scores, k)


class Thesaurus:
    def __init__(self, groups: list[list[str]]):
        self.concept: dict[str, str] = {}
        for group in groups:
            head = "c:" + stem(words(group[0])[0])
            for term in group:
                for w in words(term):
                    self.concept[stem(w)] = head

    @classmethod
    def load(cls, path: Path) -> "Thesaurus":
        return cls(json.loads(path.read_text(encoding="utf-8"))["groups"])

    def map(self, token: str) -> str:
        return self.concept.get(token, token)


def _bucket(feature: str, dims: int) -> int:
    return int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=4).digest(), "big") % dims


class HashingEmbedder:
    """Embedding local e determinístico que imita um modelo denso.

    Cada palavra vira o conceito do tesauro (sinônimos caem no mesmo ponto)
    mais n-gramas de caracteres (grafias parecidas ficam perto). Códigos como
    R-201 entram só por n-gramas, como um tokenizador de subpalavras faria:
    R-201 e R-202 ficam quase iguais no espaço vetorial.
    """

    def __init__(self, thesaurus: Thesaurus, dims: int = 512, ngram: int = 3, ngram_weight: float = 0.35):
        self.th, self.dims, self.n, self.ngram_weight = thesaurus, dims, ngram, ngram_weight

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        for w in words(text):
            padded = f"#{w}#"
            grams = [padded[i : i + self.n] for i in range(max(1, len(padded) - self.n + 1))]
            if not CODE.match(w):
                vec[_bucket("w:" + self.th.map(stem(w)), self.dims)] += 1.0
            gw = (1.0 if CODE.match(w) else self.ngram_weight) / len(grams)
            for g in grams:
                vec[_bucket("g:" + g, self.dims)] += gw
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


class VectorIndex:
    def __init__(self, docs: list[Doc], embedder: HashingEmbedder):
        self.embedder = embedder
        self.ids = [d.doc_id for d in docs]
        self.vectors = [embedder.embed(d.full) for d in docs]

    def search(self, query: str, k: int) -> Ranking:
        q = self.embedder.embed(query)
        scores = {doc_id: sum(a * b for a, b in zip(q, v)) for doc_id, v in zip(self.ids, self.vectors)}
        return _sorted(scores, k)
