"""Monta os métodos de busca e mede cada um nas consultas rotuladas."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Callable

from .fusion import linear, rrf
from .metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from .rerank import LocalReranker, Reranker, rerank
from .retrievers import BM25, Doc, HashingEmbedder, Ranking, Thesaurus, VectorIndex


@dataclass(frozen=True)
class Query:
    qid: str
    qtype: str
    text: str
    relevant: frozenset[str]


@dataclass
class QueryScore:
    qid: str
    qtype: str
    method: str
    ranked: list[str]
    ndcg: float
    recall: float
    rr: float


def load_docs(path: Path) -> list[Doc]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [Doc(r["id"], r["title"], r["text"]) for r in rows]


def load_queries(path: Path) -> list[Query]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [Query(r["id"], r["type"], r["query"], frozenset(r["relevant"])) for r in rows]


def load_config(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


Method = Callable[[str], Ranking]


def build_methods(config: dict, docs: list[Doc], thesaurus: Thesaurus, reranker: Reranker | None = None) -> dict[str, Method]:
    s = config["search"]
    cand = s["candidates"]
    bm25 = BM25(docs, k1=s["bm25_k1"], b=s["bm25_b"])
    vec = VectorIndex(docs, HashingEmbedder(thesaurus, dims=s["dims"]))
    by_id = {d.doc_id: d for d in docs}
    reranker = reranker or LocalReranker(thesaurus)

    def hybrid(q: str) -> Ranking:
        return rrf([bm25.search(q, cand), vec.search(q, cand)], k=s["rrf_k"])

    return {
        "bm25": lambda q: bm25.search(q, cand),
        "vetorial": lambda q: vec.search(q, cand),
        "linear-0,5": lambda q: linear([bm25.search(q, cand), vec.search(q, cand)], [0.5, 0.5]),
        "rrf": hybrid,
        "rrf+rerank": lambda q: rerank(q, hybrid(q), by_id, reranker, s["rerank_depth"]),
    }


def evaluate(config: dict, base: Path, reranker: Reranker | None = None) -> list[QueryScore]:
    run = config["run"]
    docs = load_docs(base / run["docs"])
    queries = load_queries(base / run["queries"])
    thesaurus = Thesaurus.load(base / run["thesaurus"])
    methods = build_methods(config, docs, thesaurus, reranker)
    k_ndcg, k_recall = run["ndcg_k"], run["recall_k"]
    out = []
    for name, search in methods.items():
        for q in queries:
            ranked = [doc_id for doc_id, _ in search(q.text)]
            out.append(
                QueryScore(
                    q.qid, q.qtype, name, ranked,
                    ndcg_at_k(ranked, q.relevant, k_ndcg),
                    recall_at_k(ranked, q.relevant, k_recall),
                    reciprocal_rank(ranked, q.relevant, k_ndcg),
                )
            )
    return out


def summarize(scores: list[QueryScore]) -> dict[str, dict[str, float]]:
    """Média por método, no geral e por tipo de consulta (nDCG)."""
    methods = list(dict.fromkeys(s.method for s in scores))
    types = list(dict.fromkeys(s.qtype for s in scores))
    table: dict[str, dict[str, float]] = {}
    for m in methods:
        rows = [s for s in scores if s.method == m]
        table[m] = {
            "ndcg": mean(r.ndcg for r in rows),
            "recall": mean(r.recall for r in rows),
            "mrr": mean(r.rr for r in rows),
            "top1": mean(1.0 if r.rr == 1.0 else 0.0 for r in rows),
        }
        for t in types:
            table[m][f"ndcg:{t}"] = mean(r.ndcg for r in rows if r.qtype == t)
    return table
