"""Fusão de rankings."""

from __future__ import annotations

from .retrievers import Ranking


def rrf(rankings: list[Ranking], k: int = 60, top: int | None = None) -> Ranking:
    """Reciprocal Rank Fusion: soma 1 / (k + posição) de cada lista.

    Usa só a posição, então escalas diferentes de score não importam.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for pos, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + pos)
    out = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return out[:top] if top else out


def linear(rankings: list[Ranking], weights: list[float], top: int | None = None) -> Ranking:
    """Combinação convexa de scores normalizados por min-max em cada lista."""
    if len(rankings) != len(weights):
        raise ValueError("um peso por ranking")
    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        if not ranking:
            continue
        values = [s for _, s in ranking]
        lo, hi = min(values), max(values)
        span = hi - lo or 1.0
        for doc_id, s in ranking:
            scores[doc_id] = scores.get(doc_id, 0.0) + w * (s - lo) / span
    out = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return out[:top] if top else out
