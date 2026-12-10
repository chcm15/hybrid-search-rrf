"""Reranking dos primeiros candidatos: local (padrão) ou por LLM (opcional)."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Callable, Protocol

from .retrievers import Doc, Ranking, Thesaurus
from .text import CODE, stem, words


class Reranker(Protocol):
    name: str

    def score(self, query: str, doc: Doc) -> float: ...


def rerank(query: str, ranking: Ranking, docs: dict[str, Doc], reranker: Reranker, depth: int) -> Ranking:
    """Reordena os `depth` primeiros; o resto fica na ordem original, depois."""
    head, tail = ranking[:depth], ranking[depth:]
    scored = [(doc_id, reranker.score(query, docs[doc_id]), pos) for pos, (doc_id, _) in enumerate(head)]
    scored.sort(key=lambda t: (-t[1], t[2]))
    return [(doc_id, s) for doc_id, s, _ in scored] + tail


@dataclass
class LocalReranker:
    """Imita um cross-encoder: olha pergunta e documento juntos.

    Nota = cobertura dos conceitos da pergunta no texto + metade da cobertura
    no título + ajuste por código (mesmo código soma 1, código diferente da
    mesma forma tira 1). Usa o mesmo tesauro do embedding simulado.
    """

    thesaurus: Thesaurus
    name: str = "local"

    def _concepts(self, text: str) -> set[str]:
        return {w if CODE.match(w) else self.thesaurus.map(stem(w)) for w in words(text)}

    def score(self, query: str, doc: Doc) -> float:
        q = self._concepts(query)
        if not q:
            return 0.0
        body, title = self._concepts(doc.full), self._concepts(doc.title)
        s = len(q & body) / len(q) + 0.5 * len(q & title) / len(q)
        q_codes = {c for c in q if CODE.match(c)}
        d_codes = {c for c in body if CODE.match(c)}
        if q_codes:
            s += 1.0 if q_codes & d_codes else (-1.0 if d_codes else 0.0)
        return s


Opener = Callable[[urllib.request.Request, float], bytes]


def _default_opener(req: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read()


@dataclass
class LLMReranker:
    """Nota de 0 a 10 por par pergunta e documento, via API compatível com OpenAI."""

    base_url: str
    model: str
    api_key: str = ""
    timeout: float = 60.0
    opener: Opener = _default_opener
    name: str = "llm"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "LLMReranker":
        env = dict(os.environ if env is None else env)
        if not env.get("LLM_BASE_URL") or not env.get("LLM_MODEL"):
            raise RuntimeError("defina LLM_BASE_URL e LLM_MODEL para usar --reranker llm")
        return cls(env["LLM_BASE_URL"], env["LLM_MODEL"], env.get("LLM_API_KEY", ""))

    def score(self, query: str, doc: Doc) -> float:
        prompt = (
            "Dê uma nota de 0 a 10 para o quanto o documento responde à pergunta. "
            "Responda só com o número.\n\n"
            f"Pergunta: {query}\n\nDocumento: {doc.full}"
        )
        body = {"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        content = json.loads(self.opener(req, self.timeout))["choices"][0]["message"]["content"]
        match = re.search(r"\d+(?:[.,]\d+)?", content)
        return float(match.group().replace(",", ".")) if match else 0.0
