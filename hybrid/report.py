"""Relatório markdown e CSV por consulta."""

from __future__ import annotations

import csv
from pathlib import Path

from .runner import QueryScore, summarize


def _n(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


def render_markdown(scores: list[QueryScore], ndcg_k: int, recall_k: int, reranker: str) -> str:
    table = summarize(scores)
    types = list(dict.fromkeys(s.qtype for s in scores))
    n_queries = len({s.qid for s in scores})
    lines = [
        "# Busca híbrida: BM25, vetorial, fusão e reranking",
        "",
        f"Consultas: {n_queries}. Reranker: `{reranker}`.",
        "",
        f"| Método | nDCG@{ndcg_k} | Recall@{recall_k} | MRR | Acerto no top-1 |",
        "|---|---|---|---|---|",
    ]
    for m, row in table.items():
        lines.append(f"| `{m}` | {_n(row['ndcg'])} | {_n(row['recall'])} | {_n(row['mrr'])} | {_n(row['top1'])} |")

    lines += ["", f"nDCG@{ndcg_k} por tipo de consulta:", ""]
    lines.append("| Método | " + " | ".join(types) + " |")
    lines.append("|---|" + "---|" * len(types))
    for m, row in table.items():
        lines.append(f"| `{m}` | " + " | ".join(_n(row[f"ndcg:{t}"]) for t in types) + " |")

    lines += ["", "Consultas em que o relevante não ficou em primeiro:", ""]
    for m in table:
        misses = [s.qid for s in scores if s.method == m and s.rr < 1.0]
        lines.append(f"- `{m}`: {', '.join(misses) if misses else 'nenhuma'}")
    return "\n".join(lines) + "\n"


def write_outputs(scores: list[QueryScore], out: Path, ndcg_k: int, recall_k: int, reranker: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(render_markdown(scores, ndcg_k, recall_k, reranker), encoding="utf-8")
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "query", "type", "ndcg", "recall", "rr", "top5"])
        for s in scores:
            w.writerow([s.method, s.qid, s.qtype, s.ndcg, s.recall, s.rr, " ".join(s.ranked[:5])])
