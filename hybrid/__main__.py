"""CLI: python -m hybrid run | python -m hybrid search "consulta" """

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .rerank import LLMReranker
from .report import render_markdown, write_outputs
from .runner import build_methods, evaluate, load_config, load_docs
from .retrievers import Thesaurus


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hybrid")
    parser.add_argument("--config", default="config.toml")
    parser.add_argument("--reranker", choices=["local", "llm"], default="local")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="mede todos os métodos nas consultas rotuladas")
    run.add_argument("--out", default="out")
    search = sub.add_parser("search", help="mostra o top-5 de cada método para uma consulta")
    search.add_argument("query")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    config_path = Path(args.config)
    config = load_config(config_path)
    base = config_path.resolve().parent
    reranker = LLMReranker.from_env() if args.reranker == "llm" else None
    rr_name = "llm" if reranker else "local"

    if args.cmd == "search":
        docs = load_docs(base / config["run"]["docs"])
        titles = {d.doc_id: d.title for d in docs}
        methods = build_methods(config, docs, Thesaurus.load(base / config["run"]["thesaurus"]), reranker)
        for name, fn in methods.items():
            sys.stdout.write(f"\n{name}\n")
            for pos, (doc_id, score) in enumerate(fn(args.query)[:5], start=1):
                sys.stdout.write(f"  {pos}. {doc_id} {score:8.4f}  {titles[doc_id]}\n")
        return 0

    scores = evaluate(config, base, reranker)
    k_ndcg, k_recall = config["run"]["ndcg_k"], config["run"]["recall_k"]
    write_outputs(scores, Path(args.out), k_ndcg, k_recall, rr_name)
    sys.stdout.write(render_markdown(scores, k_ndcg, k_recall, rr_name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
