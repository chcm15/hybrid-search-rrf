from pathlib import Path

from hybrid.__main__ import main
from hybrid.runner import evaluate, load_config, load_docs, load_queries, summarize

ROOT = Path(__file__).resolve().parents[1]


def _summary():
    return summarize(evaluate(load_config(ROOT / "config.toml"), ROOT))


def test_every_label_points_to_an_existing_doc():
    ids = {d.doc_id for d in load_docs(ROOT / "data" / "docs.jsonl")}
    for q in load_queries(ROOT / "data" / "queries.jsonl"):
        assert q.relevant <= ids, q.qid


def test_each_retriever_wins_on_its_own_query_type():
    s = _summary()
    assert s["bm25"]["ndcg:lexica"] > s["vetorial"]["ndcg:lexica"]
    assert s["vetorial"]["ndcg:semantica"] > s["bm25"]["ndcg:semantica"]


def test_fusion_beats_bm25_and_rerank_beats_fusion():
    s = _summary()
    assert s["rrf"]["ndcg"] > s["bm25"]["ndcg"]
    assert s["rrf+rerank"]["ndcg"] >= s["rrf"]["ndcg"]
    assert s["rrf"]["ndcg:lexica"] == 1.0


def test_run_is_deterministic(tmp_path):
    for name in ("a", "b"):
        assert main(["--config", str(ROOT / "config.toml"), "run", "--out", str(tmp_path / name)]) == 0
    a = (tmp_path / "a" / "report.md").read_text(encoding="utf-8")
    assert a == (tmp_path / "b" / "report.md").read_text(encoding="utf-8")
    assert "`rrf+rerank`" in a


def test_search_command_prints_every_method(capsys):
    assert main(["--config", str(ROOT / "config.toml"), "search", "erro R-202"]) == 0
    out = capsys.readouterr().out
    for method in ("bm25", "vetorial", "rrf", "rrf+rerank"):
        assert f"\n{method}\n" in out
