import json
import math

import pytest

from hybrid.fusion import linear, rrf
from hybrid.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from hybrid.rerank import LLMReranker, LocalReranker, rerank
from hybrid.retrievers import BM25, Doc, HashingEmbedder, Thesaurus, VectorIndex
from hybrid.text import tokens

DOCS = [
    Doc("a", "Erro R-201", "Horário ocupado por outra pessoa."),
    Doc("b", "Erro R-202", "Reserva acima do limite de horas."),
    Doc("c", "Cancelar", "Toque em cancelar na reserva."),
]
TH = Thesaurus([["cancelar", "desmarcar"], ["reserva", "agendamento"]])


def test_tokens_keep_codes_whole():
    assert tokens("Erro R-201 na reserva") == ["erro", "r-201", "reser"]


def test_bm25_matches_exact_code_and_ignores_synonyms():
    bm25 = BM25(DOCS)
    assert bm25.search("R-202", 3)[0][0] == "b"
    assert len(bm25.search("R-202", 3)) == 1
    assert bm25.search("desmarcar agendamento", 3) == []


def test_bm25_idf_prefers_rare_terms():
    bm25 = BM25(DOCS)
    assert bm25.idf["r-201"] > bm25.idf["erro"]


def test_vector_finds_synonyms_but_blurs_codes():
    vec = VectorIndex(DOCS, HashingEmbedder(TH))
    assert vec.search("desmarcar agendamento", 1)[0][0] == "c"
    scores = dict(vec.search("R-202", 3))
    assert scores["b"] > scores["a"] > 0.0
    assert scores["a"] > 0.5 * scores["b"]  # códigos vizinhos ficam próximos


def test_embedding_is_unit_norm_and_deterministic():
    emb = HashingEmbedder(TH, dims=64)
    v = emb.embed("cancelar reserva")
    assert math.isclose(sum(x * x for x in v), 1.0)
    assert v == emb.embed("cancelar reserva")


def test_rrf_known_scores_and_order():
    fused = rrf([[("x", 9.0), ("y", 1.0)], [("y", 0.9), ("z", 0.1)]], k=60)
    assert [d for d, _ in fused] == ["y", "x", "z"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1][1] == pytest.approx(1 / 61)


def test_rrf_ignores_score_scale():
    a = rrf([[("x", 1000.0), ("y", 999.0)], [("y", 0.2), ("x", 0.1)]])
    b = rrf([[("x", 0.002), ("y", 0.001)], [("y", 0.2), ("x", 0.1)]])
    assert a == b


def test_linear_normalizes_and_weights():
    fused = linear([[("x", 10.0), ("y", 0.0)], [("y", 1.0), ("x", 0.0)]], [0.7, 0.3])
    assert fused == [("x", 0.7), ("y", 0.3)]
    with pytest.raises(ValueError):
        linear([[("x", 1.0)]], [0.5, 0.5])


def test_metrics_known_values():
    rel = {"b", "d"}
    ranked = ["a", "b", "c", "d"]
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(ranked, rel, 10) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert recall_at_k(ranked, rel, 2) == 0.5
    assert reciprocal_rank(ranked, rel, 10) == 0.5
    assert reciprocal_rank(ranked, {"z"}, 10) == 0.0


def test_local_reranker_rewards_exact_code_and_penalizes_other_code():
    rr = LocalReranker(TH)
    by_id = {d.doc_id: d for d in DOCS}
    out = rerank("erro R-202", [("a", 0.9), ("b", 0.8), ("c", 0.1)], by_id, rr, depth=3)
    assert [d for d, _ in out] == ["b", "c", "a"]


def test_rerank_keeps_tail_order():
    by_id = {d.doc_id: d for d in DOCS}
    out = rerank("cancelar", [("a", 3), ("b", 2), ("c", 1)], by_id, LocalReranker(TH), depth=2)
    assert out[-1] == ("c", 1)


def test_llm_reranker_parses_score_and_sends_request():
    seen = {}

    def opener(req, timeout):
        seen["url"], seen["body"] = req.full_url, json.loads(req.data)
        return json.dumps({"choices": [{"message": {"content": "Nota: 7,5"}}]}).encode()

    rr = LLMReranker("https://llm.example.com/v1", "modelo-a", opener=opener)
    assert rr.score("pergunta", DOCS[0]) == 7.5
    assert seen["url"] == "https://llm.example.com/v1/chat/completions"
    assert "Erro R-201" in seen["body"]["messages"][0]["content"]
    with pytest.raises(RuntimeError):
        LLMReranker.from_env({})
