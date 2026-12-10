# hybrid-search-rrf

Busca híbrida que junta BM25 e busca vetorial com Reciprocal Rank Fusion e reordena os primeiros resultados com um reranker, medida com nDCG, recall e MRR num corpus rotulado.

Projeto de estudo pessoal, com dados sintéticos.

## Problema

Busca por termos acerta códigos e nomes exatos ("erro R-202"), mas não entende que "desmarcar um agendamento" é cancelar uma reserva. Busca vetorial entende o sentido, mas confunde códigos parecidos, porque R-201 e R-202 ficam quase no mesmo ponto do espaço. A busca híbrida usa as duas listas, e a pergunta é como juntá-las e quanto isso ganha de fato.

O corpus é a central de ajuda de um aplicativo fictício de reserva de salas: 26 artigos em `data/docs.jsonl`. As 26 consultas em `data/queries.jsonl` têm os artigos relevantes marcados e se dividem em três tipos: léxicas (códigos e termos exatos), semânticas (sinônimos que não aparecem no texto) e mistas.

## Arquitetura

```mermaid
flowchart LR
    Q["Consulta"] --> B["BM25"]
    Q --> V["Embedding local e cosseno"]
    D["data/docs.jsonl"] --> B
    D --> V
    T["data/thesaurus.json"] --> V
    B --> F["Fusão RRF, k = 60"]
    V --> F
    F --> R["Reranker nos 10 primeiros"]
    T --> R
    R --> O["Ranking final"]
    O --> M["nDCG@10, Recall@5, MRR"]
    L["data/queries.jsonl"] --> M
```

O código fica em `hybrid/`: `retrievers.py` (BM25, tesauro, embedding e índice vetorial), `fusion.py` (RRF e combinação linear), `rerank.py` (reranker local e por LLM), `metrics.py`, `runner.py` e `report.py`.

## Como rodar

Python 3.12, sem chave e sem rede.

```bash
python -m venv .venv
source .venv/Scripts/activate   # Linux: source .venv/bin/activate; PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m hybrid run
python -m hybrid search "esqueci a credencial e não consigo logar"
```

Resultado desta execução offline:

| Método | nDCG@10 | Recall@5 | MRR | Acerto no top-1 |
|---|---|---|---|---|
| `bm25` | 0,650 | 0,712 | 0,635 | 0,538 |
| `vetorial` | 0,947 | 0,981 | 0,933 | 0,885 |
| `linear-0,5` | 0,955 | 0,981 | 0,942 | 0,885 |
| `rrf` | 0,927 | 0,981 | 0,904 | 0,808 |
| `rrf+rerank` | 0,994 | 0,981 | 1,000 | 1,000 |

nDCG@10 por tipo de consulta:

| Método | léxica | semântica | mista |
|---|---|---|---|
| `bm25` | 1,000 | 0,265 | 0,783 |
| `vetorial` | 0,883 | 0,957 | 1,000 |
| `linear-0,5` | 1,000 | 0,957 | 0,908 |
| `rrf` | 1,000 | 0,883 | 0,908 |
| `rrf+rerank` | 1,000 | 0,983 | 1,000 |

Leitura:

- Cada recuperador ganha no seu terreno. BM25 acerta todos os códigos e fica em 0,265 nas consultas semânticas. A busca vetorial erra o primeiro lugar em "erro R-202" e "codigo P-310".
- A fusão mantém a nota máxima nas léxicas, mas puxa as semânticas para baixo quando o BM25 traz um documento errado com confiança. Em "esqueci a credencial e não consigo logar", "esqueci" casa com "Objetos esquecidos" e a RRF põe esse artigo em primeiro.
- Neste corpus, a combinação linear com peso 0,5 ficou acima da RRF. Ela exige normalizar os scores e escolher o peso. A RRF não exige nenhum dos dois.
- O reranker olha consulta e documento juntos e corrige esses casos. O ganho dele aqui é otimista (veja Limitações).

`python -m hybrid search` mostra o top-5 de cada método para uma consulta. Saídas de `run` em `out/`: `report.md` e `results.csv`, com uma linha por método e consulta.

## Configuração

Tudo fica em `config.toml`: arquivos de dados, k das métricas, candidatos por recuperador (20), parâmetros do BM25 (`k1 = 1,2`, `b = 0,75`), dimensões do embedding, `rrf_k` e quantos candidatos passam pelo reranker.

Reranker por LLM, opcional: copie `.env.example` para `.env` ou exporte as variáveis e rode `python -m hybrid --reranker llm run`. Cada par consulta e documento vira uma chamada que pede uma nota de 0 a 10.

| Variável | Uso |
|---|---|
| `LLM_BASE_URL` | Endpoint de uma API compatível com OpenAI. |
| `LLM_API_KEY` | Chave do endpoint, se ele exigir. |
| `LLM_MODEL` | Nome do modelo no provedor. |

## Decisões

- **RRF como fusão padrão.** Ela soma `1 / (60 + posição)` de cada lista e ignora o valor do score. BM25 devolve números sem teto e cosseno fica entre -1 e 1, então somar scores exige normalizar, e a normalização por min-max muda conforme o que veio na lista. A combinação linear fica no relatório para comparar.
- **Embedding local simulado.** Cada palavra vira o conceito de um tesauro pequeno (sinônimos caem no mesmo ponto) mais n-gramas de caracteres, num vetor de 512 posições por hashing. Códigos entram só por n-gramas, como faria um tokenizador de subpalavras. Isso reproduz os dois comportamentos que interessam, sem modelo e sem rede.
- **Reranker só nos 10 primeiros.** Um cross-encoder ou um LLM custa uma chamada por par. Reordenar o topo da fusão limita o custo e mantém o recall da etapa anterior. O reranker local mede a cobertura dos conceitos da consulta no documento, dá peso extra ao título e trata código igual e código diferente de forma explícita.
- **Relevância binária e consultas por tipo.** A média geral esconde o efeito que interessa. Separar léxica, semântica e mista mostra onde cada método falha.
- **Biblioteca padrão.** BM25, hashing, fusão e métricas cabem em poucas linhas. O cliente do LLM usa `urllib`.

## Testes

```bash
pytest
```

São 17 testes, todos offline: tokenização de códigos, BM25 (código exato, sinônimo ignorado, IDF), embedding (norma 1, sinônimos, códigos vizinhos próximos), RRF com scores calculados à mão e invariância à escala, combinação linear, nDCG, recall e MRR com valores conhecidos, reranker local e por LLM com transporte falso, e o fluxo ponta a ponta (cada recuperador vence no seu tipo de consulta, fusão acima do BM25, saída idêntica em duas execuções). O `tests/conftest.py` bloqueia a rede e apaga as variáveis `LLM_*`.

A CI (`.github/workflows/ci.yml`) roda os testes, executa a avaliação offline, publica o relatório como artefato e faz varredura de segredos com gitleaks.

## Limitações e próximos passos

- O tesauro foi escrito junto com as consultas. Por isso a busca vetorial e o reranker local se saem melhor aqui do que um modelo real faria com sinônimos que ele não conhece. O número que vale levar é a diferença por tipo de consulta, não o 1,000 do reranker.
- 26 consultas: cada consulta vale 0,038 nas médias. Sem intervalo de confiança.
- Busca vetorial por varredura linear. Com muitos documentos entraria um índice aproximado (HNSW).
- Próximos passos: embeddings reais com o mesmo protocolo, k da RRF e profundidade do reranker como parâmetros varridos no relatório, e bootstrap pareado entre métodos.

## Licença

MIT. Veja [LICENSE](LICENSE).
