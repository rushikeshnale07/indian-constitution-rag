# Indian Constitution RAG

A locally runnable hybrid Retrieval-Augmented Generation (RAG) Q&A system for the
Constitution of India. It combines BM25 and dense vector search with Reciprocal Rank
Fusion, answers through a local LLM in Ollama, and cites every claim as
`[Article X(Y), Part Z]`.

The Constitution's numbering breaks naive pipelines, so identifiers are first-class:

| Written as | Means | Canonical key |
|---|---|---|
| `Article 39A`, `39-A`, `Art. 39A` | A separate Article (free legal aid) | `ART_39A` |
| `Article 39(a)` | Clause (a) of Article 39 (livelihood) | `ART_39` + clause `a` |
| `Article 19(1)(a)` | Sub-clause (a) of clause (1) of Article 19 | `ART_19` + `1(a)` |
| `Part IVA`, `Part IV-A`, `part 4a` | Fundamental Duties | `PART_IVA` |
| `Seventh Schedule`, `Schedule VII` | Seventh Schedule | `SCHED_7` |
| `Union List`, `List I` | Seventh Schedule, List I | `SCHED_7_LIST_1` |
| `Entry 97 of List I` | Residuary entry | `SCHED_7_LIST_1_ENTRY_97` |
| `Constitution (Forty-fourth Amendment) Act, 1978` | 44th Amendment | `AMEND_44` |

## Roadmap

1. **Foundations** (done): project scaffolding, `normalizer.py`, shared pydantic schemas, tests.
2. **Ingestion**: parse the Legislative Department PDF (headers, footers, footnotes) and chunk it by Article.
3. **Retrieval and answers**: legal BM25 plus `bge-base-en-v1.5` in ChromaDB, RRF, exact-match
   boost, optional reranker, grounded generation via Ollama, Streamlit UI.
4. **Evaluation**: Article Recall@K, near-miss queries (21 vs 21A), and faithfulness.

## Layout

```
indian-constitution-rag/
├── pyproject.toml          # deps split by phase: ingest / retrieval / app / dev
├── data/
│   ├── raw/                # put the Constitution PDF here (git-ignored)
│   └── processed/          # parsed chunks (git-ignored)
├── src/constitution_rag/
│   ├── config.py           # settings (CRAG_* env overrides), MPS device detection
│   ├── normalizer.py       # canonical legal identifier engine
│   └── schemas.py          # Chunk, ChunkMetadata, AmendmentNote, RetrievalHit
└── tests/
    ├── test_normalizer.py
    └── test_schemas.py
```

## Setup (macOS Apple Silicon or Linux, Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Later phases add their own extras, e.g. `pip install -e ".[all]"`.

## Using the normalizer

```python
from constitution_rag.normalizer import extract_references, normalize_article_id

normalize_article_id("Art. 21-A")   # 'ART_21A'
normalize_article_id("39(a)")       # 'ART_39'

for ref in extract_references("Is 21A different from Article 21?", allow_bare=True):
    print(ref.citation_key, ref.tokens)
# ART_21A ['art_21a']
# ART_21 ['art_21']
```

`allow_bare=True` is for user queries, where people type `21A` or `19(1)(a)` with no
"Article" prefix. A bare plain number like `21` is never read as an Article.
