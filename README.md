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
2. **Ingestion** (done): `parser.py` and `chunker.py` turn the Legislative Department edition
   into Article-level chunks with Part, Chapter, clauses, amendment history and status.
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
│   ├── parser.py           # pages -> Preamble, Articles, Schedules (+ footnotes, status)
│   ├── chunker.py          # Article-bounded chunks, long Articles split by clause
│   ├── ingest.py           # CLI: source -> data/processed/chunks.jsonl
│   └── schemas.py          # Chunk, ChunkMetadata, AmendmentNote, RetrievalHit
└── tests/
    ├── fixtures/sample_constitution.txt   # small excerpt mimicking the official layout
    ├── test_normalizer.py
    ├── test_parser.py
    ├── test_chunker.py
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

## Ingesting the Constitution

Put the Legislative Department edition in `data/raw/` as `constitution_of_india.pdf`
(read with PyMuPDF) or as extracted text, `constitution_of_india.txt`. Then:

```bash
pip install -e ".[ingest,dev]"
python -m constitution_rag.ingest data/raw/constitution_of_india.txt
```

```
Source:            constitution_of_india.txt
Articles:          503  (omitted/repealed: 33)
Schedules/Lists:   15
Footnotes:         761  (unattached: 4)
Chunks:            745  (provisions split by clause: 76)
Chunk tokens:      max 394, mean 219
```

It writes three files to `data/processed/`:

- `chunks.jsonl`: one chunk per line. Each chunk's text starts with a header such as
  `Article 21A - Right to education | Part III - Fundamental Rights | Right to Freedom`, so a
  piece of a split Article still says where it comes from.
- `provisions.json`: the full parsed structure (segments per clause, pages, footnotes).
- `catalog.json`: every provision key, plus the ones that are omitted or repealed.

What the parser handles:

- Page headers, running heads (`(Part III.—Fundamental Rights)`) and page numbers.
- Footnotes at the bottom of the page, or at the top where extraction put them there,
  attached to the provision that carries their marker. Each one becomes an
  `AmendmentNote` with the action, amending Act (`AMEND_86`, with `ibid.` resolved) and
  effective date.
- Superscript markers on their own line, inline (`2[unity ...]`, `2***`), or glued onto
  an Article number (`731D.` is marker 7 plus Article 31D).
- Omitted Articles (`31. [Compulsory acquisition of property.].—Omitted by ...`) get
  `status = omitted`, and omitted clauses such as `19(1)(f)` are listed in `omitted_clauses`.
- Clause hierarchy, `(1)` then `(a)` then `(i)`, including `(i)` used as a letter after `(h)`.
- The Part III sub-headings (Right to Equality, ...) and the Chapters of Parts V, VI, XI,
  XII, XIV and XVII.
- Schedules, with the Seventh Schedule split into its three Lists and chunked entry by entry.

With the full source in `data/raw/`, `pytest` also runs the whole-document checks.
