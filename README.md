# Indian Constitution RAG

A locally runnable hybrid Retrieval-Augmented Generation (RAG) Q&A system for the
Constitution of India. It combines BM25 and dense vector search with Reciprocal Rank
Fusion, answers through a local LLM in Ollama, and cites every claim as
`[Article X(Y), Part Z]`.

On an 85-question test set it finds the right provision in the top 5 for 98% of
questions, never ranks a look-alike Article (21A for 21) above the right one, and 93% of
its answers have fully verified citations. See [Results](#results).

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
3. **Retrieval and answers** (done): legal BM25 plus `bge-base-en-v1.5` in ChromaDB, RRF,
   exact-match boost, optional reranker, grounded generation with checked citations via Ollama
   (`qwen3.5:9b`), a `crag` CLI and a Streamlit UI.
4. **Evaluation** (done): an 85-question golden set, Recall@K / MRR / near-miss errors per
   retrieval mode, and answer checks (citations, refusals, quotes, claim-level faithfulness).

## Layout

```
indian-constitution-rag/
├── pyproject.toml          # deps split by phase: ingest / retrieval / app / anthropic / dev
├── data/
│   ├── raw/                # put the Constitution PDF here (git-ignored)
│   └── processed/          # parsed chunks (git-ignored)
├── src/constitution_rag/
│   ├── config.py           # settings (CRAG_* env overrides), MPS device detection
│   ├── normalizer.py       # canonical legal identifier engine
│   ├── parser.py           # pages -> Preamble, Articles, Schedules (+ footnotes, status)
│   ├── chunker.py          # Article-bounded chunks, long Articles split by clause
│   ├── ingest.py           # CLI: source -> data/processed/chunks.jsonl
│   ├── retriever.py        # legal BM25 + dense (ChromaDB) + RRF + exact boost + reranker
│   ├── generator.py        # grounded prompt, citation checker/repair, LLM providers
│   ├── pipeline.py         # ConstitutionQA: retrieve then generate
│   ├── cli.py              # `crag doctor | index | search | ask | ui | eval`
│   ├── evaluation.py       # retrieval and answer metrics, reports
│   ├── data/golden_questions.jsonl   # 85 questions with their expected provisions
│   ├── app.py              # Streamlit UI
│   └── schemas.py          # Chunk, ChunkMetadata, RetrievalHit, GroundedAnswer, Citation
└── tests/
    ├── fixtures/sample_constitution.txt   # small excerpt mimicking the official layout
    ├── test_normalizer.py
    ├── test_parser.py
    ├── test_chunker.py
    ├── test_retriever.py
    ├── test_generator.py
    ├── test_cli.py
    ├── test_evaluation.py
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
Chunks:            746  (provisions split by clause: 77)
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

## Asking questions (Phase 3)

Everything runs on the Mac: Ollama for the model, `bge-base-en-v1.5` on MPS for embeddings.
Together with the optional reranker this stays well inside 16 GB.

```bash
pip install -e ".[ingest,retrieval,app,dev]"
ollama pull qwen3.5:9b                      # ~6.6 GB, once
python -m constitution_rag.ingest data/raw/constitution_of_india.txt
crag index                                  # embeds the chunks into data/index/chroma (once)
crag doctor                                 # checks data, index, Ollama and the model
crag search "Is 21A different from Article 21?"
crag ask "What does Article 39(a) require, and how is it different from Article 39A?" --sources
crag ui                                     # Streamlit app at http://localhost:8501
```

### How retrieval works

1. The query is read by the normalizer: `21A`, `Art. 21-A` and `Article 21A` all become
   `ART_21A`; `19(1)(a)` becomes `ART_19` plus clause `1(a)`; `Entry 97 of List I` becomes
   `SCHED_7_LIST_1` plus entry 97; `44th Amendment` becomes `AMEND_44`.
2. **BM25** runs over stemmed words plus exact identifier tokens (`art_21a`, `art_19_1_a`,
   `sched_7_list_1_entry_97`), so `Article 21` and `Article 21A` never share a token.
   Everyday names are mapped to the Constitution's wording (`Lok Sabha` to "House of the People").
3. **Dense search** with `bge-base-en-v1.5` in ChromaDB (cosine, with metadata filters).
4. **Reciprocal Rank Fusion** (k = 60) merges the two rankings.
5. **Exact-match boost.** Every chunk of a provision the query names is added if missing and
   lifted above all other results; the chunk holding the named clause comes first. A near
   miss (21 for 21A, 39A for 39(a)) gets nothing.
6. Provisions changed by a named Amendment Act are lifted; a named Part gets a small boost.
7. **Omitted or repealed** provisions are demoted unless the query names them or asks about
   history (`--include-inactive` / `--no-include-inactive` to override).
8. Optional **cross-encoder** (`bge-reranker-base`, `--rerank`) reorders the rest, with exact
   matches kept on top.

### How answers are checked

The model sees only the retrieved passages, each labelled with the citation to use, such as
`Cite as: [Article 21A, Part III] (in force)`, plus its amendment footnotes. Then every
bracketed citation in the answer is parsed and checked:

- formatting is fixed in code: `[Art. 21-A]` becomes `[Article 21A, Part III]`, a wrong Part is
  corrected, `[Source 2]` becomes that source's citation;
- a provision that was not retrieved, a clause or Schedule entry that does not exist, or an
  answer with no citations gets **one repair pass**, with the list of allowed citations;
- citations that are still wrong are removed and reported, and the answer is marked unverified.

Case law is kept apart from the text: it appears only when the question asks about judgments,
under its own heading marked as general knowledge, and is never cited as constitutional text.
If the sources do not answer, the model says so instead of guessing.

### Settings

Every field in `config.py` can be set with a `CRAG_` environment variable:

| Variable | Default | |
|---|---|---|
| `CRAG_OLLAMA_MODEL` | `qwen3.5:9b` | any model you have pulled |
| `CRAG_OLLAMA_NUM_CTX` | `8192` | context window sent to Ollama |
| `CRAG_TOP_K` / `CRAG_CANDIDATES` | `6` / `40` | passages given to the model / fused per search |
| `CRAG_USE_RERANKER` | `false` | turn on the cross-encoder |
| `CRAG_LLM_PROVIDER` | `ollama` | or `openai` (any OpenAI-compatible server) or `anthropic` |
| `CRAG_API_BASE_URL`, `CRAG_API_MODEL` | | for `openai`; key from `CRAG_API_KEY` or `OPENAI_API_KEY` |

For Claude instead of a local model: `pip install -e ".[anthropic]"`, then
`ant auth login` (or set `ANTHROPIC_API_KEY`) and `crag ask "..." --provider anthropic`
(default model `claude-opus-5-5`, effort set by `CRAG_API_EFFORT`).

## Evaluation (Phase 4)

`src/constitution_rag/data/golden_questions.jsonl` holds 85 questions, each with the
provisions that answer it:

| Category | n | Example |
|---|---|---|
| named | 8 | "Summarise Article 243B." |
| near_miss | 14 | "What does Article 39(a) require?" must not return 39A first |
| clause | 9 | "What does 19(1)(g) protect?" |
| schedule | 9 | "What is Entry 97 of List I?" |
| semantic | 32 | "Who decides disputes over inter-State river waters?" (no numbers) |
| amendment | 5 | "What did the Eighty-sixth Amendment insert about education?" |
| inactive | 4 | "Is the right to property still a fundamental right?" |
| unanswerable | 4 | "What is the punishment for theft?" must be refused |

Near-miss questions list their *confusers* (`ART_21A` for a question about `ART_21`).

### Retrieval

```bash
crag eval retrieval                 # bm25, dense, rrf, hybrid
crag eval retrieval --rerank        # adds hybrid+rerank
```

For each mode: Recall@1/3/5/10 over distinct provisions, MRR, and near-miss errors (a
confuser ranked above the expected provision), plus a per-category table and the questions
that were not ranked first. The modes are an ablation: `bm25` and `dense` alone, `rrf`
(both, fused, no boosts) and `hybrid` (with the exact-provision, amendment and Part boosts).

### Answers

```bash
crag eval answers                   # all 85 questions, about 30 to 40 minutes on qwen3.5:9b
crag eval answers --limit 10 --no-judge     # a quick smoke run
crag eval answers --category near_miss inactive unanswerable
```

| Metric | What it checks |
|---|---|
| Citations verified | every citation resolved to a retrieved provision, Part and clause |
| Cites the expected provision | the answer cites at least one of the golden provisions |
| Cites only a near miss | it cites a confuser and not the expected provision |
| Refusals correct | unanswerable questions refused, answerable ones answered |
| Quotes found word for word | every quoted passage of 4+ words appears in the retrieved text |
| Claims supported (judge) | each cited sentence is put to the model with only the text it cites; it must say SUPPORTED (`--no-judge` to skip) |

Reports go to `data/eval/<timestamp>/report.md` and `report.json`. The judge is the same
local model as the generator, so treat its score as a screen for problems, and read the
"Answers to look at" list.

### Results

Measured on 2026-12-04 on a MacBook Air (M-series, 16 GB) with `bge-base-en-v1.5` on MPS
and `qwen3.5:9b` in Ollama, over 746 chunks covering 503 Articles.

**Retrieval** (81 answerable questions; 15 near-miss pairs):

| Mode | R@1 | R@3 | R@5 | R@10 | MRR | Near-miss errors |
|---|---|---|---|---|---|---|
| bm25 | 79% | 88% | 90% | 96% | 0.85 | 0/15 |
| dense | 69% | 83% | 89% | 94% | 0.78 | 4/15 |
| rrf (bm25 + dense) | 80% | 94% | 96% | 98% | 0.87 | 1/15 |
| **hybrid** (rrf + boosts) | **88%** | **95%** | **98%** | **99%** | **0.92** | **0/15** |
| hybrid + reranker | 88% | 95% | 96% | 99% | 0.92 | 0/15 |

- Dense search alone confuses look-alike numbers: for "Is Article 21A different from
  Article 21?" it left Article 21A out of its top 40. BM25's identifier tokens and the
  exact-provision boost fix that.
- The `bge-reranker-base` cross-encoder added no accuracy and took 94 s for the 81
  questions, against 1 s for hybrid, so it stays off by default.
- What is left: plain-English questions where the right Article comes 2nd to 4th, such as
  "Who conducts elections in India?" (Article 324).

**Answers** (all 85 questions, `qwen3.5:9b`, about 35 s per answer):

| Metric | Score |
|---|---|
| Citations verified | 93% |
| Cites the expected provision | 93% |
| Cites only a near miss | 0% |
| Refusals correct | 100% (4 of 4 unanswerable refused, none wrongly refused) |
| Quotes found word for word | 90% |
| Claims supported by cited text (judge) | 94% |

Most failures in that run were in the checker, not the model (bold citations, quotes
with ellipses), and two retrieval misses ("Is the right to property *still* ...",
"How long does the House of the People last?"). After those fixes, the 19 questions that
had been flagged were re-run: all 19 cited the expected provision, 17 of 19 had fully
verified citations and 95% of quotes were word for word.

Known weaknesses of the 9B model: on long provisions (Article 371A, the Tenth Schedule) it
sometimes adds details from parts that were not retrieved, and it can misquote a clause
while still citing the right one, which the citation check does not catch. A larger model
(`--provider anthropic`) is the simplest way to reduce both.
