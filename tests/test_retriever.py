"""Hybrid retrieval on the sample excerpt, with a stand-in embedder."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import pytest

pytest.importorskip("rank_bm25")
pytest.importorskip("snowballstemmer")

from constitution_rag.chunker import chunk_constitution  # noqa: E402
from constitution_rag.parser import ParsedConstitution  # noqa: E402
from constitution_rag.retriever import (  # noqa: E402
    HybridRetriever,
    InMemoryDenseIndex,
    LegalTokenizer,
    RetrieverConfig,
    analyze_query,
    build_dense_index,
    expand_query,
    metadata_identifier_tokens,
    reciprocal_rank_fusion,
)
from constitution_rag.schemas import Chunk  # noqa: E402


class HashEmbedder:
    """Bag of stemmed words hashed into 128 dimensions: deterministic, offline."""

    name = "hash-embedder"

    def __init__(self) -> None:
        self.tok = LegalTokenizer()

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * 128
        for w in self.tok.words(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 128] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class ReverseReranker:
    """Prefers shorter passages, to prove exact matches stay pinned."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [-float(len(text)) for _, text in pairs]


@pytest.fixture(scope="module")
def chunks(sample_doc: ParsedConstitution) -> list[Chunk]:
    return chunk_constitution(sample_doc)


@pytest.fixture(scope="module")
def bm25_only(chunks: list[Chunk]) -> HybridRetriever:
    return HybridRetriever(chunks)


@pytest.fixture(scope="module")
def hybrid(chunks: list[Chunk]) -> HybridRetriever:
    embedder = HashEmbedder()
    index = InMemoryDenseIndex()
    build_dense_index(chunks, embedder, index)
    return HybridRetriever(chunks, embedder=embedder, dense=index)


def top(r: HybridRetriever, q: str, k: int = 3, **kw: object) -> list[str]:
    return [h.chunk.metadata.article_number for h in r.retrieve(q, k, **kw)]  # type: ignore[arg-type]


# -- tokenizer -------------------------------------------------------------- #


def test_tokenizer_keeps_suffix_and_clause_distinct() -> None:
    tok = LegalTokenizer()
    assert "art_21a" in tok.query("Article 21A") and "art_21" not in tok.query("Article 21A")
    assert "art_21" in tok.query("Article 21") and "art_21a" not in tok.query("Article 21")
    q = tok.query("what is 19(1)(a)")
    assert {"art_19", "art_19_1", "art_19_1_a"} <= set(q)


def test_tokenizer_drops_generic_words_but_keeps_negation() -> None:
    tok = LegalTokenizer()
    words = tok.words("The Article says no person shall not be deprived")
    assert "articl" not in words and "no" in words and "not" in words


def test_query_synonyms_map_to_constitutional_wording() -> None:
    assert "house of the people" in expand_query("dissolve the Lok Sabha")
    assert "council of states" in expand_query("Rajya Sabha members")
    assert expand_query("Article 21") == "Article 21"


def test_metadata_tokens(chunks: list[Chunk]) -> None:
    art19 = next(c for c in chunks if c.metadata.article_number == "ART_19")
    toks = metadata_identifier_tokens(art19)
    assert {"art_19", "art_19_1_a", "part_iii"} <= set(toks)
    union = next(c for c in chunks if c.metadata.article_number == "SCHED_7_LIST_1")
    assert "sched_7_list_1_entry_2a" in metadata_identifier_tokens(union)


# -- fusion and query analysis --------------------------------------------- #


def test_rrf_rewards_agreement() -> None:
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert scores["a"] == scores["b"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["a"] > scores["c"] > 0 and scores["a"] > scores["d"]


def test_analyze_query(bm25_only: HybridRetriever) -> None:
    qa = bm25_only.analyze(
        "Is 21A different from Article 21? See 19(1)(a), Part IVA, 44th Amendment"
    )
    assert qa.provisions[:3] == ["ART_21A", "ART_21", "ART_19"]
    assert qa.clauses == {"ART_19": ["1(a)"]}
    assert qa.parts == ["PART_IVA"] and qa.amendments == ["AMEND_44"]
    assert not qa.historical
    assert analyze_query("Was Article 31 repealed?").historical


def test_analyze_ignores_unknown_articles(bm25_only: HybridRetriever) -> None:
    assert bm25_only.analyze("What about Article 999?").provisions == []


# -- near misses -------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["bm25_only", "hybrid"])
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What does Article 21A say?", "ART_21A"),
        ("Art. 21-A", "ART_21A"),
        ("Article 21", "ART_21"),
        ("Article 39A", "ART_39A"),
        ("Article 39(a)", "ART_39"),
        ("what is 39(a)", "ART_39"),
        ("freedom of speech under 19(1)(a)", "ART_19"),
        ("Entry 2A of List I", "SCHED_7_LIST_1"),
        ("State List", "SCHED_7_LIST_2"),
        ("the Preamble", "PREAMBLE"),
    ],
)
def test_named_provision_ranks_first(
    name: str, query: str, expected: str, request: pytest.FixtureRequest
) -> None:
    retriever: HybridRetriever = request.getfixturevalue(name)
    hits = retriever.retrieve(query, 3)
    assert hits[0].chunk.metadata.article_number == expected
    assert hits[0].exact_match_boost


def test_near_miss_is_not_boosted(hybrid: HybridRetriever) -> None:
    hits = hybrid.retrieve("Article 21A", 5)
    boosted = {h.chunk.metadata.article_number for h in hits if h.exact_match_boost}
    assert boosted == {"ART_21A"}
    hits = hybrid.retrieve("Article 39(a)", 5)
    assert hits[0].chunk.metadata.article_number == "ART_39"
    assert "ART_39A" not in {h.chunk.metadata.article_number for h in hits if h.exact_match_boost}


def test_both_named_provisions_lead(hybrid: HybridRetriever) -> None:
    assert set(top(hybrid, "Is 21A different from Article 21?", 2)) == {"ART_21A", "ART_21"}


def test_semantic_query_without_numbers(hybrid: HybridRetriever) -> None:
    assert top(hybrid, "free legal aid and equal justice", 1) == ["ART_39A"]
    assert top(hybrid, "duty to develop scientific temper", 1) == ["ART_51A"]


# -- in-force handling ---------------------------------------------------------- #


def test_omitted_provisions_are_demoted(hybrid: HybridRetriever) -> None:
    hits = hybrid.retrieve("compulsory acquisition of property", 8)
    ranked = [h.chunk.metadata.article_number for h in hits]
    assert "ART_31" in ranked  # still findable
    default = next(h.score for h in hits if h.chunk.metadata.article_number == "ART_31")
    hist = hybrid.retrieve("history of compulsory acquisition of property before repeal", 8)
    historical = next(h.score for h in hist if h.chunk.metadata.article_number == "ART_31")
    assert historical > default


def test_exclude_inactive(hybrid: HybridRetriever) -> None:
    hits = hybrid.retrieve("compulsory acquisition of property", 8, include_inactive=False)
    assert all(h.chunk.metadata.is_in_force for h in hits)


def test_named_omitted_provision_still_returned(hybrid: HybridRetriever) -> None:
    hits = hybrid.retrieve("Article 31", 3, include_inactive=False)
    assert hits[0].chunk.metadata.article_number == "ART_31"


def test_metadata_filter(hybrid: HybridRetriever) -> None:
    hits = hybrid.retrieve("rights", 5, where={"part": "PART_III"})
    assert hits and all(h.chunk.metadata.part == "PART_III" for h in hits)


def test_amendment_query_lifts_amended_provisions(hybrid: HybridRetriever) -> None:
    ranked = top(hybrid, "What did the 86th Amendment change?", 2)
    assert ranked[0] == "ART_21A"


# -- reranker ------------------------------------------------------------------ #


def test_reranker_keeps_exact_matches_pinned(chunks: list[Chunk]) -> None:
    r = HybridRetriever(chunks, reranker=ReverseReranker(), config=RetrieverConfig(rerank_top=10))
    hits = r.retrieve("Article 19 freedom", 5)
    assert hits[0].chunk.metadata.article_number == "ART_19"
    rest = [h.rerank_score for h in hits[1:]]
    assert all(s is not None for s in rest)
    assert rest == sorted(rest, reverse=True)  # type: ignore[type-var]


# -- ChromaDB --------------------------------------------------------------------- #


def test_chroma_index_roundtrip(chunks: list[Chunk], tmp_path: object) -> None:
    pytest.importorskip("chromadb")
    from constitution_rag.retriever import ChromaDenseIndex

    embedder = HashEmbedder()
    index = ChromaDenseIndex(str(tmp_path), collection="test_constitution")
    assert build_dense_index(chunks, embedder, index) == len(chunks)
    assert index.count() == len(chunks)
    found = index.search(embedder.embed_query("free legal aid"), 3)
    assert found[0][0].startswith("ART_39A")
    filtered = index.search(embedder.embed_query("rights"), 3, where={"part": "PART_III"})
    assert all(cid.startswith(("ART_19", "ART_21", "ART_31")) for cid, _ in filtered)
    build_dense_index(chunks, embedder, index)  # rebuild replaces, not duplicates
    assert index.count() == len(chunks)
    r = HybridRetriever(chunks, embedder=embedder, dense=index)
    assert r.retrieve("Article 21A", 1)[0].chunk.metadata.article_number == "ART_21A"
