"""Chunker tests: Article-bounded chunks, clause-level splits, inherited headers."""

from __future__ import annotations

from collections import Counter

from constitution_rag.chunker import (
    chunk_constitution,
    chunk_provision,
    estimate_tokens,
    provision_header,
)
from constitution_rag.parser import ParsedConstitution, Provision, Segment
from constitution_rag.schemas import ProvisionStatus


def _long_article(n_clauses: int = 8, words: int = 120) -> Provision:
    segs = [
        Segment(label=None, top_level=None, text="19. Protection of certain rights.", pages=[9])
    ]
    for i in range(1, n_clauses + 1):
        segs.append(
            Segment(
                label=str(i), top_level=str(i), text=f"({i}) " + "word " * words, pages=[9 + i // 3]
            )
        )
        segs.append(
            Segment(
                label=f"{i}(a)", top_level=str(i), text="(a) sub-clause text;", pages=[9 + i // 3]
            )
        )
    return Provision(
        key="ART_19",
        label="Article 19",
        title="Protection of certain rights",
        part="PART_III",
        part_title="Fundamental Rights",
        segments=segs,
    )


def test_short_article_is_one_chunk(sample_doc: ParsedConstitution) -> None:
    chunks = chunk_provision(sample_doc.get("ART_21A"))
    assert len(chunks) == 1
    c = chunks[0]
    assert c.chunk_id == "ART_21A__0"
    assert c.text.startswith(
        "Article 21A - Right to education | Part III - Fundamental Rights | Right to Freedom\n"
    )
    assert c.metadata.article_number == "ART_21A"
    assert c.metadata.citation == "Article 21A"
    assert not c.metadata.is_split


def test_long_article_split_on_clause_boundaries() -> None:
    chunks = chunk_provision(_long_article(), max_tokens=300)
    assert len(chunks) > 1
    seen: list[str] = []
    for i, c in enumerate(chunks):
        assert estimate_tokens(c.text) <= 300
        assert c.text.startswith("Article 19 - Protection of certain rights | Part III")
        assert f"part {i + 1} of {len(chunks)}" in c.text.split("\n")[0]
        assert c.metadata.is_split and c.metadata.split_index == i
        tops = {label.split("(")[0] for label in c.metadata.clauses_present}
        seen.extend(sorted(tops, key=int))
    # Each clause lands in exactly one chunk, with its sub-clauses.
    assert seen == [str(i) for i in range(1, 9)]


def test_oversized_single_clause_is_split_by_sentence() -> None:
    long_text = "(1) " + " ".join(f"Sentence number {i} is here." for i in range(200))
    prov = Provision(
        key="ART_366",
        label="Article 366",
        title="Definitions",
        segments=[Segment(label="1", top_level="1", text=long_text)],
    )
    chunks = chunk_provision(prov, max_tokens=200)
    assert len(chunks) > 3
    assert all(estimate_tokens(c.text) <= 200 for c in chunks)
    assert all(c.metadata.clauses_present == ["1"] for c in chunks)


def test_omitted_status_in_header(sample_doc: ParsedConstitution) -> None:
    header = provision_header(sample_doc.get("ART_31"))
    assert "STATUS: OMITTED (not in force)" in header
    assert "omitted clauses: 1(f)" in provision_header(sample_doc.get("ART_19"))
    meta = chunk_provision(sample_doc.get("ART_31"))[0].metadata
    assert meta.status is ProvisionStatus.OMITTED and not meta.is_in_force


def test_schedule_chunks_list_entries(sample_doc: ParsedConstitution) -> None:
    chunk = chunk_provision(sample_doc.get("SCHED_7_LIST_1"))[0]
    assert chunk.metadata.article_number == "SCHED_7_LIST_1"
    assert chunk.metadata.clauses_present == ["1", "2", "2A", "3"]
    assert chunk.text.startswith("Seventh Schedule, List I (Union List)\n")


def test_chunk_ids_unique(sample_doc: ParsedConstitution) -> None:
    chunks = chunk_constitution(sample_doc)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


class TestFullDocument:
    def test_chunks_fit_budget_and_never_cross_articles(self, full_doc: ParsedConstitution) -> None:
        chunks = chunk_constitution(full_doc, max_tokens=400)
        assert all(estimate_tokens(c.text) <= 400 for c in chunks)
        for c in chunks:
            # The text after the header belongs to exactly the provision in metadata.
            assert c.chunk_id.startswith(c.metadata.article_number + "__")
        per_article = Counter(c.metadata.article_number for c in chunks)
        assert per_article["ART_21A"] == 1
        assert per_article["ART_366"] > 1  # Definitions is long and must be split

    def test_split_chunks_keep_header(self, full_doc: ParsedConstitution) -> None:
        for c in chunk_constitution(full_doc):
            if c.metadata.article_number == "ART_19":
                assert c.text.startswith("Article 19 - Protection of certain rights regarding")
