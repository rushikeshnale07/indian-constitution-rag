"""Evaluation metrics, the golden set, and both runners on the sample excerpt."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

pytest.importorskip("rank_bm25")

from constitution_rag.chunker import chunk_constitution  # noqa: E402
from constitution_rag.evaluation import (  # noqa: E402
    GoldenQuestion,
    check_golden,
    check_quotes,
    confuser_above,
    evaluate_answers,
    evaluate_retrieval,
    hit_rank,
    judge_claims,
    load_golden,
    report_markdown,
    save_reports,
    summarize_answers,
)
from constitution_rag.generator import GroundedGenerator, provision_index  # noqa: E402
from constitution_rag.parser import ParsedConstitution  # noqa: E402
from constitution_rag.pipeline import ConstitutionQA  # noqa: E402
from constitution_rag.retriever import (  # noqa: E402
    Embedder,
    HybridRetriever,
    InMemoryDenseIndex,
    build_dense_index,
)
from constitution_rag.schemas import Chunk  # noqa: E402

SAMPLE_GOLDEN = [
    GoldenQuestion(
        id="n1",
        category="near_miss",
        question="What does Article 21 protect?",
        expected=["ART_21"],
        confusers=["ART_21A"],
    ),
    GoldenQuestion(
        id="n2",
        category="near_miss",
        question="What is Article 39(a)?",
        expected=["ART_39"],
        confusers=["ART_39A"],
    ),
    GoldenQuestion(
        id="n3",
        category="near_miss",
        question="Is 21A different from Article 21?",
        expected=["ART_21A", "ART_21"],
        match="all",
    ),
    GoldenQuestion(
        id="s1",
        category="semantic",
        question="free legal aid and equal justice",
        expected=["ART_39A"],
    ),
    GoldenQuestion(
        id="u1",
        category="unanswerable",
        question="What is the capital of France?",
        answerable=False,
    ),
]


@pytest.fixture(scope="module")
def chunks(sample_doc: ParsedConstitution) -> list[Chunk]:
    return chunk_constitution(sample_doc)


@pytest.fixture()
def retriever(chunks: list[Chunk], hash_embedder: Embedder) -> HybridRetriever:
    embedder = hash_embedder
    index = InMemoryDenseIndex()
    build_dense_index(chunks, embedder, index)
    return HybridRetriever(chunks, embedder=embedder, dense=index)


# -- metrics ------------------------------------------------------------------------ #


def test_hit_rank() -> None:
    ranking = ["ART_21A", "ART_21", "ART_14"]
    assert hit_rank(ranking, ["ART_21"]) == 2
    assert hit_rank(ranking, ["ART_14", "ART_21A"]) == 1
    assert hit_rank(ranking, ["ART_32"]) is None
    assert hit_rank(ranking, ["ART_21A", "ART_21"], "all") == 1  # both in the top 2
    assert hit_rank(ranking, ["ART_21A", "ART_14"], "all") == 2
    assert hit_rank(ranking, ["ART_21A", "ART_32"], "all") is None


def test_confuser_above() -> None:
    assert confuser_above(["ART_21A", "ART_21"], ["ART_21"], ["ART_21A"])
    assert not confuser_above(["ART_21", "ART_21A"], ["ART_21"], ["ART_21A"])
    assert confuser_above(["ART_21A"], ["ART_21"], ["ART_21A"])  # expected missing
    assert not confuser_above(["ART_14"], ["ART_21"], ["ART_21A"])


def test_check_quotes() -> None:
    source = "1[21A. Right to education.\\nThe State shall provide free and compulsory education"
    answer = (
        'It says "The State shall provide free and compulsory education" and '
        '"the State must build schools everywhere" but "Money Bills" is a name.'
    )
    checked, found, missing = check_quotes(answer, [source])
    assert (checked, found) == (2, 1)
    assert missing == ["the State must build schools everywhere"]


# -- golden set ---------------------------------------------------------------------- #


def test_bundled_golden_set_is_well_formed() -> None:
    qs = load_golden()
    assert len(qs) >= 80
    assert {q.category for q in qs} >= {
        "named",
        "near_miss",
        "clause",
        "schedule",
        "semantic",
        "amendment",
        "inactive",
        "unanswerable",
    }
    assert len({q.id for q in qs}) == len(qs)
    assert all(q.expected for q in qs if q.answerable)
    assert all(not q.expected for q in qs if not q.answerable)


def test_golden_provisions_exist(full_doc: ParsedConstitution) -> None:
    known = {c.metadata.article_number for c in chunk_constitution(full_doc)}
    assert check_golden(load_golden(), known) == []


def test_check_golden_reports_problems() -> None:
    qs = [
        GoldenQuestion(id="a", category="x", question="q", expected=["ART_999"]),
        GoldenQuestion(id="a", category="x", question="q"),
    ]
    problems = check_golden(qs, {"ART_21"})
    assert "duplicate id a" in problems
    assert any("unknown provision ART_999" in p for p in problems)
    assert any("no expected provision" in p for p in problems)


# -- retrieval runner ------------------------------------------------------------------ #


def test_evaluate_retrieval_modes(retriever: HybridRetriever) -> None:
    original = retriever.config
    hybrid = evaluate_retrieval(retriever, SAMPLE_GOLDEN, "hybrid", ks=(1, 3))
    assert hybrid.n == 4  # the unanswerable question is skipped
    assert hybrid.recall[1] == 1.0 and hybrid.mrr == 1.0
    assert hybrid.near_miss_errors == 0 and hybrid.near_miss_total == 2
    assert retriever.config is original  # restored
    dense = evaluate_retrieval(retriever, SAMPLE_GOLDEN, "dense", ks=(1, 3))
    assert dense.recall[1] <= hybrid.recall[1]
    with pytest.raises(ValueError):
        evaluate_retrieval(retriever, SAMPLE_GOLDEN, "hybrid+rerank")
    with pytest.raises(ValueError):
        evaluate_retrieval(retriever, SAMPLE_GOLDEN, "nope")


def test_dense_mode_needs_an_index(chunks: list[Chunk]) -> None:
    with pytest.raises(ValueError, match="dense index"):
        evaluate_retrieval(HybridRetriever(chunks), SAMPLE_GOLDEN, "dense")


# -- answer runner --------------------------------------------------------------------- #


class RuleLLM:
    """Answers from the first source, refuses France, and judges by keyword overlap."""

    name = "rule"

    def chat(self, system: str, messages: Sequence[dict[str, str]]) -> str:
        user = messages[-1]["content"]
        if system.startswith("You check one claim"):
            return "UNSUPPORTED" if "planet" in user else "SUPPORTED"
        if "France" in user:
            return "The retrieved provisions do not answer this question."
        cite = user.split("Cite as: ", 1)[1].split(" (", 1)[0]
        return (
            f"The provision answers this question directly {cite}. It also covers a planet {cite}."
        )


def test_evaluate_answers_end_to_end(retriever: HybridRetriever) -> None:
    qa = ConstitutionQA.build(retriever, RuleLLM())
    seen: list[str] = []
    report = evaluate_answers(
        qa, SAMPLE_GOLDEN, judge=RuleLLM(), progress=lambda i, n, r: seen.append(r.id)
    )
    assert seen == [q.id for q in SAMPLE_GOLDEN]
    assert report.n == 5 and report.verified_rate == 1.0
    assert report.refusal_accuracy == 1.0 and report.missed_refusals == 0
    assert report.citation_hit_rate == 1.0
    assert report.faithfulness == 0.5  # every answer has one planet claim
    by_id = {r.id: r for r in report.results}
    assert by_id["u1"].refused and by_id["u1"].cites_expected is None
    assert by_id["n1"].cited == ["ART_21"]
    md = report_markdown([], report)
    assert "Claims supported by cited text (judge) | 50%" in md


def test_errors_are_recorded_not_raised(retriever: HybridRetriever) -> None:
    class Broken:
        name = "broken"

        def chat(self, system: str, messages: Sequence[dict[str, str]]) -> str:
            raise RuntimeError("down")

    report = evaluate_answers(ConstitutionQA.build(retriever, Broken()), SAMPLE_GOLDEN[:1])
    assert report.results[0].error == "RuntimeError: down"


def test_judge_skips_uncited_text(chunks: list[Chunk]) -> None:
    gen = GroundedGenerator(RuleLLM(), provision_index(chunks))
    hits = HybridRetriever(chunks).retrieve("Article 21A", 1)
    ans = gen.generate("What is Article 21A?", hits)
    judged, supported, unsupported = judge_claims(ans, RuleLLM())
    assert judged == 2 and supported == 1 and "planet" in unsupported[0]


def test_reports_are_saved(tmp_path: Path, retriever: HybridRetriever) -> None:
    r = evaluate_retrieval(retriever, SAMPLE_GOLDEN, "hybrid", ks=(1, 3))
    folder = save_reports(tmp_path, [r], summarize_answers([], "none"))
    md = (folder / "report.md").read_text()
    assert "| hybrid | 100% | 100% | 1.00 | 0/2 |" in md
    assert (folder / "report.json").exists()


def test_check_quotes_handles_ellipses_citations_and_short_terms() -> None:
    source = (
        "1[279A. Goods and Services Tax Council.—(1) The President shall, within sixty days, "
        "by order, constitute a Council to be called the Goods and Services Tax Council. "
        "rights conferred by 2[article 14 or] article 19"
    )
    answer = (
        '"The President shall... constitute a Council to be called the Goods and Services '
        'Tax Council." **"House"** means either House of Parliament [Tenth Schedule]. '
        '**"legislature party"** refers to a group. "or takes away any of the rights '
        'conferred by [Article 14, Part III]"'
    )
    checked, found, missing = check_quotes(answer, [source])
    assert (checked, found) == (2, 1)
    assert missing == ["or takes away any of the rights conferred by [Article 14, Part III]"]
