"""Evaluation: does retrieval find the right provision, and are answers faithful to it?

Two runs, both over a hand-written golden set
(``constitution_rag/data/golden_questions.jsonl``):

**Retrieval** (no LLM): for each question, the ranked list of distinct provisions
is compared with the expected ones.

* *Recall@K*: the expected provision is in the top K (for ``match: all``, every
  expected provision is).
* *MRR*: mean reciprocal rank of the first expected provision.
* *Near-miss errors*: a listed confuser (``ART_21A`` when ``ART_21`` was asked
  for, ``ART_39A`` for ``ART_39(a)``) ranks above the expected provision.

It runs as an ablation over modes: BM25 alone, dense alone, plain RRF of the
two, the full hybrid (with the exact-provision boost) and, optionally, hybrid
with the cross-encoder.

**Answers** (needs the LLM): the full pipeline answers each question and is
scored on

* *verified citations*: every citation resolved to a retrieved provision;
* *cites the expected provision* (and how often it cites only a confuser);
* *refusals*: unanswerable questions refused, answerable ones not;
* *quote fidelity*: every quoted passage of four or more words appears word for
  word in the retrieved text;
* *faithfulness* (optional judge): each cited claim is put to the model with
  only the text it cites, and must come back SUPPORTED.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from constitution_rag.generator import LLMProvider
from constitution_rag.pipeline import ConstitutionQA
from constitution_rag.retriever import HybridRetriever
from constitution_rag.schemas import GroundedAnswer, RetrievalHit

__all__ = [
    "MODES",
    "AnswerReport",
    "AnswerResult",
    "GoldenQuestion",
    "RetrievalReport",
    "check_golden",
    "check_quotes",
    "evaluate_answers",
    "evaluate_retrieval",
    "hit_rank",
    "judge_claims",
    "load_golden",
    "provision_ranking",
    "report_markdown",
    "save_reports",
]

DEFAULT_KS = (1, 3, 5, 10)

# --------------------------------------------------------------------------- #
# Golden set
# --------------------------------------------------------------------------- #


class GoldenQuestion(BaseModel):
    id: str
    category: str
    question: str
    expected: list[str] = Field(default_factory=list, description="Provision keys.")
    match: Literal["any", "all"] = "any"
    confusers: list[str] = Field(
        default_factory=list, description="Near misses that must not outrank the expected."
    )
    answerable: bool = True
    note: str = ""


def load_golden(path: str | Path | None = None) -> list[GoldenQuestion]:
    """The bundled golden set, or a JSONL file of the same shape."""
    if path is None:
        text = (
            resources.files("constitution_rag")
            .joinpath("data/golden_questions.jsonl")
            .read_text(encoding="utf-8")
        )
    else:
        text = Path(path).read_text(encoding="utf-8")
    return [GoldenQuestion.model_validate_json(line) for line in text.splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #

# Each mode is a set of RetrieverConfig overrides.
MODES: dict[str, dict[str, bool]] = {
    "bm25": {"use_dense": False, "boosts": False},
    "dense": {"use_bm25": False, "boosts": False},
    "rrf": {"boosts": False},
    "hybrid": {},
    "hybrid+rerank": {},
}


def provision_ranking(hits: Iterable[RetrievalHit]) -> list[str]:
    """Distinct provisions in rank order (a split Article counts once)."""
    return list(dict.fromkeys(h.chunk.metadata.article_number for h in hits))


def hit_rank(ranking: Sequence[str], expected: Sequence[str], match: str = "any") -> int | None:
    """1-based rank at which the question is satisfied, or ``None``."""
    ranks = [ranking.index(e) + 1 for e in expected if e in ranking]
    if not ranks:
        return None
    if match == "all":
        # Needing two provisions, ranks 1 and 2 are a perfect result: score it as rank 1.
        needed = len(set(expected))
        return max(ranks) - (needed - 1) if len(ranks) == needed else None
    return min(ranks)


def confuser_above(
    ranking: Sequence[str], expected: Sequence[str], confusers: Sequence[str]
) -> bool:
    """Does a near miss rank above the first expected provision (or appear without it)?"""
    first_expected = min((ranking.index(e) for e in expected if e in ranking), default=None)
    for c in confusers:
        if c in ranking and (first_expected is None or ranking.index(c) < first_expected):
            return True
    return False


class RetrievalFailure(BaseModel):
    id: str
    question: str
    expected: list[str]
    got: list[str]
    confuser_above: bool = False


class RetrievalReport(BaseModel):
    mode: str
    n: int
    ks: list[int]
    recall: dict[int, float]
    mrr: float
    near_miss_errors: int
    near_miss_total: int
    by_category: dict[str, dict[int, float]]
    failures: list[RetrievalFailure] = Field(default_factory=list)
    seconds: float = 0.0


def evaluate_retrieval(
    retriever: HybridRetriever,
    questions: Sequence[GoldenQuestion],
    mode: str = "hybrid",
    ks: Sequence[int] = DEFAULT_KS,
) -> RetrievalReport:
    """Score one retrieval mode. The retriever's config is restored afterwards."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {', '.join(MODES)}")
    if mode in ("dense", "rrf", "hybrid+rerank") and retriever.dense is None:
        raise ValueError(f"mode {mode!r} needs the dense index")
    if mode == "hybrid+rerank" and retriever.reranker is None:
        raise ValueError("mode 'hybrid+rerank' needs a reranker")

    base_config, base_reranker = retriever.config, retriever.reranker
    kmax = max(ks)
    retriever.config = replace(
        base_config, candidates=max(base_config.candidates, kmax * 4), **MODES[mode]
    )
    if mode != "hybrid+rerank":
        retriever.reranker = None
    ranks: list[int | None] = []
    cats: dict[str, list[int | None]] = defaultdict(list)
    near_errors = near_total = 0
    failures: list[RetrievalFailure] = []
    start = time.perf_counter()
    try:
        scored = [q for q in questions if q.answerable and q.expected]
        for q in scored:
            hits = retriever.retrieve(q.question, kmax * 3)
            ranking = provision_ranking(hits)[:kmax]
            rank = hit_rank(ranking, q.expected, q.match)
            ranks.append(rank)
            cats[q.category].append(rank)
            above = bool(q.confusers) and confuser_above(ranking, q.expected, q.confusers)
            if q.confusers:
                near_total += 1
                near_errors += above
            if rank != 1 or above:
                failures.append(
                    RetrievalFailure(
                        id=q.id,
                        question=q.question,
                        expected=q.expected,
                        got=ranking[:5],
                        confuser_above=above,
                    )
                )
    finally:
        retriever.config, retriever.reranker = base_config, base_reranker

    def recall(rs: list[int | None], k: int) -> float:
        return sum(1 for r in rs if r is not None and r <= k) / len(rs) if rs else 0.0

    return RetrievalReport(
        mode=mode,
        n=len(ranks),
        ks=list(ks),
        recall={k: recall(ranks, k) for k in ks},
        mrr=sum(1.0 / r for r in ranks if r) / len(ranks) if ranks else 0.0,
        near_miss_errors=near_errors,
        near_miss_total=near_total,
        by_category={c: {k: recall(rs, k) for k in ks} for c, rs in sorted(cats.items())},
        failures=failures,
        seconds=time.perf_counter() - start,
    )


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #

# Quotes pair up left to right, so a short quoted term ("House") can't pull the text
# between two quotations into a false match. Newlines end a quote.
_QUOTE_RE = re.compile(r"[\"“]([^\"“”\n]{1,600})[\"”]")
_ELLIPSIS_RE = re.compile(r"\.{3}|…")
_CITE_RE = re.compile(r"\s*\[(?:Article|Preamble|[A-Z][a-z]+ Schedule|Schedule)[^\]]*\]")


def _norm(text: str) -> str:
    """Lower-case words only: drops amendment brackets, footnote markers and punctuation."""
    text = re.sub(r"\b\d+\[", " ", text)  # footnote marker glued to a bracket: "2[unity"
    return " ".join(re.findall(r"[a-z]+|\d+", text.lower()))


def check_quotes(answer: str, sources: Iterable[str]) -> tuple[int, int, list[str]]:
    """Quoted passages of 4+ words: ``(checked, found verbatim, the ones not found)``."""
    haystack = " ".join(_norm(s) for s in sources)
    checked = found = 0
    missing: list[str] = []
    for m in _QUOTE_RE.finditer(answer):
        quote = m.group(1).strip()
        # A quote may elide text ("The President shall... constitute a Council") or carry
        # a citation the model inserted: each remaining fragment must appear verbatim.
        fragments = [
            words
            for part in _ELLIPSIS_RE.split(quote)
            if len((words := _norm(_CITE_RE.sub(" ", part))).split()) >= 4
        ]
        if not fragments:
            continue  # short phrases ("Money Bills") are names, not quotations
        checked += 1
        if all(f in haystack for f in fragments):
            found += 1
        else:
            missing.append(quote)
    return checked, found, missing


JUDGE_SYSTEM = (
    "You check one claim against source text from the Constitution of India. "
    "Reply with exactly one word: SUPPORTED if the source text states or directly "
    "implies the claim, otherwise UNSUPPORTED."
)


def _claims(answer: str) -> list[tuple[str, list[str]]]:
    """Cited sentences or bullets of the text section, with the citations they carry."""
    body = re.split(
        r"^\s*(?:#{1,6}\s*|\*\*)\s*case law\b", answer, flags=re.IGNORECASE | re.MULTILINE
    )[0]
    out: list[tuple[str, list[str]]] = []
    for line in body.splitlines():
        for sentence in re.split(r"(?<=[.!?\]])\s+(?=[A-Z*\-])", line.strip()):
            cites = re.findall(r"\[[^\]]+\]", sentence)
            cites = [c for c in cites if _CITE_RE.match(" " + c)]
            text = _CITE_RE.sub("", sentence).strip(" *-•")
            if cites and len(text.split()) >= 4:
                out.append((text, cites))
    return out


def judge_claims(answer: GroundedAnswer, judge: LLMProvider) -> tuple[int, int, list[str]]:
    """Put each cited claim to ``judge`` with the text it cites.

    Returns ``(claims judged, supported, unsupported claims)``.
    """
    by_citation: dict[str, list[str]] = defaultdict(list)
    for c in answer.citations:
        for h in answer.hits:
            if h.chunk.metadata.article_number == c.provision:
                by_citation[c.text].append(h.chunk.text)
    judged = supported = 0
    unsupported: list[str] = []
    for claim, cites in _claims(answer.answer):
        source = "\n\n".join(t for c in cites for t in by_citation.get(c, []))[:6000]
        if not source:
            continue
        reply = judge.chat(
            JUDGE_SYSTEM, [{"role": "user", "content": f"SOURCE:\n{source}\n\nCLAIM: {claim}"}]
        )
        judged += 1
        verdict = reply.strip().upper()
        if "UNSUPPORTED" not in verdict and "SUPPORTED" in verdict:
            supported += 1
        else:
            unsupported.append(claim)
    return judged, supported, unsupported


class AnswerResult(BaseModel):
    id: str
    category: str
    question: str
    answer: str
    verified: bool
    refused: bool
    answerable: bool
    cites_expected: bool | None = None  # None for unanswerable questions
    confuser_only: bool = False
    quotes_checked: int = 0
    quotes_found: int = 0
    quotes_missing: list[str] = Field(default_factory=list)
    claims_judged: int = 0
    claims_supported: int = 0
    unsupported_claims: list[str] = Field(default_factory=list)
    retrieved: list[str] = Field(default_factory=list)
    cited: list[str] = Field(default_factory=list)
    seconds: float = 0.0
    error: str = ""

    @property
    def refusal_correct(self) -> bool:
        return self.refused != self.answerable


class AnswerReport(BaseModel):
    model: str
    n: int
    verified_rate: float
    refusal_accuracy: float
    false_refusals: int
    missed_refusals: int
    citation_hit_rate: float
    confuser_rate: float
    quote_fidelity: float | None
    faithfulness: float | None
    mean_seconds: float
    by_category: dict[str, dict[str, float]]
    results: list[AnswerResult]


def _rate(num: float, den: float) -> float:
    return num / den if den else 0.0


def score_answer(
    q: GoldenQuestion, ans: GroundedAnswer, judge: LLMProvider | None = None
) -> AnswerResult:
    cited = list(dict.fromkeys(c.provision for c in ans.citations))
    sources = [h.chunk.text for h in ans.hits if h.chunk.metadata.article_number in cited]
    checked, found, missing = check_quotes(ans.answer, sources or [h.chunk.text for h in ans.hits])
    judged = supported = 0
    unsupported: list[str] = []
    if judge is not None and not ans.refused:
        judged, supported, unsupported = judge_claims(ans, judge)
    hit = bool(set(cited) & set(q.expected)) if q.answerable and q.expected else None
    return AnswerResult(
        id=q.id,
        category=q.category,
        question=q.question,
        answer=ans.answer,
        verified=ans.verified,
        refused=ans.refused,
        answerable=q.answerable,
        cites_expected=hit,
        confuser_only=bool(set(cited) & set(q.confusers)) and not hit,
        quotes_checked=checked,
        quotes_found=found,
        quotes_missing=missing,
        claims_judged=judged,
        claims_supported=supported,
        unsupported_claims=unsupported,
        retrieved=provision_ranking(ans.hits),
        cited=cited,
    )


def evaluate_answers(
    qa: ConstitutionQA,
    questions: Sequence[GoldenQuestion],
    judge: LLMProvider | None = None,
    progress: Callable[[int, int, AnswerResult], None] | None = None,
) -> AnswerReport:
    results: list[AnswerResult] = []
    for i, q in enumerate(questions, start=1):
        start = time.perf_counter()
        try:
            res = score_answer(q, qa.ask(q.question), judge)
        except Exception as exc:  # one failed call must not sink a long run
            res = AnswerResult(
                id=q.id,
                category=q.category,
                question=q.question,
                answer="",
                verified=False,
                refused=False,
                answerable=q.answerable,
                cites_expected=False if q.answerable else None,
                error=f"{exc.__class__.__name__}: {exc}",
            )
        res.seconds = time.perf_counter() - start
        results.append(res)
        if progress:
            progress(i, len(questions), res)
    return summarize_answers(results, qa.generator.provider.name)


def summarize_answers(results: Sequence[AnswerResult], model: str = "") -> AnswerReport:
    answerable = [r for r in results if r.answerable]
    attempted = [r for r in answerable if not r.refused and not r.error]
    quotes = sum(r.quotes_checked for r in results)
    judged = sum(r.claims_judged for r in results)

    def cat_stats(rs: list[AnswerResult]) -> dict[str, float]:
        ans = [r for r in rs if r.answerable]
        return {
            "n": float(len(rs)),
            "verified": _rate(sum(r.verified for r in rs), len(rs)),
            "refusal_correct": _rate(sum(r.refusal_correct for r in rs), len(rs)),
            "cites_expected": _rate(sum(bool(r.cites_expected) for r in ans), len(ans)),
        }

    cats: dict[str, list[AnswerResult]] = defaultdict(list)
    for r in results:
        cats[r.category].append(r)
    return AnswerReport(
        model=model,
        n=len(results),
        verified_rate=_rate(sum(r.verified for r in results), len(results)),
        refusal_accuracy=_rate(sum(r.refusal_correct for r in results), len(results)),
        false_refusals=sum(1 for r in answerable if r.refused),
        missed_refusals=sum(1 for r in results if not r.answerable and not r.refused),
        citation_hit_rate=_rate(sum(bool(r.cites_expected) for r in attempted), len(attempted)),
        confuser_rate=_rate(sum(r.confuser_only for r in attempted), len(attempted)),
        quote_fidelity=_rate(sum(r.quotes_found for r in results), quotes) if quotes else None,
        faithfulness=_rate(sum(r.claims_supported for r in results), judged) if judged else None,
        mean_seconds=_rate(sum(r.seconds for r in results), len(results)),
        by_category={c: cat_stats(rs) for c, rs in sorted(cats.items())},
        results=list(results),
    )


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def report_markdown(
    retrieval: Sequence[RetrievalReport] = (), answers: AnswerReport | None = None
) -> str:
    lines: list[str] = []
    if retrieval:
        ks = retrieval[0].ks
        lines += [
            "## Retrieval",
            "",
            f"{retrieval[0].n} answerable questions. Recall@K counts distinct provisions.",
            "",
            "| Mode | " + " | ".join(f"R@{k}" for k in ks) + " | MRR | Near-miss errors |",
            "|---|" + "---|" * len(ks) + "---|---|",
        ]
        for rep in retrieval:
            lines.append(
                f"| {rep.mode} | "
                + " | ".join(_pct(rep.recall[k]) for k in ks)
                + f" | {rep.mrr:.2f} | {rep.near_miss_errors}/{rep.near_miss_total} |"
            )
        best = retrieval[-1]
        lines += [
            "",
            f"### By category ({best.mode})",
            "",
            "| Category | " + " | ".join(f"R@{k}" for k in ks) + " |",
            "|---|" + "---|" * len(ks),
        ]
        for cat, rec in best.by_category.items():
            lines.append(f"| {cat} | " + " | ".join(_pct(rec[k]) for k in ks) + " |")
        if best.failures:
            lines += ["", f"### Not ranked first ({best.mode})", ""]
            for f in best.failures:
                flag = " (near miss ranked above)" if f.confuser_above else ""
                lines.append(
                    f"- `{f.id}` {f.question} expected {', '.join(f.expected)}, "
                    f"got {', '.join(f.got) or 'nothing'}{flag}"
                )
    if answers:
        a = answers
        lines += [
            "",
            "## Answers",
            "",
            f"{a.n} questions, model `{a.model}`, {a.mean_seconds:.1f} s per answer on average.",
            "",
            "| Metric | Score |",
            "|---|---|",
            f"| Citations verified | {_pct(a.verified_rate)} |",
            f"| Cites the expected provision | {_pct(a.citation_hit_rate)} |",
            f"| Cites only a near miss | {_pct(a.confuser_rate)} |",
            f"| Refusals correct | {_pct(a.refusal_accuracy)} "
            f"({a.false_refusals} wrongly refused, {a.missed_refusals} not refused) |",
            f"| Quotes found word for word | {_pct(a.quote_fidelity)} |",
            f"| Claims supported by cited text (judge) | {_pct(a.faithfulness)} |",
            "",
            "| Category | n | Verified | Refusal correct | Cites expected |",
            "|---|---|---|---|---|",
        ]
        for cat, s in a.by_category.items():
            lines.append(
                f"| {cat} | {int(s['n'])} | {_pct(s['verified'])} | "
                f"{_pct(s['refusal_correct'])} | {_pct(s['cites_expected'])} |"
            )
        problems = [
            r
            for r in a.results
            if r.error
            or not r.verified
            or not r.refusal_correct
            or r.cites_expected is False
            or r.quotes_missing
            or r.unsupported_claims
        ]
        if problems:
            lines += ["", "### Answers to look at", ""]
            for r in problems:
                why = []
                if r.error:
                    why.append(f"error: {r.error}")
                elif not r.verified:
                    why.append("citations not verified")
                if not r.refusal_correct:
                    why.append("refused" if r.refused else "should have refused")
                if r.cites_expected is False and not r.refused:
                    why.append(f"cited {', '.join(r.cited) or 'nothing'}")
                if r.quotes_missing:
                    why.append(f"{len(r.quotes_missing)} quote(s) not in the text")
                if r.unsupported_claims:
                    why.append(f"{len(r.unsupported_claims)} unsupported claim(s)")
                lines.append(f"- `{r.id}` {r.question}: {'; '.join(why)}")
    return "\n".join(lines).strip() + "\n"


def save_reports(
    out_dir: str | Path,
    retrieval: Sequence[RetrievalReport] = (),
    answers: AnswerReport | None = None,
) -> Path:
    """Write ``report.md`` and ``report.json`` into a timestamped folder."""
    folder = Path(out_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.md").write_text(report_markdown(retrieval, answers), encoding="utf-8")
    data = {
        "retrieval": [r.model_dump(mode="json") for r in retrieval],
        "answers": answers.model_dump(mode="json") if answers else None,
    }
    (folder / "report.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return folder


def check_golden(questions: Sequence[GoldenQuestion], known: Iterable[str]) -> list[str]:
    """Problems with a golden set: unknown provisions, duplicate ids."""
    known_set = set(known)
    problems: list[str] = []
    seen: set[str] = set()
    for q in questions:
        if q.id in seen:
            problems.append(f"duplicate id {q.id}")
        seen.add(q.id)
        if q.answerable and not q.expected:
            problems.append(f"{q.id}: answerable but no expected provision")
        for key in q.expected + q.confusers:
            if key not in known_set:
                problems.append(f"{q.id}: unknown provision {key}")
    return problems
