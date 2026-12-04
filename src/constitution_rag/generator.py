"""Grounded answer generation with checked citations.

The model sees only the retrieved passages, each labelled with the exact
citation to use (``[Article 21A, Part III]``). Its answer is then checked:

* every bracketed citation is parsed with the normalizer and matched against the
  retrieved provisions, their Part, and the clauses or entries they contain;
* formatting slips are fixed in code (``[Art. 21-A]`` becomes
  ``[Article 21A, Part III]``, ``[Source 2]`` becomes that source's citation);
* anything else (a provision that was not retrieved, a clause that does not
  exist, an answer with no citations) gets one repair pass, after which
  citations that still fail are removed and reported.

Bare constitutional text is kept apart from case law: case law appears only when
asked for, under its own heading, and is never cited as if it were the text.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from constitution_rag.config import Settings
from constitution_rag.normalizer import RefKind, extract_references
from constitution_rag.schemas import (
    Chunk,
    Citation,
    CitationIssue,
    GroundedAnswer,
    ProvisionStatus,
    RetrievalHit,
)

__all__ = [
    "AnthropicProvider",
    "CitationCheck",
    "GroundedGenerator",
    "LLMError",
    "LLMProvider",
    "NOT_FOUND",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "ProvisionInfo",
    "check_citations",
    "provider_from_settings",
    "provision_index",
    "wants_case_law",
]

NOT_FOUND = "The retrieved provisions do not answer this question."
CASE_LAW_HEADING = "### Case law (general knowledge, not from the sources)"

# --------------------------------------------------------------------------- #
# Provision catalogue
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ProvisionInfo:
    """What the citation checker needs to know about one provision."""

    key: str
    citation: str  # "Article 21A", "Seventh Schedule, List I (Union List)"
    part: str | None  # "PART_III"
    status: ProvisionStatus
    clauses: frozenset[str]

    @property
    def in_force(self) -> bool:
        return self.status is ProvisionStatus.ACTIVE


def provision_index(chunks: Iterable[Chunk]) -> dict[str, ProvisionInfo]:
    """Merge the chunks of each provision into one :class:`ProvisionInfo`."""
    acc: dict[str, tuple[Chunk, set[str]]] = {}
    for c in chunks:
        key = c.metadata.article_number
        first, clauses = acc.setdefault(key, (c, set()))
        clauses.update(c.metadata.clauses_present)
    return {
        key: ProvisionInfo(
            key=key,
            citation=first.metadata.citation or key,
            part=first.metadata.part,
            status=first.metadata.status,
            clauses=frozenset(clauses),
        )
        for key, (first, clauses) in acc.items()
    }


def _clause_suffix(clause: str) -> str:
    """``"1(a)"`` -> ``"(1)(a)"``; ``"a"`` -> ``"(a)"``."""
    head = clause.split("(", 1)[0]
    rest = clause[len(head) :]
    return (f"({head})" if head else "") + rest


def format_citation(info: ProvisionInfo, clause: str | None = None) -> str:
    """Canonical bracketed citation for a provision (and optional clause or entry)."""
    if info.key.startswith("ART_"):
        label = f"Article {info.key.removeprefix('ART_')}" + (
            _clause_suffix(clause) if clause else ""
        )
        if info.part:
            label += f", Part {info.part.removeprefix('PART_')}"
    else:
        label = re.sub(r"\s*\([^()]*\)$", "", info.citation)  # drop "(Union List)"
        if clause:
            label += f", Entry {clause}" if "_LIST_" in info.key else f", paragraph {clause}"
    return f"[{label}]"


def _clause_known(clause: str, present: frozenset[str]) -> bool:
    """Is ``clause`` (``"1(a)"``) one of ``present``, or covered by it?

    ``19(1)`` is known when ``1(a)`` is listed. ``19(1)(a)`` is known when only
    ``1`` is listed (its sub-clauses were not itemised), but ``19(1)(z)`` is not
    when ``1(a)`` to ``1(g)`` are.
    """
    if clause in present or any(p.startswith(clause + "(") for p in present):
        return True
    return any(
        clause.startswith(p + "(") and not any(q.startswith(p + "(") for q in present)
        for p in present
    )


# --------------------------------------------------------------------------- #
# Citation checking
# --------------------------------------------------------------------------- #

_BRACKET_RE = re.compile(r"\[([^\[\]\n]{2,240})\]")
_CITE_START_RE = re.compile(
    r"^\s*(?:Art(?:icle)?s?\b\.?|Preamble\b|Sch(?:edule)?\b|"
    r"[A-Z][a-z]+(?:-[a-z]+)?\s+Schedule\b|Entry\b|List\b)",
    re.IGNORECASE,
)
# Citations written without brackets, as **Article 72(1)(c), Part V** or
# (Article 85, Part V): only the full "Article N, Part P" form is taken, so prose
# mentioning an Article is left alone.
_LOOSE_ARTICLE = r"Art(?:icle|\.)\s+\d{1,3}[A-Z]{0,2}(?:\([0-9a-z]{1,5}\))*,\s*Part\s+[IVXL]+[A-D]?"
_LOOSE_CITE_RE = re.compile(rf"\*\*({_LOOSE_ARTICLE})\*\*|\(({_LOOSE_ARTICLE})\)")
_SOURCE_REF_RE = re.compile(r"\[(?:S|Source)\s*(\d{1,2})\]", re.IGNORECASE)
_CASE_LAW_RE = re.compile(r"^\s*(?:#{1,6}\s*|\*\*)\s*case law\b", re.IGNORECASE | re.MULTILINE)
_REFUSAL_RE = re.compile(
    r"(?:retrieved|provided) (?:provisions|sources|passages) do not (?:answer|address|cover)",
    re.IGNORECASE,
)


@dataclass
class _Resolved:
    info: ProvisionInfo
    clause: str | None


@dataclass
class CitationCheck:
    """Result of checking one answer against its sources."""

    text: str  # answer with valid citations rewritten in canonical form
    citations: list[Citation] = field(default_factory=list)
    issues: list[CitationIssue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    refused: bool = False
    uncited_passages: int = 0

    @property
    def ok(self) -> bool:
        return not self.issues and (self.refused or bool(self.citations))


def _resolve_segment(
    segment: str,
    provisions: Mapping[str, ProvisionInfo],
    in_context: set[str],
    warnings: list[str],
) -> tuple[list[_Resolved], list[CitationIssue]]:
    """Resolve one ``;``-separated piece of a bracket, e.g. ``Article 19(1)(a), Part III``."""
    raw = segment.strip()
    if re.fullmatch(r"preamble", raw, re.IGNORECASE):
        info = provisions.get("PREAMBLE")
        if info is None:
            return [], [CitationIssue(citation=raw, problem="unknown_provision")]
        if "PREAMBLE" not in in_context:
            return [], [CitationIssue(citation=raw, problem="not_in_sources")]
        return [_Resolved(info, None)], []

    refs = extract_references(raw)
    stated_part = next((r.canonical_key for r in refs if r.kind is RefKind.PART), None)
    targets: list[tuple[str, str | None]] = []
    schedule_refs = [r for r in refs if r.kind is RefKind.SCHEDULE]
    # "Seventh Schedule, List I (Union List), Entry 97" yields both the List and
    # the Entry: keep the most specific.
    if schedule_refs:
        best = max(schedule_refs, key=lambda r: (r.entry is not None, r.list_number is not None))
        if best.list_number is not None:
            targets.append((f"SCHED_{best.schedule}_LIST_{best.list_number}", best.entry))
        else:
            para = re.search(r"\bpara(?:graph)?\.?\s*(\d+[A-Z]?)", raw, re.IGNORECASE)
            targets.append((f"SCHED_{best.schedule}", para.group(1) if para else None))
    for r in refs:
        if r.kind is RefKind.ARTICLE:
            targets.append((r.canonical_key, r.clause or None))
    if not targets and re.search(r"\bArt(?:icle)?s?\.?\s*\d", raw, re.IGNORECASE):
        return [], [
            CitationIssue(
                citation=raw,
                problem="unknown_provision",
                detail="No such Article in the Constitution.",
            )
        ]
    if not targets:
        return [], [
            CitationIssue(
                citation=raw, problem="malformed", detail="No Article, Schedule or Preamble found."
            )
        ]

    resolved: list[_Resolved] = []
    issues: list[CitationIssue] = []
    for key, clause in targets:
        info = provisions.get(key)
        if info is None:
            issues.append(
                CitationIssue(
                    citation=raw,
                    problem="unknown_provision",
                    detail=f"{key} is not in the Constitution.",
                )
            )
            continue
        if key not in in_context:
            issues.append(
                CitationIssue(
                    citation=raw,
                    problem="not_in_sources",
                    detail=f"{info.citation} was not among the retrieved sources.",
                )
            )
            continue
        if clause and not _clause_known(clause, info.clauses):
            label = "entry" if "_LIST_" in key else "clause"
            issues.append(
                CitationIssue(
                    citation=raw,
                    problem="unknown_clause",
                    detail=f"{info.citation} has no {label} {clause}.",
                )
            )
            continue
        if stated_part and key.startswith("ART_") and info.part and stated_part != info.part:
            warnings.append(
                f"Corrected the Part in [{raw}]: {info.citation} is in "
                f"Part {info.part.removeprefix('PART_')}."
            )
        resolved.append(_Resolved(info, clause))
    return resolved, issues


def _split_case_law(answer: str) -> tuple[str, str]:
    m = _CASE_LAW_RE.search(answer)
    return (answer[: m.start()], answer[m.start() :]) if m else (answer, "")


def check_citations(
    answer: str,
    hits: Sequence[RetrievalHit],
    provisions: Mapping[str, ProvisionInfo],
    *,
    drop_invalid: bool = False,
) -> CitationCheck:
    """Check and canonicalize the citations in ``answer``.

    Only the part before a case-law heading is checked: that section is the
    answer from the text. With ``drop_invalid`` citations that fail are removed
    from the text (they are still reported in ``issues``).
    """
    sources = [h.chunk.metadata.article_number for h in hits]
    in_context = set(sources)
    body, case_law = _split_case_law(answer)
    warnings: list[str] = []
    issues: list[CitationIssue] = []
    citations: dict[str, Citation] = {}

    def source_ref(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if 1 <= n <= len(sources) and sources[n - 1] in provisions:
            return format_citation(provisions[sources[n - 1]])
        return m.group(0)

    body = _SOURCE_REF_RE.sub(source_ref, body)
    body = _LOOSE_CITE_RE.sub(lambda m: f"[{m.group(1) or m.group(2)}]", body)

    def rewrite(m: re.Match[str]) -> str:
        inner = m.group(1)
        if not _CITE_START_RE.match(inner):
            return m.group(0)  # quoted text such as "[SOVEREIGN SOCIALIST ...]"
        # "Articles 14 and 21, Part III" names two Articles in one segment.
        kept: list[str] = []
        bad: list[str] = []
        for segment in re.split(r";", inner):
            if not segment.strip():
                continue
            resolved, seg_issues = _resolve_segment(segment, provisions, in_context, warnings)
            issues.extend(seg_issues)
            if seg_issues:
                bad.append(segment.strip())
            for r in resolved:
                text = format_citation(r.info, r.clause)
                kept.append(text[1:-1])
                citations.setdefault(
                    text,
                    Citation(
                        text=text,
                        provision=r.info.key,
                        clause=r.clause,
                        in_force=r.info.in_force,
                    ),
                )
        parts = kept + ([] if drop_invalid else bad)
        return f"[{'; '.join(dict.fromkeys(parts))}]" if parts else ""

    body = _BRACKET_RE.sub(rewrite, body)
    if drop_invalid:
        body = re.sub(r"[ \t]+([.,;:])", r"\1", body)
        body = re.sub(r"[ \t]{2,}", " ", body)

    refused = bool(_REFUSAL_RE.search(body)) and not citations
    uncited = 0
    if not refused:
        for line in body.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or len(stripped.split()) < 8:
                continue
            if "[" not in stripped:
                uncited += 1

    for c in citations.values():
        if not c.in_force:
            warnings.append(f"{c.text} is no longer in force.")
    return CitationCheck(
        text=(body + case_law).strip(),
        citations=list(citations.values()),
        issues=issues,
        warnings=list(dict.fromkeys(warnings)),
        refused=refused,
        uncited_passages=uncited,
    )


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #

_CASE_LAW_QUERY_RE = re.compile(
    r"\b(case ?law|judgment|judgement|judicial|supreme court|high court|court (?:held|said|ruled)"
    r"|ruling|precedent|doctrine|interpret\w*|landmark|versus)\b|\s(?:v|vs)\.?\s",
    re.IGNORECASE,
)


def wants_case_law(question: str) -> bool:
    """Does the question ask about judgments or judicial doctrine?"""
    return bool(_CASE_LAW_QUERY_RE.search(question))


SYSTEM_PROMPT = """\
You answer questions about the Constitution of India using only the numbered SOURCES \
in the user's message. They are passages from the official text (Legislative \
Department edition).

Rules:
1. Use only the SOURCES for anything you say about the constitutional text. Do not \
add provisions, numbers, dates or wording from memory.
2. Cite after every claim, in exactly the form on that source's "Cite as" line, \
for example [Article 21A, Part III]. To point at a clause, add it: \
[Article 19(1)(a), Part III]. For a Seventh Schedule entry: \
[Seventh Schedule, List I, Entry 97]. Never cite a provision that is not in the SOURCES.
3. Copy numbers exactly. Article 39A and clause (a) of Article 39 are different \
provisions; so are Article 21 and Article 21A.
4. If a source says OMITTED or REPEALED, say that it is no longer in force, and how \
it was removed if the source says so.
5. Amendment notes (such as "Ins. by the Constitution (Eighty-sixth Amendment) Act, \
2002") may be used to explain when and how a provision changed.
6. If the SOURCES do not answer the question, reply with exactly this sentence and \
nothing else: "{not_found}"
7. {case_law_rule}
8. Be concise. Lead with the direct answer, then the supporting text. Quote short \
phrases where the exact wording matters.\
"""

_CASE_LAW_ALLOWED = (
    "Keep the constitutional text separate from case law. The question asks about "
    "judicial interpretation, so after the answer from the SOURCES you may add a "
    f'section headed "{CASE_LAW_HEADING}" naming leading Supreme Court decisions you '
    "are confident about, with case name and year. Do not put bracket citations in "
    "that section, and never present case law as part of the constitutional text."
)
_CASE_LAW_FORBIDDEN = (
    "Answer from the constitutional text only. Do not discuss court judgments or "
    "doctrines that are not in the SOURCES."
)


def _source_block(n: int, hit: RetrievalHit, info: ProvisionInfo | None) -> str:
    meta = hit.chunk.metadata
    cite = format_citation(info) if info else f"[{meta.citation}]"
    status = "in force" if meta.status is ProvisionStatus.ACTIVE else meta.status.value.upper()
    lines = [f"SOURCE {n}. Cite as: {cite} ({status})", hit.chunk.text.strip()]
    notes = [a.raw_text for a in meta.amendment_history][:6]
    if notes:
        lines.append("Amendment notes: " + " | ".join(notes))
    return "\n".join(lines)


def build_messages(
    question: str, hits: Sequence[RetrievalHit], provisions: Mapping[str, ProvisionInfo]
) -> tuple[str, str]:
    """System prompt and user message for one question."""
    system = SYSTEM_PROMPT.format(
        not_found=NOT_FOUND,
        case_law_rule=_CASE_LAW_ALLOWED if wants_case_law(question) else _CASE_LAW_FORBIDDEN,
    )
    blocks = [
        _source_block(i, h, provisions.get(h.chunk.metadata.article_number))
        for i, h in enumerate(hits, start=1)
    ]
    user = "SOURCES:\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question.strip()}"
    return system, user


def _repair_message(check: CitationCheck, allowed: Sequence[str]) -> str:
    problems = [
        f"- [{i.citation}]: {i.detail or i.problem.replace('_', ' ')}" for i in check.issues
    ]
    if not check.citations and not check.refused:
        problems.append("- The answer has no citations.")
    return (
        "Your answer breaks the citation rules:\n"
        + "\n".join(problems)
        + "\n\nRewrite the whole answer following the rules. The only citations you may "
        "use are: " + ", ".join(allowed) + ". Add a clause in parentheses only if that "
        "clause appears in the source text. Drop any claim the SOURCES do not support. "
        f'If they do not answer the question, reply: "{NOT_FOUND}"'
    )


# --------------------------------------------------------------------------- #
# LLM providers
# --------------------------------------------------------------------------- #


class LLMError(RuntimeError):
    """The language model could not be reached or returned no answer."""


Message = dict[str, str]


class LLMProvider(Protocol):
    name: str

    def chat(self, system: str, messages: Sequence[Message]) -> str: ...


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class OllamaProvider:
    """A local model served by Ollama (``/api/chat``)."""

    def __init__(
        self,
        model: str = "qwen3.5:9b",
        base_url: str = "http://localhost:11434",
        *,
        num_ctx: int = 8192,
        temperature: float = 0.1,
        max_tokens: int = 1500,
        timeout: float = 300.0,
        client: Any = None,
    ) -> None:
        import httpx

        self.model = model
        self.name = f"ollama:{model}"
        self.base_url = base_url.rstrip("/")
        self.options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": max_tokens}
        self._client = client or httpx.Client(timeout=timeout)
        self._think_supported = True

    def available_models(self) -> list[str]:
        import httpx

        try:
            resp = self._client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(self._unreachable()) from exc
        return [m["name"] for m in resp.json().get("models", [])]

    def _unreachable(self) -> str:
        return (
            f"Can't reach Ollama at {self.base_url}. Start it with `ollama serve` "
            "or open the Ollama app."
        )

    def chat(self, system: str, messages: Sequence[Message]) -> str:
        import httpx

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "stream": False,
            "options": self.options,
            "keep_alive": "10m",
        }
        if self._think_supported:
            payload["think"] = False  # qwen3.x: answer directly, no reasoning trace
        try:
            resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(self._unreachable()) from exc
        if resp.status_code == 400 and "think" in resp.text.lower() and self._think_supported:
            self._think_supported = False  # model without a thinking switch
            return self.chat(system, messages)
        if resp.status_code == 404:
            raise LLMError(f"Ollama has no model {self.model!r}. Run `ollama pull {self.model}`.")
        if resp.status_code >= 400:
            raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:300]}")
        content = str(resp.json().get("message", {}).get("content", ""))
        return _THINK_RE.sub("", content).strip()


class OpenAICompatibleProvider:
    """Any ``/chat/completions`` endpoint: LM Studio, llama.cpp server, vLLM, OpenAI."""

    def __init__(
        self,
        model: str,
        base_url: str,
        *,
        api_key: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1500,
        timeout: float = 300.0,
        client: Any = None,
    ) -> None:
        import httpx

        if not model or not base_url:
            raise LLMError("Set CRAG_API_MODEL and CRAG_API_BASE_URL for the openai provider.")
        self.model = model
        self.name = f"openai:{model}"
        self.base_url = base_url.rstrip("/")
        key = api_key or os.environ.get("CRAG_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = client or httpx.Client(timeout=timeout)

    def chat(self, system: str, messages: Sequence[Message]) -> str:
        import httpx

        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        try:
            resp = self._client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=self._headers
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"Can't reach {self.base_url}: {exc}") from exc
        if resp.status_code >= 400:
            raise LLMError(f"API error {resp.status_code}: {resp.text[:300]}")
        choices = resp.json().get("choices") or []
        if not choices:
            raise LLMError("The API returned no choices.")
        return _THINK_RE.sub("", str(choices[0]["message"].get("content") or "")).strip()


class AnthropicProvider:
    """Claude through the official ``anthropic`` SDK.

    Credentials come from the environment (``ANTHROPIC_API_KEY``, or a profile
    from ``ant auth login``). Thinking is adaptive on current models, so depth is
    set with ``effort``; sampling parameters such as temperature are not sent.
    Server-side refusal fallbacks are on.
    """

    DEFAULT_MODEL = "claude-opus-5-5"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        effort: str = "medium",
        max_tokens: int = 16000,
        client: Any = None,
    ) -> None:
        self.model = model or self.DEFAULT_MODEL
        self.name = f"anthropic:{self.model}"
        self.effort = effort
        self.max_tokens = max_tokens
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client

    def chat(self, system: str, messages: Sequence[Message]) -> str:
        import anthropic

        try:
            resp = self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=list(messages),
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as exc:
            raise LLMError(
                "Anthropic rejected the credentials. Run `ant auth login`, or set "
                "ANTHROPIC_API_KEY."
            ) from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"Unknown Anthropic model {self.model!r}.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Anthropic rate limit reached. Try again shortly.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Can't reach the Anthropic API.") from exc
        if resp.stop_reason == "refusal":
            raise LLMError("The model declined to answer this question.")
        return "".join(b.text for b in resp.content if b.type == "text").strip()


def provider_from_settings(settings: Settings | None = None) -> LLMProvider:
    s = settings or Settings.from_env()
    kind = s.llm_provider.lower()
    if kind == "ollama":
        return OllamaProvider(
            s.ollama_model,
            s.ollama_base_url,
            num_ctx=s.ollama_num_ctx,
            temperature=s.temperature,
            max_tokens=s.max_answer_tokens,
        )
    if kind == "openai":
        return OpenAICompatibleProvider(
            s.api_model, s.api_base_url, temperature=s.temperature, max_tokens=s.max_answer_tokens
        )
    if kind == "anthropic":
        return AnthropicProvider(
            s.api_model or AnthropicProvider.DEFAULT_MODEL, effort=s.api_effort
        )
    raise LLMError(f"Unknown llm_provider {s.llm_provider!r}: use ollama, openai or anthropic.")


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #


@dataclass
class GroundedGenerator:
    """Answer from retrieved passages, then check and (once) repair the citations."""

    provider: LLMProvider
    provisions: Mapping[str, ProvisionInfo] | None = None
    repair: bool = True

    def generate(self, question: str, hits: Sequence[RetrievalHit]) -> GroundedAnswer:
        provisions: Mapping[str, ProvisionInfo] = (
            self.provisions
            if self.provisions is not None
            else provision_index(h.chunk for h in hits)
        )
        if not hits:
            return GroundedAnswer(
                question=question, answer=NOT_FOUND, refused=True, model=self.provider.name
            )

        system, user = build_messages(question, hits, provisions)
        messages: list[Message] = [{"role": "user", "content": user}]
        draft = self.provider.chat(system, messages)
        check = check_citations(draft, hits, provisions)
        repaired = False

        if not check.ok and self.repair:
            allowed = list(
                dict.fromkeys(
                    format_citation(provisions[h.chunk.metadata.article_number])
                    for h in hits
                    if h.chunk.metadata.article_number in provisions
                )
            )
            messages += [
                {"role": "assistant", "content": draft},
                {"role": "user", "content": _repair_message(check, allowed)},
            ]
            draft = self.provider.chat(system, messages)
            repaired = True
            check = check_citations(draft, hits, provisions)

        if check.issues:
            final = check_citations(draft, hits, provisions, drop_invalid=True)
            final.issues = check.issues
            check = final

        warnings = list(check.warnings)
        if check.issues:
            warnings.append(
                f"Removed {len(check.issues)} citation(s) not supported by the retrieved sources."
            )
        if not check.citations and not check.refused:
            warnings.append("The answer cites no provision: treat it as unverified.")
        return GroundedAnswer(
            question=question,
            answer=check.text or NOT_FOUND,
            citations=check.citations,
            issues=check.issues,
            warnings=warnings,
            hits=list(hits),
            refused=check.refused,
            repaired=repaired,
            uncited_passages=check.uncited_passages,
            model=self.provider.name,
        )
