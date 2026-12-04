"""Structure-aware chunking of parsed provisions.

Rules:

* One chunk per Article (or the Preamble) when it fits the token budget.
* A longer Article is split at clause boundaries: whole top-level clauses
  ``(1)``, ``(2)`` ... are packed together, then sub-clauses if a single clause
  is still too long, then sentences as a last resort. A chunk never crosses
  an Article boundary.
* Every chunk starts with a header naming the Article, its title, Part and
  Chapter (and status if omitted), so a split chunk still says where it is from.
* Schedules are packed item by item (entries of a Seventh Schedule List,
  paragraphs of the Fifth/Sixth/Tenth Schedules, Acts in the Ninth Schedule).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from constitution_rag.normalizer import part_display_name
from constitution_rag.parser import ParsedConstitution, Provision, Segment
from constitution_rag.schemas import Chunk, ChunkMetadata, ProvisionStatus

__all__ = [
    "DEFAULT_MAX_TOKENS",
    "chunk_constitution",
    "chunk_provision",
    "estimate_tokens",
    "provision_header",
]

#: Leaves headroom under the 512-token limit of bge-base-en-v1.5.
DEFAULT_MAX_TOKENS = 400

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    """Rough WordPiece token count: words and punctuation, plus 10%."""
    return int(len(_TOKEN_RE.findall(text)) * 1.1) + 1


def provision_header(prov: Provision) -> str:
    """One-line context header, e.g.
    ``Article 21A - Right to education | Part III - Fundamental Rights``."""
    head = prov.label
    if prov.title and prov.title not in prov.label:
        head += f" - {prov.title}"
    bits = [head]
    if prov.part:
        bits.append(part_display_name(prov.part))
    if prov.chapter:
        bits.append(prov.chapter)
    if prov.status is not ProvisionStatus.ACTIVE:
        bits.append(f"STATUS: {prov.status.value.upper()} (not in force)")
    if prov.omitted_clauses:
        bits.append("omitted clauses: " + ", ".join(prov.omitted_clauses))
    return " | ".join(bits)


def _groups(segments: list[Segment]) -> list[list[Segment]]:
    """Group segments by top-level clause; unlabelled text joins the current group."""
    groups: list[list[Segment]] = []
    tops: list[str | None] = []
    for seg in segments:
        if groups and (seg.top_level is None or seg.top_level == tops[-1]):
            groups[-1].append(seg)
        else:
            groups.append([seg])
            tops.append(seg.top_level)
    return groups


def _split_long_segment(seg: Segment, budget: int) -> list[Segment]:
    sentences = re.split(r"(?<=[.;:])\s+(?=[A-Z(\[“\"])", seg.text)
    pieces: list[str] = []
    buf = ""
    for sent in sentences:
        candidate = f"{buf} {sent}".strip()
        if buf and estimate_tokens(candidate) > budget:
            pieces.append(buf)
            buf = sent
        else:
            buf = candidate
    if buf:
        pieces.append(buf)
    out: list[str] = []
    for piece in pieces:  # a single over-long sentence: split by words
        words = piece.split()
        while words and estimate_tokens(" ".join(words)) > budget:
            cut = max(1, int(len(words) * budget / estimate_tokens(" ".join(words))))
            out.append(" ".join(words[:cut]))
            words = words[cut:]
        if words:
            out.append(" ".join(words))
    return [seg.model_copy(update={"text": t}) for t in out]


def _pack(units: list[list[Segment]], budget: int) -> list[list[Segment]]:
    """Greedily pack units (lists of segments) into chunks within ``budget``."""
    chunks: list[list[Segment]] = []
    current: list[Segment] = []
    for unit in units:
        unit_tokens = estimate_tokens("\n".join(s.text for s in unit))
        if unit_tokens > budget:
            if current:
                chunks.append(current)
                current = []
            if len(unit) > 1:
                chunks.extend(_pack([[s] for s in unit], budget))
            else:
                chunks.extend([[piece] for piece in _split_long_segment(unit[0], budget)])
            continue
        joined = "\n".join(s.text for s in current + unit)
        if current and estimate_tokens(joined) > budget:
            chunks.append(current)
            current = list(unit)
        else:
            current.extend(unit)
    if current:
        chunks.append(current)
    return chunks


def chunk_provision(prov: Provision, *, max_tokens: int = DEFAULT_MAX_TOKENS) -> list[Chunk]:
    """Split one provision into chunks that each fit ``max_tokens``."""
    header = provision_header(prov)
    budget = max(64, max_tokens - estimate_tokens(header) - 12)
    if not prov.segments:
        return []
    if estimate_tokens(prov.text) <= budget:
        parts = [prov.segments]
    else:
        units = (
            _groups(prov.segments) if prov.key.startswith("ART_") else [[s] for s in prov.segments]
        )
        parts = _pack(units, budget)

    chunks: list[Chunk] = []
    total = len(parts)
    for i, segs in enumerate(parts):
        labels: dict[str, None] = {}
        for s in segs:
            if s.label:
                labels.setdefault(s.label, None)
        head = header if total == 1 else f"{header} | part {i + 1} of {total}"
        text = head + "\n" + "\n".join(s.text for s in segs)
        meta = ChunkMetadata(
            part=prov.part,
            part_title=prov.part_title,
            chapter=prov.chapter,
            article_number=prov.key,
            article_title=prov.title,
            citation=prov.label,
            clauses_present=list(labels),
            omitted_clauses=[c for c in prov.omitted_clauses if c in labels or total == 1],
            amendment_history=prov.amendment_history,
            status=prov.status,
            is_split=total > 1,
            split_index=i,
            source_pages=sorted({p for s in segs for p in s.pages}),
        )
        chunks.append(Chunk(chunk_id=f"{prov.key}__{i}", text=text, metadata=meta))
    return chunks


def chunk_constitution(
    doc: ParsedConstitution | Iterable[Provision], *, max_tokens: int = DEFAULT_MAX_TOKENS
) -> list[Chunk]:
    provisions = doc.provisions if isinstance(doc, ParsedConstitution) else list(doc)
    out: list[Chunk] = []
    for prov in provisions:
        out.extend(chunk_provision(prov, max_tokens=max_tokens))
    return out
