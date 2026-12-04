"""Pydantic models shared by every phase: chunks, their metadata, and retrieval hits."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from constitution_rag.normalizer import normalize_amendment, normalize_part

_PROVISION_KEY_RE = re.compile(
    r"^(?:ART_\d{1,3}[A-Z]{0,2}"
    r"|SCHED_\d{1,2}(?:_LIST_[1-3])?(?:_ENTRY_\d{1,3}[A-Z]?)?"
    r"|PREAMBLE)$"
)


class ProvisionStatus(StrEnum):
    """Whether the text of a provision is current law."""

    ACTIVE = "active"
    REPEALED = "repealed"
    OMITTED = "omitted"


class AmendmentNote(BaseModel):
    """One footnote describing how a provision was changed."""

    model_config = ConfigDict(frozen=True)

    action: Literal["inserted", "substituted", "omitted", "repealed", "renumbered", "amended"]
    amendment: str | None = Field(
        default=None, description="Canonical amendment key, e.g. AMEND_44."
    )
    effective_date: str | None = Field(default=None, description="ISO date if stated.")
    raw_text: str = Field(description="Footnote text exactly as it appears in the source.")

    @field_validator("amendment")
    @classmethod
    def _canonical_amendment(cls, v: str | None) -> str | None:
        return None if v is None else normalize_amendment(v.removeprefix("AMEND_"))


class ChunkMetadata(BaseModel):
    """Legal lineage of a chunk. Every field is filterable in the vector store."""

    part: str | None = Field(default=None, description="Canonical Part key, e.g. PART_III.")
    part_title: str | None = None
    chapter: str | None = None
    article_number: str = Field(description="ART_21A, SCHED_7_LIST_1, PREAMBLE, ...")
    article_title: str | None = Field(default=None, description="Marginal heading.")
    citation: str = Field(default="", description='Human citation, e.g. "Article 21A".')
    clauses_present: list[str] = Field(
        default_factory=list,
        description='Clause labels (["1", "1(a)"]) or, for Schedules, item/entry numbers.',
    )
    omitted_clauses: list[str] = Field(
        default_factory=list, description='Clauses whose text was omitted, e.g. ["1(f)"].'
    )
    amendment_history: list[AmendmentNote] = Field(default_factory=list)
    status: ProvisionStatus = ProvisionStatus.ACTIVE
    is_split: bool = Field(default=False, description="True when a long Article was split.")
    split_index: int = 0
    source_pages: list[int] = Field(default_factory=list)

    @field_validator("part")
    @classmethod
    def _canonical_part(cls, v: str | None) -> str | None:
        return None if v is None else normalize_part(v)

    @field_validator("article_number")
    @classmethod
    def _canonical_provision(cls, v: str) -> str:
        if not _PROVISION_KEY_RE.match(v):
            raise ValueError(f"article_number must be a canonical key, got {v!r}")
        return v

    @property
    def is_in_force(self) -> bool:
        return self.status is ProvisionStatus.ACTIVE


class Chunk(BaseModel):
    """A retrievable unit of constitutional text."""

    chunk_id: str = Field(description="Stable id, e.g. ART_19__2.")
    text: str = Field(min_length=1)
    metadata: ChunkMetadata


class RetrievalHit(BaseModel):
    """A chunk returned by retrieval, with the scores that ranked it."""

    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
    exact_match_boost: bool = False


class Citation(BaseModel):
    """A citation the model wrote, resolved to a provision in the sources."""

    text: str = Field(description='Canonical form, e.g. "[Article 19(1)(a), Part III]".')
    provision: str = Field(description="Provision key: ART_19, SCHED_7_LIST_1, PREAMBLE.")
    clause: str | None = Field(default=None, description='Clause or entry, e.g. "1(a)", "97".')
    in_force: bool = True


CitationProblem = Literal["not_in_sources", "unknown_provision", "unknown_clause", "malformed"]


class CitationIssue(BaseModel):
    """A citation that could not be matched to the retrieved sources."""

    citation: str = Field(description="The citation as the model wrote it.")
    problem: CitationProblem
    detail: str = ""


class GroundedAnswer(BaseModel):
    """An answer, the sources it was built from, and how well its citations held up."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    issues: list[CitationIssue] = Field(
        default_factory=list, description="Problems left after the repair pass."
    )
    warnings: list[str] = Field(default_factory=list)
    hits: list[RetrievalHit] = Field(default_factory=list)
    refused: bool = Field(default=False, description="The sources did not answer it.")
    repaired: bool = Field(default=False, description="A repair pass was needed.")
    uncited_passages: int = Field(default=0, description="Paragraphs or bullets with no citation.")
    model: str = ""

    @property
    def verified(self) -> bool:
        """Every citation resolved to a retrieved provision, and there is at least one."""
        return not self.issues and (self.refused or bool(self.citations))
