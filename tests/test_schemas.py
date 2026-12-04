"""Validation rules of the shared pydantic models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from constitution_rag.schemas import (
    AmendmentNote,
    Chunk,
    ChunkMetadata,
    ProvisionStatus,
)


def test_metadata_normalizes_part() -> None:
    meta = ChunkMetadata(part="Part IVA", article_number="ART_51A")
    assert meta.part == "PART_IVA"


def test_metadata_rejects_non_canonical_article_number() -> None:
    with pytest.raises(ValidationError):
        ChunkMetadata(article_number="Article 21A")


@pytest.mark.parametrize("key", ["ART_21A", "ART_19", "SCHED_7_LIST_1", "PREAMBLE", "ART_243ZG"])
def test_metadata_accepts_canonical_keys(key: str) -> None:
    assert ChunkMetadata(article_number=key).article_number == key


def test_repealed_status() -> None:
    meta = ChunkMetadata(
        part="Part III",
        article_number="ART_31",
        status=ProvisionStatus.OMITTED,
        amendment_history=[
            AmendmentNote(
                action="omitted",
                amendment="44",
                raw_text="Omitted by the Constitution (Forty-fourth Amendment) Act, 1978",
            )
        ],
    )
    assert not meta.is_in_force
    assert meta.amendment_history[0].amendment == "AMEND_44"


def test_chunk_round_trip() -> None:
    chunk = Chunk(
        chunk_id="ART_21A__0",
        text="21A. Right to education.—The State shall provide free and compulsory education...",
        metadata=ChunkMetadata(
            part="PART_III", article_number="ART_21A", article_title="Right to education"
        ),
    )
    assert Chunk.model_validate_json(chunk.model_dump_json()) == chunk
