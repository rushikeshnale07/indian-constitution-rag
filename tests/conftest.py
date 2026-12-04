"""Shared fixtures.

``sample_doc`` parses a small hand-made excerpt that mimics the layout of the
official edition. ``full_doc`` parses the real document when it is available
(``data/raw/constitution_of_india.pdf`` or ``.txt``, or ``$CRAG_SOURCE``);
tests that need it are skipped otherwise, since the source is not committed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from constitution_rag.parser import ParsedConstitution, load_pages, parse_constitution

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "sample_constitution.txt"


def _full_source() -> Path | None:
    env = os.environ.get("CRAG_SOURCE")
    if env and Path(env).exists():
        return Path(env)
    for name in ("constitution_of_india.pdf", "constitution_of_india.txt"):
        candidate = ROOT / "data" / "raw" / name
        if candidate.exists():
            return candidate
    return None


@pytest.fixture(scope="session")
def sample_doc() -> ParsedConstitution:
    return parse_constitution(load_pages(FIXTURE), source=FIXTURE.name)


@pytest.fixture(scope="session")
def full_doc() -> ParsedConstitution:
    source = _full_source()
    if source is None:
        pytest.skip("Full Constitution source not found in data/raw/ (set CRAG_SOURCE)")
    if source.suffix == ".pdf":
        pytest.importorskip("pymupdf")
    return parse_constitution(load_pages(source), source=source.name)
