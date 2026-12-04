"""The ``crag`` command line, run on the sample excerpt without a dense model or an LLM."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

pytest.importorskip("rank_bm25")

from constitution_rag import cli  # noqa: E402
from constitution_rag.chunker import chunk_constitution  # noqa: E402
from constitution_rag.parser import ParsedConstitution  # noqa: E402


@pytest.fixture()
def processed(
    sample_doc: ParsedConstitution, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    out = tmp_path / "processed"
    out.mkdir()
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for c in chunk_constitution(sample_doc):
            fh.write(c.model_dump_json() + "\n")
    monkeypatch.setenv("CRAG_PROCESSED_DIR", str(out))
    monkeypatch.setenv("CRAG_INDEX_DIR", str(tmp_path / "index"))
    return out


def test_search(processed: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["search", "Is 21A different from Article 21?", "--no-dense", "-k", "3"]) == 0
    out = capsys.readouterr().out
    assert "query cites: ART_21A, ART_21" in out
    assert out.index("Article 21A") < out.index("Article 21 ")


def test_search_json(processed: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["search", "Article 39(a)", "--no-dense", "-k", "2", "--json"])
    hits = json.loads(capsys.readouterr().out)
    assert hits[0]["chunk"]["metadata"]["article_number"] == "ART_39"


class FakeLLM:
    name = "fake"

    def chat(self, system: str, messages: Sequence[dict[str, str]]) -> str:
        return "Free legal aid [Article 39A, Part IV]."


def test_ask(
    processed: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "provider_from_settings", lambda s: FakeLLM())
    assert cli.main(["ask", "What does Article 39A say?", "--no-dense", "--sources"]) == 0
    out = capsys.readouterr().out
    assert "Free legal aid [Article 39A, Part IV]." in out
    assert "citations verified" in out and "Article 39A" in out


def test_missing_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CRAG_PROCESSED_DIR", str(tmp_path))
    assert cli.main(["search", "Article 21", "--no-dense"]) == 1
    assert "constitution_rag.ingest" in capsys.readouterr().err
