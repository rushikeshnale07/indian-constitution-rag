"""Command line: parse the Constitution and write chunks for indexing.

    python -m constitution_rag.ingest data/raw/constitution_of_india.pdf

Writes ``chunks.jsonl`` (one :class:`~constitution_rag.schemas.Chunk` per line),
``provisions.json`` (the parsed structure) and ``catalog.json`` (every canonical
provision key, used later to validate Article numbers typed in queries).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from constitution_rag.chunker import DEFAULT_MAX_TOKENS, chunk_constitution, estimate_tokens
from constitution_rag.config import Settings
from constitution_rag.parser import ParsedConstitution, load_pages, parse_constitution
from constitution_rag.schemas import Chunk, ProvisionStatus


def _default_source(settings: Settings) -> Path | None:
    if settings.raw_pdf.exists():
        return settings.raw_pdf
    raw_dir = settings.data_dir / "raw"
    for pattern in ("*.pdf", "*.txt"):
        found = sorted(raw_dir.glob(pattern))
        if found:
            return found[0]
    return None


def run(source: Path, out_dir: Path, max_tokens: int) -> tuple[ParsedConstitution, list[Chunk]]:
    doc = parse_constitution(load_pages(source), source=source.name)
    chunks = chunk_constitution(doc, max_tokens=max_tokens)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")
    (out_dir / "provisions.json").write_text(doc.model_dump_json(indent=1), encoding="utf-8")
    catalog = {
        "provisions": [p.key for p in doc.provisions],
        "inactive": [p.key for p in doc.provisions if p.status is not ProvisionStatus.ACTIVE],
    }
    (out_dir / "catalog.json").write_text(json.dumps(catalog, indent=1), encoding="utf-8")
    return doc, chunks


def summary(doc: ParsedConstitution, chunks: list[Chunk]) -> str:
    kinds = Counter(p.key.split("_")[0] for p in doc.provisions)
    inactive = [p.key for p in doc.provisions if p.status is not ProvisionStatus.ACTIVE]
    split = {c.metadata.article_number for c in chunks if c.metadata.is_split}
    sizes = [estimate_tokens(c.text) for c in chunks]
    lines = [
        f"Source:            {doc.source}",
        f"Articles:          {kinds['ART']}  (omitted/repealed: {len(inactive)})",
        f"Schedules/Lists:   {kinds['SCHED']}",
        f"Footnotes:         {len(doc.footnotes)}  (unattached: {len(doc.unattached_footnotes)})",
        f"Chunks:            {len(chunks)}  (provisions split by clause: {len(split)})",
        f"Chunk tokens:      max {max(sizes)}, mean {sum(sizes) // len(sizes)}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = Settings.from_env()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "source", nargs="?", type=Path, help="PDF or extracted .txt of the Constitution"
    )
    ap.add_argument("--out", type=Path, default=settings.processed_dir)
    ap.add_argument(
        "--max-tokens", type=int, default=min(settings.max_chunk_tokens, DEFAULT_MAX_TOKENS)
    )
    args = ap.parse_args(argv)

    source = args.source or _default_source(settings)
    if source is None or not source.exists():
        print("No source found. Put the PDF in data/raw/ or pass its path.", file=sys.stderr)
        return 2
    doc, chunks = run(source, args.out, args.max_tokens)
    print(summary(doc, chunks))
    print(f"Wrote {args.out / 'chunks.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
