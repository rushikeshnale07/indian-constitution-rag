"""Parse the Legislative Department edition of the Constitution of India.

The parser turns the official text (the PDF itself, or text extracted from it)
into :class:`Provision` objects: the Preamble, every Article, and every
Schedule (the Seventh Schedule split into its three Lists). Each provision
keeps its Part, Chapter, title, clause structure, amendment footnotes and
in-force status.

Layout features of the official edition this module relies on:

* Each page starts with ``"<n> THE CONSTITUTION OF INDIA"`` and a running
  header such as ``"(Part III.—Fundamental Rights)"``; some pages instead carry a
  bare page number at the top or bottom. All of these are removed.
* Footnotes sit at the bottom of each page, numbered from 1 on every page
  (``"1. Ins. by the Constitution (Eighty-sixth Amendment) Act, 2002, s. 2 ..."``),
  plus occasional symbol footnotes (``*`` or a Symbol-font glyph).
* Superscript footnote markers survive extraction either as a line of their
  own (``"2"`` followed by ``"[21A. Right to education.—..."``), inline
  (``"2[unity and integrity of the Nation]"``, ``"2***"``), or glued onto an
  Article number (``"731D."`` is marker 7 + Article 31D).
* Article headings read ``"<number>. <marginal heading>.—<text>"``; omitted
  Articles read ``"31. [Compulsory acquisition of property.].—Omitted by ..."``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from constitution_rag.normalizer import (
    PART_TITLES,
    SCHEDULE_ORDINALS,
    SEVENTH_SCHEDULE_LISTS,
    RefKind,
    clause_label,
    extract_references,
    int_to_roman,
    normalize_part,
    roman_to_int,
)
from constitution_rag.schemas import AmendmentNote, ProvisionStatus

__all__ = [
    "Footnote",
    "ParsedConstitution",
    "Provision",
    "RawPage",
    "Segment",
    "load_pages",
    "load_pages_from_pdf",
    "load_pages_from_text",
    "parse_constitution",
    "parse_footnote",
]

# --------------------------------------------------------------------------- #
# Output models
# --------------------------------------------------------------------------- #


class Segment(BaseModel):
    """A clause, sub-clause or Schedule item: the unit chunks are built from."""

    label: str | None = Field(
        default=None, description='Clause label ("1", "1(a)") or Schedule item ("2A").'
    )
    top_level: str | None = Field(
        default=None, description='Outermost label ("1" for "1(a)"): the split boundary.'
    )
    text: str
    pages: list[int] = Field(default_factory=list)


class Provision(BaseModel):
    """One Article, the Preamble, or one Schedule (or Seventh Schedule List)."""

    key: str = Field(description="Canonical key: ART_21A, PREAMBLE, SCHED_5, SCHED_7_LIST_1.")
    label: str = Field(description='Human citation: "Article 21A", "Seventh Schedule, List I".')
    title: str | None = None
    part: str | None = None
    part_title: str | None = None
    chapter: str | None = None
    status: ProvisionStatus = ProvisionStatus.ACTIVE
    segments: list[Segment] = Field(default_factory=list)
    amendment_history: list[AmendmentNote] = Field(default_factory=list)
    omitted_clauses: list[str] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(s.text for s in self.segments)

    @property
    def clauses_present(self) -> list[str]:
        seen: dict[str, None] = {}
        for s in self.segments:
            if s.label:
                seen.setdefault(s.label, None)
        return list(seen)

    @property
    def source_pages(self) -> list[int]:
        return sorted({p for s in self.segments for p in s.pages})


class Footnote(BaseModel):
    page: int
    marker: str  # "1", "2", ... or "*" for symbol footnotes
    text: str


class ParsedConstitution(BaseModel):
    source: str
    provisions: list[Provision]
    footnotes: list[Footnote] = Field(default_factory=list)
    unattached_footnotes: list[Footnote] = Field(default_factory=list)

    def get(self, key: str) -> Provision:
        for p in self.provisions:
            if p.key == key:
                return p
        raise KeyError(key)

    @property
    def article_keys(self) -> list[str]:
        return [p.key for p in self.provisions if p.key.startswith("ART_")]


# --------------------------------------------------------------------------- #
# Loading pages
# --------------------------------------------------------------------------- #


@dataclass
class RawPage:
    index: int  # 1-based position in the source
    lines: list[str]


_PUA = "\uf000-\uf0ff"  # Symbol-font glyphs used for footnote marks
_PUA_RE = re.compile(f"[{_PUA}]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_PAGE_HEADER_RE = re.compile(r"^(?P<num>\d{1,3})\s+THE CONSTITUTION OF INDIA\s*$")
_PAGE_HEADER_TRAILING_RE = re.compile(r"^THE CONSTITUTION OF INDIA\s+(?P<num>\d{1,3})\s*$")
_BARE_NUMBER_RE = re.compile(r"^\d{1,3}$")


def _clean_line(line: str) -> str:
    line = line.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    line = line.replace("\x02", "-")  # hyphen extracted as a control character
    return re.sub(r"[ \t]+", " ", line).strip()


def load_pages_from_text(text: str) -> list[RawPage]:
    """Split extracted text (one blank line between pages) into pages."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")
    chunks = [c for c in re.split(r"\n[ \t\u00a0]*\n", text) if c.strip()]
    pages: list[list[str]] = []
    for chunk in chunks:
        lines = [_clean_line(line) for line in chunk.split("\n")]
        lines = [line for line in lines if line]
        # A stray blank line between a page's body and its footnotes.
        if pages and lines and _footnote_start(lines[0]) is not None:
            pages[-1].extend(lines)
        else:
            pages.append(lines)
    return [RawPage(index=i, lines=lines) for i, lines in enumerate(pages, start=1)]


def load_pages_from_pdf(path: str | Path) -> list[RawPage]:
    """Read the official PDF with PyMuPDF (``pip install -e ".[ingest]"``)."""
    import pymupdf  # type: ignore[import-not-found, unused-ignore]

    pages: list[RawPage] = []
    with pymupdf.open(str(path)) as doc:  # type: ignore[no-untyped-call, unused-ignore]
        for i, page in enumerate(doc, start=1):
            raw = page.get_text("text", sort=True)
            lines = [_clean_line(line) for line in raw.splitlines()]
            pages.append(RawPage(index=i, lines=[line for line in lines if line]))
    return pages


def load_pages(path: str | Path) -> list[RawPage]:
    """Load a ``.pdf`` with PyMuPDF, or anything else as UTF-8 extracted text."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        return load_pages_from_pdf(p)
    return load_pages_from_text(p.read_text(encoding="utf-8", errors="replace"))


# --------------------------------------------------------------------------- #
# Footnotes
# --------------------------------------------------------------------------- #

_FOOTNOTE_VOCAB = (
    r"(?:Subs?\.|Ins\.|Inserted|Added|Omitted|Rep\.|Repealed|Renumbered|Re-numbered"
    r"|Re-lettered|Relettered|Substituted"
    r"|The\s+(?:words?|brackets?|figures?|letters?|entry|entries|first|second|third|proviso"
    r"|original|portion|explanation)\b"
    r"|Arts?\.|Cls?\.|Sub-cl|Sub-para|Provisos?\b|Entry\b|Entries\b|See\b|Certain\s+words\b"
    r"|Paragraphs?\b|Paras?\.|Pt\.|Original\b|Now\b|In exercise\b|Items?\b|Explanation\b"
    r"|Words\b|Sch\.|Clause\b|Brackets\b|Figures\b|Vide\b|Amended\b|Earlier\b)"
)
_AMENDING_VERB = (
    r"\b(?:ins|subs|omitted|added|renumbered|re-numbered|re-lettered|substituted|inserted"
    r"|rep|repealed|amended)\.?\s+(?:by|vide|ibid|w\.e\.f)"
)
_NUM_FOOTNOTE_RE = re.compile(r"^(?P<n>\d{1,2})(?P<dot>\.?)\s*(?P<text>\S.*)$")
_SYMBOL_FOOTNOTE_RE = re.compile(rf"^(?:[{_PUA}]|\*)\s*(?P<text>[A-Z0-9“\"].*)$")


def _footnote_start(line: str) -> tuple[str, str] | None:
    """``(marker, text)`` if ``line`` opens a footnote, else ``None``."""
    m = _NUM_FOOTNOTE_RE.match(line)
    if m:
        text = m.group("text")
        if re.match(_FOOTNOTE_VOCAB, text):
            return m.group("n"), text
        looks_like_heading = ".—" in text[:200] or text.startswith("[")
        if (
            m.group("dot")
            and int(m.group("n")) <= 20
            and not looks_like_heading
            and re.search(_AMENDING_VERB, text, re.IGNORECASE)
        ):
            return m.group("n"), text
        return None
    m = _SYMBOL_FOOTNOTE_RE.match(line)
    if m and not line.startswith("* *"):
        return "*", m.group("text")
    return None


_STRAY_FRAGMENT_RE = re.compile(r"^\((?:w\.(?:r\.)?e\.f\.|date yet)[^()]*\)\.?$")
_CONTINUATION_RE = re.compile(
    r"^(?:\(w\.(?:r\.)?e\.f|\(date|\(with\b|[a-z]|Act\b|Amendment\)|ss?\.\s|Sch\.|ibid|\d{4}\b|[\u201c\"])"
)


def _footnote_complete(text: str) -> bool:
    if re.search(r"\b(?:s|ss|cl|cls|art|arts|Sch|No|pp?)\.$", text):
        return False
    return text.endswith(".")


def _split_top_footnotes(lines: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Footnotes that extraction placed above the body (seen on some pages).

    The block ends at the first complete footnote followed by a line that is
    neither another footnote nor a continuation.
    """
    notes: list[list[str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        start = _footnote_start(line)
        if start is not None and (not notes or _footnote_complete(notes[-1][1])):
            notes.append([start[0], start[1]])
        elif notes and (not _footnote_complete(notes[-1][1]) or _CONTINUATION_RE.match(line)):
            notes[-1][1] = _join_wrapped(notes[-1][1], line)
        else:
            break
        i += 1
    return list(lines[i:]), [(m, t) for m, t in notes]


def _split_footnotes(lines: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split a page into body lines and ``(marker, text)`` footnotes.

    Footnotes normally form the trailing run that starts at the first footnote-
    looking line from which numbered footnotes keep counting up by one. On some
    pages extraction puts them above the body instead, sometimes after a
    stray fragment such as ``"(date yet to be / notified)."``.
    """
    lead = 0
    while (
        lead < min(2, len(lines))
        and _footnote_start(lines[lead]) is None
        and (_CONTINUATION_RE.match(lines[lead]) or lines[lead].startswith("("))
        and not re.match(r"^\[?\(\d", lines[lead])
    ):
        lead += 1
    if (
        lead < len(lines)
        and _footnote_start(lines[lead]) is not None
        and (lead == 0 or lead < len(lines) - 1)
    ):
        body, top = _split_top_footnotes(lines[lead:])
        if body:  # the block really was on top: drop the stray fragment
            rest, bottom = _split_bottom_footnotes(body)
            return rest, top + bottom
    return _split_bottom_footnotes(lines)


def _split_bottom_footnotes(lines: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
    for i, line in enumerate(lines):
        start = _footnote_start(line)
        if start is None:
            continue
        expected = int(start[0]) + 1 if start[0].isdigit() else 1
        notes: list[list[str]] = [[start[0], start[1]]]
        ok = True
        for nxt in lines[i + 1 :]:
            s = _footnote_start(nxt)
            if s is not None and (s[0] == "*" or int(s[0]) == expected):
                notes.append([s[0], s[1]])
                if s[0] != "*":
                    expected = int(s[0]) + 1
            elif s is not None and s[0].isdigit() and int(s[0]) < expected:
                ok = False  # numbering went backwards: the start was body text
                break
            else:
                notes[-1][1] = _join_wrapped(notes[-1][1], nxt)
        if ok:
            return list(lines[:i]), [(m, t) for m, t in notes]
    return list(lines), []


def _join_wrapped(a: str, b: str) -> str:
    if a.endswith("-") and b[:1].islower():
        return a + b
    return f"{a} {b}"


_ACTION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("substituted", r"\bSubs?\.|\bsubs\.|\bsubstituted\b"),
    ("inserted", r"\bIns\.|\bins\.|\binserted\b|\bInserted\b|\bAdded\b|\badded\b"),
    ("omitted", r"\b[Oo]mitted\b"),
    ("repealed", r"\bRep\.|\brep\.|\b[Rr]epealed\b"),
    ("renumbered", r"\b[Rr]e-?numbered\b|\b[Rr]e-?lettered\b"),
)
_WEF_RE = re.compile(r"w\.(?:r\.)?e\.f\.\s*(\d{1,2})-(\d{1,2})-(\d{4})")


def parse_footnote(text: str, *, previous_amendment: str | None = None) -> AmendmentNote:
    """Turn footnote text into an :class:`AmendmentNote`.

    ``previous_amendment`` resolves ``"ibid."`` (same Act as the last footnote).
    """
    first: tuple[int, str] | None = None
    for action, pattern in _ACTION_PATTERNS:
        m = re.search(pattern, text)
        if m and (first is None or m.start() < first[0]):
            first = (m.start(), action)
    action = first[1] if first else "amended"

    amendment: str | None = None
    for ref in extract_references(text):
        if ref.kind is RefKind.AMENDMENT:
            amendment = ref.canonical_key
            break
    if amendment is None and "ibid" in text and not re.search(r"\bAct\b,?\s*\d{4}", text):
        amendment = previous_amendment

    date = None
    wef = _WEF_RE.search(text)
    if wef:
        d, mth, y = wef.groups()
        date = f"{y}-{int(mth):02d}-{int(d):02d}"
    return AmendmentNote(
        action=action,
        amendment=amendment,
        effective_date=date,
        raw_text=text.strip(),
    )


# --------------------------------------------------------------------------- #
# Body lines and markers
# --------------------------------------------------------------------------- #


@dataclass
class _Line:
    text: str
    page: int  # printed page number
    sheet: int  # physical page index in the source
    markers: list[str] = field(default_factory=list)


_MARKER_LINE_RE = re.compile(rf"^(?:\d{{1,2}}|[{_PUA}]|\*)$")
_INLINE_MARKER_RE = re.compile(r"(?<![\w.(/,-])(\d{1,2})\*?(?=\[|\*\s?\*\s?\*)")


def _strip_markers(text: str) -> tuple[str, list[str]]:
    markers = _INLINE_MARKER_RE.findall(text)
    text = _INLINE_MARKER_RE.sub("", text)
    if _PUA_RE.search(text):
        markers.append("*")
        text = _PUA_RE.sub("", text)
    return re.sub(r" {2,}", " ", text).strip(), markers


def _page_body(page: RawPage) -> tuple[int, list[_Line], list[tuple[str, str]]]:
    """Strip page furniture; return ``(page_number, body_lines, footnotes)``."""
    lines = [ln for ln in page.lines if len(_DEVANAGARI_RE.findall(ln)) < len(ln) * 0.3]
    number = page.index
    # Header + running header.
    if lines:
        m = _PAGE_HEADER_RE.match(lines[0]) or _PAGE_HEADER_TRAILING_RE.match(lines[0])
        if m:
            number = int(m.group("num"))
            lines = lines[1:]
            if lines and lines[0].startswith("(") and lines[0].endswith(")"):
                lines = lines[1:]
        elif lines[0] == "THE CONSTITUTION OF INDIA" and len(lines) > 1:
            lines = lines[1:]
    # Page number printed at the top (when the next line is not marked text).
    if (
        len(lines) > 1
        and _BARE_NUMBER_RE.match(lines[0])
        and (_BARE_NUMBER_RE.match(lines[1]) or not lines[1].startswith(("[", "*")))
    ):
        number = int(lines[0])
        lines = lines[1:]
    # Page number printed at the bottom.
    if lines and _BARE_NUMBER_RE.match(lines[-1]):
        number = int(lines[-1]) if number == page.index else number
        lines = lines[:-1]

    while lines and _STRAY_FRAGMENT_RE.match(lines[0]):
        lines = lines[1:]  # tail of the previous page's footnote
    body, notes = _split_footnotes(lines)
    out: list[_Line] = []
    pending: list[str] = []
    for raw in body:
        if _MARKER_LINE_RE.match(raw):
            pending.append("*" if not raw.isdigit() else raw)
            continue
        text, markers = _strip_markers(raw)
        if not text:
            pending.extend(markers)
            continue
        out.append(_Line(text=text, page=number, sheet=page.index, markers=pending + markers))
        pending = []
    return number, out, notes


# --------------------------------------------------------------------------- #
# Structure
# --------------------------------------------------------------------------- #

_PREAMBLE_RE = re.compile(r"^PREAMBLE$")
_PART_RE = re.compile(r"^\[?PART\s+(?P<num>[IVXL]+[A-C]?)\]?\.?$")
_CHAPTER_RE = re.compile(r"^\[?CHAPTER\s+(?P<num>[IVXL]+)\s*\.?\s*[—–-]\s*(?P<title>.+?)\]?$")
_SCHEDULE_RE = re.compile(
    rf"^\[?(?P<ord>{'|'.join(o.upper() for o in SCHEDULE_ORDINALS)})\s+SCHEDULE\]?$"
)
_LIST_RE = re.compile(r"^\[?List\s+(?P<num>I{1,3})\s*[—–-]\s*(?:Union|State|Concurrent)\s+List\]?$")
_APPENDIX_RE = re.compile(r"^APPENDIX\s+[IVX]+\b")
_NUMBERED_RE = re.compile(r"^(?P<open>\[?)\s*(?P<num>\d{1,4}[A-Z]{0,3})\s*\.\s*(?P<rest>.*)$")
_SCHEDULE_SUBPART_RE = re.compile(r"^\[?PART\s+[A-Z]{1,4}\b")
_CLAUSE_START_RE = re.compile(
    r"^(?P<open>\[?)\s*\((?P<label>\d{1,3}[A-Z]{0,2}|[a-z]{1,2}|[ivxl]{1,6})\)\s*(?P<rest>.*)$"
)
_ROMANS = frozenset(int_to_roman(n).lower() for n in range(1, 40))
_OMITTED_BODY_RE = re.compile(r"^[\[\s]*(?:\*\s*){3,}[\]\s.]*$")


def _num_key(num: str) -> tuple[int, str]:
    m = re.fullmatch(r"(\d+)([A-Z]*)", num)
    assert m
    return int(m.group(1)), m.group(2)


def _accept_number(
    num: str,
    last: tuple[int, str] | None,
    *,
    max_value: int | None,
    max_gap: int,
    max_raw_gap: int | None = None,
) -> tuple[str, str | None] | None:
    """Validate a numbered heading against the running sequence.

    Returns ``(number, glued_marker)``. A superscript footnote marker glued onto
    the number (``"731D"`` = marker ``7`` + ``31D``) is split off when the raw
    number does not fit the sequence but the remainder does.
    """

    def fits(candidate: str, gap: int) -> bool:
        if not re.fullmatch(r"\d+[A-Z]*", candidate) or candidate.startswith("0"):
            return False
        key = _num_key(candidate)
        if max_value is not None and key[0] > max_value:
            return False
        if last is None:
            return key[0] <= gap
        return key > last and key[0] - last[0] <= gap

    if fits(num, max_gap if max_raw_gap is None else max_raw_gap):
        return num, None
    for cut in (1, 2):
        if len(num) > cut and fits(num[cut:], max_gap):
            return num[cut:], num[:cut]
    return None


@dataclass
class _Unit:
    provision: Provision
    path: list[str] = field(default_factory=list)  # active clause path
    last_letter: str | None = None


class _Builder:
    def __init__(self, lines: list[_Line]) -> None:
        self.lines = lines
        self.provisions: list[Provision] = []
        self.line_owner: list[Provision | None] = [None] * len(lines)
        self.part: str | None = None
        self.chapter: str | None = None
        self.chapter_base: str | None = None
        self.unit: _Unit | None = None
        self.last_article: tuple[int, str] | None = None
        self.schedule: int | None = None
        self.schedule_list: int | None = None
        self.last_item: tuple[int, str] | None = None
        self.mode = "front"
        self.fresh_segment = False

    # -- helpers ----------------------------------------------------------- #

    def _new(self, key: str, label: str, **kw: object) -> _Unit:
        prov = Provision(key=key, label=label, **kw)
        self.provisions.append(prov)
        self.unit = _Unit(prov)
        return self.unit

    def _append(
        self,
        idx: int,
        text: str,
        *,
        label: str | None = None,
        top: str | None = None,
        new_segment: bool = False,
    ) -> None:
        if self.unit is None:
            return
        prov = self.unit.provision
        line = self.lines[idx]
        if new_segment or not prov.segments:
            prov.segments.append(Segment(label=label, top_level=top, text=text, pages=[line.page]))
        else:
            seg = prov.segments[-1]
            seg.text = _join_wrapped(seg.text, text)
            if line.page not in seg.pages:
                seg.pages.append(line.page)
        self.line_owner[idx] = prov

    def _heading_title(self, start: int, first_rest: str) -> tuple[str, str, int] | None:
        """Collect a wrapped marginal heading up to ``.—``.

        Returns ``(title, text_after_dash, last_line_index)``.
        """
        buf = first_rest
        for j in range(start, min(start + 4, len(self.lines))):
            if j > start:
                buf = _join_wrapped(buf, self.lines[j].text)
            m = re.search(r"\.?\]?\.?\s*[—–]\s*", buf)
            if m and m.start() > 0:
                # Amendment brackets ("with respect to [the State of ...") are not
                # part of the heading.
                title = re.sub(r"\s*[\[\]]\s*", " ", buf[: m.start()]).strip()
                return title.rstrip("."), buf[m.end() :].strip(), j
        return None

    def _accept_article(self, num: str) -> tuple[str, str | None] | None:
        return _accept_number(num, self.last_article, max_value=395, max_gap=12, max_raw_gap=40)

    def _is_subheading(self, i: int) -> bool:
        text = self.lines[i].text.strip("[]")
        if not (2 <= len(text) <= 60) or not text[0].isupper() or re.search(r"[\d.;:,—()]$", text):
            return False
        if re.search(r"\d", text) or len(text.split()) > 8 or text.isupper():
            return False
        if i + 1 >= len(self.lines) or i == 0:
            return False
        prev = self.lines[i - 1].text
        if self.unit is not None and not re.search(r"[.;:\]\)]$", prev):
            return False
        m = _NUMBERED_RE.match(self.lines[i + 1].text)
        return m is not None and self._accept_article(m.group("num")) is not None

    # -- main loop --------------------------------------------------------- #

    def build(self) -> list[Provision]:
        i = 0
        n = len(self.lines)
        while i < n:
            text = self.lines[i].text
            if self.mode == "front":
                if (
                    _PREAMBLE_RE.match(text)
                    and i + 1 < n
                    and self.lines[i + 1].text.startswith("WE")
                ):
                    self.mode = "preamble"
                    self._new("PREAMBLE", "Preamble", title="Preamble")
                i += 1
                continue
            if _APPENDIX_RE.match(text):
                break
            i = self._step(i)
        return self.provisions

    def _step(self, i: int) -> int:
        line = self.lines[i]
        text = line.text

        sched = _SCHEDULE_RE.match(text)
        if sched:
            self.mode = "schedule"
            self.schedule = SCHEDULE_ORDINALS.index(sched.group("ord").lower()) + 1
            self.schedule_list = None
            self.last_item = None
            self.part = self.chapter = None
            name = f"{SCHEDULE_ORDINALS[self.schedule - 1].title()} Schedule"
            unit = self._new(f"SCHED_{self.schedule}", name, title=name)
            if text.startswith("["):
                unit.provision.segments.append(Segment(text=f"[{name}]", pages=[line.page]))
                self.line_owner[i] = unit.provision
            return i + 1

        if self.mode in {"preamble", "articles"}:
            part = _PART_RE.match(text)
            if part and f"PART_{part.group('num')}" in PART_TITLES:
                self.mode = "articles"
                self.part = normalize_part(part.group("num"))
                self.chapter = self.chapter_base = None
                self.unit = None
                return self._skip_title_lines(i + 1)
            chap = _CHAPTER_RE.match(text)
            if chap:
                title = chap.group("title").strip()
                j = i + 1
                while (
                    j < len(self.lines)
                    and self.lines[j].text.isupper()
                    and not _NUMBERED_RE.match(self.lines[j].text)
                ):
                    title = f"{title} {self.lines[j].text.strip('[]')}"
                    j += 1
                self.chapter = self.chapter_base = f"Chapter {chap.group('num')} - {title.title()}"
                self.unit = None
                return j
            if self.mode == "articles":
                if self._is_subheading(i):
                    sub = text.strip("[]")
                    self.chapter = f"{self.chapter_base} / {sub}" if self.chapter_base else sub
                    self.unit = None
                    return i + 1
                nxt = self._try_article(i)
                if nxt is not None:
                    return nxt
            self._append_clause_line(i, text)
            return i + 1

        # schedule mode
        lst = _LIST_RE.match(text)
        if lst and self.schedule == 7:
            self.schedule_list = roman_to_int(lst.group("num"))
            self.last_item = None
            name = SEVENTH_SCHEDULE_LISTS[self.schedule_list]
            self._new(
                f"SCHED_7_LIST_{self.schedule_list}",
                f"Seventh Schedule, List {lst.group('num')} ({name})",
                title=name,
            )
            self._append(i, text.strip("[]"), new_segment=True)
            return i + 1
        if _SCHEDULE_SUBPART_RE.match(text):
            self.last_item = None
            self._append(i, text, new_segment=True)
            return i + 1
        m = _NUMBERED_RE.match(text)
        if m and self.unit is not None:
            accepted = _accept_number(m.group("num"), self.last_item, max_value=None, max_gap=6)
            if accepted:
                num, glued = accepted
                if glued:
                    line.markers.append(glued)
                self.last_item = _num_key(num)
                body = f"{m.group('open')}{num}. {m.group('rest')}".strip()
                self._append(i, body, label=num, top=num, new_segment=True)
                return i + 1
        self._append(i, text)
        return i + 1

    def _skip_title_lines(self, j: int) -> int:
        """Skip a Part's upper-case title lines (the canonical title is used instead)."""
        while j < len(self.lines):
            letters = re.sub(r"[^A-Za-z]", "", self.lines[j].text)
            if not letters or not letters.isupper() or _CHAPTER_RE.match(self.lines[j].text):
                break
            j += 1
        return j

    def _try_article(self, i: int) -> int | None:
        line = self.lines[i]
        m = _NUMBERED_RE.match(line.text)
        if not m:
            return None
        accepted = self._accept_article(m.group("num"))
        if not accepted:
            return None
        num, glued = accepted
        heading = self._heading_title(i, m.group("rest"))
        if heading is None:
            return None
        title, after, last = heading
        if glued:
            line.markers.append(glued)
        self.last_article = _num_key(num)
        status = ProvisionStatus.ACTIVE
        # When the dash ends the line, the "Omitted by ..." text is on the next one.
        has_next = last + 1 < len(self.lines)
        peek = self.lines[last + 1].text if not after and has_next else after
        if re.match(r"\[?Omitted\b", peek):
            status = ProvisionStatus.OMITTED
        elif re.match(r"\[?Rep(?:\.|ealed)", peek):
            status = ProvisionStatus.REPEALED
        unit = self._new(
            f"ART_{num}",
            f"Article {num}",
            title=title,
            part=self.part,
            part_title=PART_TITLES.get(self.part or ""),
            chapter=self.chapter,
            status=status,
        )
        opener = m.group("open")
        head = f"{opener}{num}. {title}."
        self._append(i, head, new_segment=True)
        for j in range(i + 1, last + 1):
            self.line_owner[j] = unit.provision
            page = self.lines[j].page
            if page not in unit.provision.segments[-1].pages:
                unit.provision.segments[-1].pages.append(page)
        if after:
            self._append_clause_text(
                last, f"—{after}" if not after.startswith("(") else after, after_heading=True
            )
        else:
            self.fresh_segment = True
        return last + 1

    # -- clauses ----------------------------------------------------------- #

    def _append_clause_line(self, i: int, text: str) -> None:
        prev = self.lines[i - 1].text if i > 0 else ""
        boundary = (
            bool(re.search(r"([.:;,—\]]|\bor|\band)$", prev)) or self.line_owner[i - 1] is None
        )
        self._append_clause_text(i, text, after_heading=False, boundary=boundary)

    def _append_clause_text(
        self, i: int, text: str, *, after_heading: bool, boundary: bool = True
    ) -> None:
        unit = self.unit
        if unit is None:
            return
        body = text.lstrip("—").strip() if after_heading else text
        m = _CLAUSE_START_RE.match(body)
        if m and (boundary or after_heading) and unit.provision.key.startswith("ART_"):
            self.fresh_segment = False
            path = self._advance_path(unit, m.group("label"))
            label = clause_label(path)
            rest = m.group("rest")
            omitted = _OMITTED_BODY_RE.match(rest) or re.match(r"\[?Omitted\b", rest.strip("[ "))
            if omitted and label not in unit.provision.omitted_clauses:
                unit.provision.omitted_clauses.append(label)
            seg_text = f"{m.group('open')}({m.group('label')}) {rest}".strip()
            self._append(i, seg_text, label=label, top=path[0], new_segment=True)
            return
        if after_heading or self.fresh_segment:
            self.fresh_segment = False
            self._append(i, body.lstrip("—").strip(), label=None, top=None, new_segment=True)
        else:
            self._append(i, text)

    @staticmethod
    def _advance_path(unit: _Unit, raw: str) -> list[str]:
        label = raw if raw[0].isdigit() else raw.lower()
        if label[0].isdigit():
            unit.path = [label]
            unit.last_letter = None
            return unit.path
        is_roman = label in _ROMANS
        letter_follow = (
            unit.last_letter is not None
            and len(unit.last_letter) == 1
            and len(label) == 1
            and (ord(label) == ord(unit.last_letter) + 1)
        )
        has_roman_level = (
            bool(unit.path) and unit.path[-1] in _ROMANS and unit.last_letter != unit.path[-1]
        )
        if is_roman and not letter_follow and (label == "i" or has_roman_level or len(label) > 1):
            base = [p for p in unit.path if p[0].isdigit() or p == unit.last_letter]
            unit.path = base + [label]
            return unit.path
        base = [p for p in unit.path if p[0].isdigit()]
        unit.path = base + [label]
        unit.last_letter = label
        return unit.path


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def parse_constitution(pages: Iterable[RawPage], *, source: str = "") -> ParsedConstitution:
    """Parse loaded pages into provisions with amendment history attached."""
    all_lines: list[_Line] = []
    sheets: list[tuple[int, int, list[tuple[str, str]]]] = []  # (sheet, printed, notes)
    for page in pages:
        number, lines, notes = _page_body(page)
        sheets.append((page.index, number, notes))
        all_lines.extend(lines)

    builder = _Builder(all_lines)
    provisions = builder.build()

    # Omitted/repealed Articles state the amending Act in their own text.
    for prov in provisions:
        if prov.status is not ProvisionStatus.ACTIVE and len(prov.segments) > 1:
            note = parse_footnote(prov.segments[1].text)
            if note.action not in {"omitted", "repealed"}:
                note = note.model_copy(update={"action": prov.status.value})
            prov.amendment_history.append(note)

    # Map footnotes to provisions through the markers on the same page.
    footnotes: list[Footnote] = []
    unattached: list[Footnote] = []
    previous_amendment: str | None = None
    by_sheet: dict[int, list[int]] = {}
    for idx, line in enumerate(all_lines):
        by_sheet.setdefault(line.sheet, []).append(idx)
    for sheet, number, notes in sheets:
        idxs = by_sheet.get(sheet, [])
        for marker, text in notes:
            fn = Footnote(page=number, marker=marker, text=text)
            footnotes.append(fn)
            note = parse_footnote(text, previous_amendment=previous_amendment)
            if note.amendment or not re.search(r"\bibid\b", text):
                previous_amendment = note.amendment
            owner = None
            for idx in idxs:
                if marker in all_lines[idx].markers and builder.line_owner[idx] is not None:
                    owner = builder.line_owner[idx]
                    break
            if owner is None:
                owners = [builder.line_owner[k] for k in idxs if builder.line_owner[k] is not None]
                owner = owners[-1] if owners else None
            if owner is None:
                unattached.append(fn)
                continue
            owner.amendment_history.append(note)
    return ParsedConstitution(
        source=source, provisions=provisions, footnotes=footnotes, unattached_footnotes=unattached
    )
