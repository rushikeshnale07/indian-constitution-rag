"""Canonical normalization of references to the Constitution of India.

The Constitution's numbering has quirks that break naive regexes and tokenizers:

* **Inserted Articles** carry a capital-letter suffix written straight after the
  number, sometimes with a hyphen: ``21A``, ``21-A``, ``300-A``, ``371J``,
  ``243ZG``. Each is a *separate Article*, not part of the Article before it.
* **Clauses and sub-clauses** are always written in parentheses:
  ``19(1)(a)``, ``39(a)``, ``368(2)``, ``366(26C)``.
* **Parts** use Roman numerals with optional letter suffixes
  (``Part IVA``, ``Part IXB``, ``Part XIVA``) and must not be confused with
  ``Article 1`` or the English pronoun "I".
* **Schedules** are named by ordinal (``Seventh Schedule``) or numeral
  (``Schedule VII``); the Seventh Schedule has three Lists with numbered
  Entries (``Entry 97 of List I``).

The core rule this module enforces:

    A letter attached to the Article number  -> a different Article  (39A -> ART_39A)
    A letter or number in parentheses        -> a clause of the Article (39(a) -> ART_39, clause a)

Everything is purely syntactic: the module never decides whether a provision
is in force. Repealed/omitted status comes from the parsed source text.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

__all__ = [
    "MAX_AMENDMENT",
    "MAX_ARTICLE",
    "MAX_SCHEDULE",
    "PART_TITLES",
    "REPEALED_PARTS",
    "SCHEDULE_ORDINALS",
    "SEVENTH_SCHEDULE_LISTS",
    "LegalReference",
    "RefKind",
    "canonical_keys",
    "canonicalize",
    "clause_label",
    "clause_prefixes",
    "extract_references",
    "identifier_tokens",
    "int_to_roman",
    "normalize_amendment",
    "normalize_article_id",
    "normalize_part",
    "normalize_schedule",
    "ordinal_to_int",
    "parse_article",
    "part_display_name",
    "roman_to_int",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

MAX_ARTICLE = 395
MAX_SCHEDULE = 12
MAX_AMENDMENT = 150  # 106 so far; leaves headroom for future amendments.

#: Canonical Part key -> heading. Part VII was omitted in 1956.
PART_TITLES: dict[str, str] = {
    "PART_I": "The Union and its Territory",
    "PART_II": "Citizenship",
    "PART_III": "Fundamental Rights",
    "PART_IV": "Directive Principles of State Policy",
    "PART_IVA": "Fundamental Duties",
    "PART_V": "The Union",
    "PART_VI": "The States",
    "PART_VII": "The States in Part B of the First Schedule",
    "PART_VIII": "The Union Territories",
    "PART_IX": "The Panchayats",
    "PART_IXA": "The Municipalities",
    "PART_IXB": "The Co-operative Societies",
    "PART_X": "The Scheduled and Tribal Areas",
    "PART_XI": "Relations between the Union and the States",
    "PART_XII": "Finance, Property, Contracts and Suits",
    "PART_XIII": "Trade, Commerce and Intercourse within the Territory of India",
    "PART_XIV": "Services under the Union and the States",
    "PART_XIVA": "Tribunals",
    "PART_XV": "Elections",
    "PART_XVI": "Special Provisions relating to certain Classes",
    "PART_XVII": "Official Language",
    "PART_XVIII": "Emergency Provisions",
    "PART_XIX": "Miscellaneous",
    "PART_XX": "Amendment of the Constitution",
    "PART_XXI": "Temporary, Transitional and Special Provisions",
    "PART_XXII": ("Short Title, Commencement, Authoritative Text in Hindi and Repeals"),
}

#: Parts whose entire text has been omitted. Omitted by the Constitution
#: (Seventh Amendment) Act, 1956.
REPEALED_PARTS: frozenset[str] = frozenset({"PART_VII"})

SCHEDULE_ORDINALS: tuple[str, ...] = (
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
)

#: Seventh Schedule list number -> name.
SEVENTH_SCHEDULE_LISTS: dict[int, str] = {
    1: "Union List",
    2: "State List",
    3: "Concurrent List",
}
_LIST_NAME_TO_NUMBER = {v.split()[0].lower(): k for k, v in SEVENTH_SCHEDULE_LISTS.items()}

# All the dash-like characters seen in PDFs and typed queries.
_HYPHEN_CHARS = "-\u2010\u2011\u2012\u2013\u2014\u2212"
_H = f"[{re.escape(_HYPHEN_CHARS)}]"

# --------------------------------------------------------------------------- #
# Roman numerals and ordinals
# --------------------------------------------------------------------------- #

_STRICT_ROMAN = re.compile(r"^C{0,3}(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$")
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(numeral: str) -> int:
    """Convert a well-formed Roman numeral (1-399) to an int.

    Malformed numerals such as ``IIII`` or ``VX`` raise ``ValueError``.
    """
    s = numeral.strip().upper()
    if not s or not _STRICT_ROMAN.match(s):
        raise ValueError(f"Not a valid Roman numeral: {numeral!r}")
    total = 0
    for i, ch in enumerate(s):
        value = _ROMAN_VALUES[ch]
        nxt = _ROMAN_VALUES[s[i + 1]] if i + 1 < len(s) else 0
        total += -value if value < nxt else value
    return total


def int_to_roman(number: int) -> str:
    """Convert an int in 1-399 to an upper-case Roman numeral."""
    if not 1 <= number <= 399:
        raise ValueError(f"Roman conversion supports 1-399, got {number}")
    pairs = (
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    )
    out: list[str] = []
    for value, sym in pairs:
        while number >= value:
            out.append(sym)
            number -= value
    return "".join(out)


_UNIT_ORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
}
_TEEN_ORDS = {
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
}
_TENS_CARDS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_TENS_ORDS = {
    "twentieth": 20,
    "thirtieth": 30,
    "fortieth": 40,
    "fiftieth": 50,
    "sixtieth": 60,
    "seventieth": 70,
    "eightieth": 80,
    "ninetieth": 90,
}


def _alt(words: Iterable[str]) -> str:
    return "|".join(sorted(words, key=len, reverse=True))


# Ordinal written in words, 1st-199th: "Seventh", "Forty-fourth",
# "One Hundred and First", "Hundredth".
_ORDINAL_WORDS_RE = (
    r"(?:(?:(?:one|a)\s+)?hundred(?:\s+and)?[\s-]+)?"
    rf"(?:(?:{_alt(_TENS_CARDS)})[\s-]?(?:{_alt(_UNIT_ORDS)})"
    rf"|{_alt(_TEEN_ORDS)}|{_alt(_TENS_ORDS)}|{_alt(_UNIT_ORDS)})"
    r"|(?:(?:one|a)\s+)?hundredth"
)
_NUMERIC_ORDINAL_RE = r"\d{1,3}\s?(?:st|nd|rd|th)"


def ordinal_to_int(text: str) -> int:
    """Parse an ordinal such as ``"7th"``, ``"Seventh"``, ``"Forty-fourth"``
    or ``"One Hundred and First"`` into an int."""
    t = text.strip().lower()
    numeric = re.fullmatch(r"(\d{1,3})\s?(?:st|nd|rd|th)?", t)
    if numeric:
        return int(numeric.group(1))
    tokens = [w for w in re.split(rf"[\s{re.escape(_HYPHEN_CHARS)}]+", t) if w and w != "and"]
    if len(tokens) >= 2 and tokens[0] in {"one", "a"} and tokens[1] in {"hundred", "hundredth"}:
        tokens = tokens[1:]
    if tokens == ["hundredth"]:
        return 100
    value = 0
    if tokens and tokens[0] == "hundred":
        value = 100
        tokens = tokens[1:]
    if len(tokens) == 2 and tokens[0] in _TENS_CARDS and tokens[1] in _UNIT_ORDS:
        return value + _TENS_CARDS[tokens[0]] + _UNIT_ORDS[tokens[1]]
    if len(tokens) == 1:
        word = tokens[0]
        for table in (_UNIT_ORDS, _TEEN_ORDS, _TENS_ORDS):
            if word in table:
                return value + table[word]
    raise ValueError(f"Not a recognised ordinal: {text!r}")


# --------------------------------------------------------------------------- #
# Clause helpers
# --------------------------------------------------------------------------- #


def _normalize_clause(atom: str) -> str:
    """``"1"`` -> ``"1"``, ``"26c"`` -> ``"26C"``, ``"A"`` -> ``"a"``, ``"IV"`` -> ``"iv"``."""
    atom = atom.strip()
    m = re.fullmatch(r"(\d+)([A-Za-z]*)", atom)
    if m:
        return f"{int(m.group(1))}{m.group(2).upper()}"
    return atom.lower()


def _parse_clause_atoms(text: str) -> tuple[str, ...]:
    return tuple(_normalize_clause(a) for a in re.findall(r"\(\s*([^()\s]+)\s*\)", text))


def clause_label(path: Iterable[str]) -> str:
    """Render a clause path the way the Constitution writes it.

    ``("1", "a")`` -> ``"1(a)"``; ``("2",)`` -> ``"2"``; ``("a",)`` -> ``"a"``.
    """
    parts = list(path)
    if not parts:
        return ""
    return parts[0] + "".join(f"({p})" for p in parts[1:])


def clause_prefixes(path: Iterable[str]) -> list[str]:
    """Every ancestor clause label, outermost first.

    ``("1", "a")`` -> ``["1", "1(a)"]``. Useful for ``clauses_present`` metadata.
    """
    parts = list(path)
    return [clause_label(parts[: i + 1]) for i in range(len(parts))]


# --------------------------------------------------------------------------- #
# Reference model
# --------------------------------------------------------------------------- #


class RefKind(StrEnum):
    ARTICLE = "article"
    PART = "part"
    SCHEDULE = "schedule"
    AMENDMENT = "amendment"


class LegalReference(BaseModel):
    """One reference to a provision found in text, with its canonical forms."""

    model_config = ConfigDict(frozen=True)

    kind: RefKind
    raw: str
    start: int
    end: int
    article: str | None = None  # "21A", "19"
    clause_path: tuple[str, ...] = ()  # ("1", "a")
    part: str | None = None  # "IVA"
    schedule: int | None = None  # 7
    list_number: int | None = None  # 1 = Union List
    entry: str | None = None  # "97", "17A"
    amendment: int | None = None  # 44
    amendment_year: int | None = None
    bare: bool = False  # found without an "Article" prefix (query mode)
    from_range: bool = False  # filled in from "Articles 14 to 18"

    @property
    def canonical_key(self) -> str:
        """Provision-level key used as ``article_number`` in chunk metadata.

        Clauses are deliberately dropped: ``19(1)(a)`` -> ``ART_19``.
        """
        if self.kind is RefKind.ARTICLE:
            return f"ART_{self.article}"
        if self.kind is RefKind.PART:
            return f"PART_{self.part}"
        if self.kind is RefKind.AMENDMENT:
            return f"AMEND_{self.amendment}"
        key = f"SCHED_{self.schedule}"
        if self.list_number is not None:
            key += f"_LIST_{self.list_number}"
        if self.entry is not None:
            key += f"_ENTRY_{self.entry}"
        return key

    @property
    def citation_key(self) -> str:
        """Like :attr:`canonical_key` but keeps clauses: ``ART_19(1)(a)``."""
        if self.kind is RefKind.ARTICLE and self.clause_path:
            return f"ART_{self.article}" + "".join(f"({c})" for c in self.clause_path)
        return self.canonical_key

    @property
    def clause(self) -> str:
        """Clause label as stored in ``clauses_present``: ``"1(a)"``."""
        return clause_label(self.clause_path)

    @property
    def label(self) -> str:
        """Human-readable citation, e.g. ``Article 19(1)(a)``."""
        if self.kind is RefKind.ARTICLE:
            return f"Article {self.article}" + "".join(f"({c})" for c in self.clause_path)
        if self.kind is RefKind.PART:
            return f"Part {self.part}"
        if self.kind is RefKind.AMENDMENT:
            return f"Constitution ({_ordinal_suffix(self.amendment or 0)} Amendment)"
        text = f"{SCHEDULE_ORDINALS[(self.schedule or 1) - 1].title()} Schedule"
        if self.list_number is not None:
            text += (
                f", List {int_to_roman(self.list_number)}"
                f" ({SEVENTH_SCHEDULE_LISTS[self.list_number]})"
            )
        if self.entry is not None:
            text += f", Entry {self.entry}"
        return text

    @property
    def tokens(self) -> list[str]:
        """Lower-case identifier tokens for a lexical (BM25) index.

        ``Article 19(1)(a)`` -> ``["art_19", "art_19_1", "art_19_1_a"]`` so that a
        query for Article 19 still matches a chunk about 19(1)(a), while
        ``art_21a`` never collides with ``art_21``.
        """
        if self.kind is RefKind.ARTICLE:
            base = f"art_{self.article}".lower()
            out = [base]
            for i in range(len(self.clause_path)):
                out.append(base + "_" + "_".join(self.clause_path[: i + 1]).lower())
            return out
        if self.kind is RefKind.PART:
            return [f"part_{self.part}".lower()]
        if self.kind is RefKind.AMENDMENT:
            return [f"amend_{self.amendment}"]
        assert self.schedule is not None
        out = [f"sched_{self.schedule}", f"{SCHEDULE_ORDINALS[self.schedule - 1]}_schedule"]
        if self.list_number is not None:
            out.append(f"sched_{self.schedule}_list_{self.list_number}")
            out.append(SEVENTH_SCHEDULE_LISTS[self.list_number].lower().replace(" ", "_"))
        if self.entry is not None:
            out.append(self.canonical_key.lower())
        return out


def _ordinal_suffix(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


# --------------------------------------------------------------------------- #
# Regexes
# --------------------------------------------------------------------------- #

# One clause in parentheses: (1), (1A), (26C), (a), (aa), (iv), (xii).
_CLAUSE_ATOM = r"\(\s*(?:\d{1,3}[A-Za-z]{0,2}|[A-Za-z]{1,2}|[ivxlIVXL]{1,7})\s*\)"

# An Article identifier: number, optional attached/hyphenated letter suffix,
# optional clause chain. The suffix must not be followed by another letter, so
# "21and" or "44th" never yield a suffix.
_ITEM = (
    r"(?P<num>\d{1,3})(?!\d)"
    rf"(?:{_H}?(?P<suffix>[A-Za-z]{{1,2}}))?(?![A-Za-z])"
    rf"(?P<clauses>(?:\s?{_CLAUSE_ATOM}){{0,5}})"
)
_ITEM_RE = re.compile(_ITEM)

_ART_PREFIX_RE = re.compile(
    r"(?<![A-Za-z])(?:articles?|arts?)(?![A-Za-z])\.?\s*(?:no\.?\s*)?", re.IGNORECASE
)
_LIST_SEP_RE = re.compile(r"\s*(?:,\s*(?:and\s+|or\s+)?|\band\s+|\bor\s+|&\s*|/\s*)", re.IGNORECASE)
_RANGE_SEP_RE = re.compile(rf"\s*(?:\bto\b|\bthrough\b|{_H})\s*", re.IGNORECASE)

# "sub-clause (a) of clause (1) of article 19"
_CLAUSE_OF_RE = re.compile(
    rf"(?P<chain>(?:(?:sub{_H}?)?clauses?\s*{_CLAUSE_ATOM}\s+of\s+(?:the\s+)?)+)"
    rf"(?:articles?|arts?)(?![A-Za-z])\.?\s*{_ITEM}",
    re.IGNORECASE,
)

# Query mode: an identifier with no "Article" prefix ("21A", "19(1)(a)").
_BARE_RE = re.compile(rf"(?<![\w.\\/{re.escape(_HYPHEN_CHARS)}]){_ITEM}")
_BARE_BLOCKING_WORDS = frozenset(
    {
        "act",
        "amendment",
        "annexure",
        "appendix",
        "art",
        "article",
        "articles",
        "arts",
        "chapter",
        "clause",
        "entries",
        "entry",
        "fig",
        "form",
        "item",
        "list",
        "no",
        "order",
        "p",
        "page",
        "para",
        "paragraph",
        "part",
        "parts",
        "pp",
        "reg",
        "regulation",
        "rs",
        "rule",
        "rules",
        "s",
        "sch",
        "schedule",
        "sec",
        "section",
        "sections",
        "sub-clause",
        "table",
        "vol",
        "volume",
    }
)
_PREV_WORD_RE = re.compile(r"([A-Za-z][A-Za-z\-]*)\.?\s*$")

_PART_PREFIX_RE = re.compile(rf"(?<![A-Za-z])(?P<kw>parts?)\s*{_H}?\s*", re.IGNORECASE)
_PART_ITEM_RE = re.compile(
    rf"(?P<num>[IVXLivxl]{{1,5}}|\d{{1,2}})(?:{_H}?(?P<suffix>[A-Ca-c]))?(?![A-Za-z0-9])"
)
# "the part I liked" is English, not Part I.
_DETERMINERS = frozenset(
    {
        "a",
        "an",
        "the",
        "this",
        "that",
        "which",
        "what",
        "my",
        "your",
        "our",
        "every",
        "any",
        "one",
        "each",
        "no",
        "some",
        "best",
        "first",
        "last",
        "hard",
        "easy",
    }
)

_SCHED_ORD_RE = re.compile(
    rf"(?<![A-Za-z])(?P<ord>{_alt(SCHEDULE_ORDINALS)}|\d{{1,2}}\s?(?:st|nd|rd|th))"
    r"\s+sch(?:edules?(?![A-Za-z])|\.)",
    re.IGNORECASE,
)
_SCHED_NUM_RE = re.compile(
    r"(?<![A-Za-z])sch(?:edules?|\.)\s*(?:no\.?\s*)?"
    r"(?P<num>[IVXLivxl]{1,5}|\d{1,2})(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_LIST_NAME_RE = re.compile(
    r"(?<![A-Za-z])(?P<name>union|state|concurrent)\s+list(?![A-Za-z])", re.IGNORECASE
)
_LIST_NUM_RE = re.compile(
    rf"(?<![A-Za-z])list\s*{_H}?\s*(?P<num>III|II|I|[1-3])(?![A-Za-z0-9])", re.IGNORECASE
)
_ENTRY_RE = re.compile(
    r"(?<![A-Za-z])entr(?:y|ies)\s*(?:no\.?\s*)?(?P<num>\d{1,3}[A-Za-z]?)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_SCHED_CONNECTOR_RE = re.compile(r"^(?:[\s,()]+|\b(?:of|in|under|the|to|from)\b)*$", re.IGNORECASE)

_AMEND_ACT_RE = re.compile(
    rf"(?<![A-Za-z])constitution\s*\(\s*(?P<ord>{_ORDINAL_WORDS_RE}|{_NUMERIC_ORDINAL_RE})"
    r"\s+amendment\s*\)\s*act(?:\s*,?\s*(?P<year>\d{4}))?",
    re.IGNORECASE,
)
_AMEND_SHORT_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<ord>{_ORDINAL_WORDS_RE}|{_NUMERIC_ORDINAL_RE})(?![A-Za-z])"
    r"\s+(?:constitutional\s+|constitution\s+)?amendment(?![A-Za-z])",
    re.IGNORECASE,
)

_ORDINAL_SUFFIXES = frozenset({"ST", "ND", "RD", "TH"})

# Max span of "Articles 14 to 18" that is expanded into every Article in between.
_MAX_RANGE_EXPANSION = 60

# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #


@dataclass
class _Candidate:
    start: int
    end: int
    priority: int
    refs: list[LegalReference] = field(default_factory=list)


def _article_ref(
    text: str,
    m: re.Match[str],
    *,
    start: int | None = None,
    bare: bool = False,
    extra_clauses: tuple[str, ...] = (),
) -> LegalReference | None:
    num = int(m.group("num"))
    if not 1 <= num <= MAX_ARTICLE:
        return None
    suffix = (m.group("suffix") or "").upper()
    if suffix in _ORDINAL_SUFFIXES:
        return None  # "21st", "44th": an ordinal, not an inserted Article
    s = m.start() if start is None else start
    return LegalReference(
        kind=RefKind.ARTICLE,
        raw=text[s : m.end()],
        start=s,
        end=m.end(),
        article=f"{num}{suffix}",
        clause_path=_parse_clause_atoms(m.group("clauses") or "") + extra_clauses,
        bare=bare,
    )


def _scan_clause_of(text: str) -> list[_Candidate]:
    out: list[_Candidate] = []
    for m in _CLAUSE_OF_RE.finditer(text):
        # Written innermost first ("sub-clause (a) of clause (1)"), so reverse.
        chain = tuple(reversed(_parse_clause_atoms(m.group("chain"))))
        ref = _article_ref(text, m, start=m.start(), extra_clauses=chain)
        if ref:
            out.append(_Candidate(m.start(), m.end(), 0, [ref]))
    return out


def _scan_article_lists(text: str) -> list[_Candidate]:
    out: list[_Candidate] = []
    for pm in _ART_PREFIX_RE.finditer(text):
        first = _ITEM_RE.match(text, pm.end())
        if not first:
            continue
        items: list[re.Match[str]] = [first]
        seps: list[str] = []
        pos = first.end()
        while True:
            rm = _RANGE_SEP_RE.match(text, pos)
            nxt = _ITEM_RE.match(text, rm.end()) if rm else None
            if nxt:
                items.append(nxt)
                seps.append("range")
                pos = nxt.end()
                continue
            lm = _LIST_SEP_RE.match(text, pos)
            nxt = _ITEM_RE.match(text, lm.end()) if lm else None
            if nxt:
                items.append(nxt)
                seps.append("list")
                pos = nxt.end()
                continue
            break

        refs: list[LegalReference] = []
        prev: LegalReference | None = None
        for i, item in enumerate(items):
            ref = _article_ref(text, item, start=pm.start() if i == 0 else None)
            if ref is None:
                prev = None
                continue
            if i > 0 and seps[i - 1] == "range" and prev is not None:
                refs.extend(_expand_range(text, prev, ref))
            refs.append(ref)
            prev = ref
        if refs:
            out.append(_Candidate(pm.start(), items[-1].end(), 1, refs))
    return out


def _expand_range(text: str, lo: LegalReference, hi: LegalReference) -> list[LegalReference]:
    """Articles strictly between two plain-numbered endpoints.

    Inserted Articles inside the range (e.g. 21A within 12-35) cannot be known
    from syntax alone; retrieval can add them later from the parsed catalogue.
    """
    assert lo.article and hi.article
    if not (lo.article.isdigit() and hi.article.isdigit()):
        return []
    a, b = int(lo.article), int(hi.article)
    if not 0 < b - a <= _MAX_RANGE_EXPANSION:
        return []
    raw = text[lo.start : hi.end]
    return [
        LegalReference(
            kind=RefKind.ARTICLE,
            raw=raw,
            start=lo.start,
            end=hi.end,
            article=str(n),
            from_range=True,
        )
        for n in range(a + 1, b)
    ]


def _scan_bare_articles(text: str, known_articles: Collection[str] | None) -> list[_Candidate]:
    out: list[_Candidate] = []
    for m in _BARE_RE.finditer(text):
        suffix = m.group("suffix")
        clauses = (m.group("clauses") or "").strip()
        if not suffix and not clauses:
            continue  # a bare "21" is just a number
        if suffix and not (suffix.isupper() or len(suffix) == 1):
            continue  # "44th", "2nd"
        prev = _PREV_WORD_RE.search(text[max(0, m.start() - 30) : m.start()])
        if prev and prev.group(1).lower() in _BARE_BLOCKING_WORDS:
            continue
        ref = _article_ref(text, m, bare=True)
        if ref is None:
            continue
        if known_articles is not None and ref.canonical_key not in known_articles:
            continue
        out.append(_Candidate(m.start(), m.end(), 9, [ref]))
    return out


def _part_key(num: str, suffix: str | None) -> str | None:
    try:
        value = int(num) if num.isdigit() else roman_to_int(num)
        roman = int_to_roman(value)
    except ValueError:
        return None
    key = f"PART_{roman}{(suffix or '').upper()}"
    return key if key in PART_TITLES else None


def _scan_parts(text: str) -> list[_Candidate]:
    out: list[_Candidate] = []
    for pm in _PART_PREFIX_RE.finditer(text):
        first = _PART_ITEM_RE.match(text, pm.end())
        if not first:
            continue
        kw = pm.group("kw")
        if first.group("num").upper() == "I" and not first.group("suffix") and kw.islower():
            prev = _PREV_WORD_RE.search(text[max(0, pm.start() - 20) : pm.start()])
            if prev and prev.group(1).lower() in _DETERMINERS:
                continue  # "the part I liked"
        items = [first]
        pos = first.end()
        if kw.lower() == "parts":
            while True:
                lm = _LIST_SEP_RE.match(text, pos)
                nxt = _PART_ITEM_RE.match(text, lm.end()) if lm else None
                if not nxt:
                    break
                items.append(nxt)
                pos = nxt.end()
        refs: list[LegalReference] = []
        for i, item in enumerate(items):
            key = _part_key(item.group("num"), item.group("suffix"))
            if key is None:
                continue
            s = pm.start() if i == 0 else item.start()
            refs.append(
                LegalReference(
                    kind=RefKind.PART,
                    raw=text[s : item.end()],
                    start=s,
                    end=item.end(),
                    part=key.removeprefix("PART_"),
                )
            )
        if refs:
            out.append(_Candidate(pm.start(), items[-1].end(), 3, refs))
    return out


@dataclass
class _Atom:
    kind: str  # "sched" | "list" | "entry"
    start: int
    end: int
    value: int | str


def _schedule_number(token: str) -> int | None:
    t = token.strip().lower()
    try:
        if t in SCHEDULE_ORDINALS:
            n = SCHEDULE_ORDINALS.index(t) + 1
        elif t.isdigit():
            n = int(t)
        elif re.fullmatch(_NUMERIC_ORDINAL_RE, t):
            n = ordinal_to_int(t)
        else:
            n = roman_to_int(t)
    except ValueError:
        return None
    return n if 1 <= n <= MAX_SCHEDULE else None


def _scan_schedules(text: str) -> list[_Candidate]:
    atoms: list[_Atom] = []
    for m in _SCHED_ORD_RE.finditer(text):
        n = _schedule_number(m.group("ord"))
        if n:
            atoms.append(_Atom("sched", m.start(), m.end(), n))
    for m in _SCHED_NUM_RE.finditer(text):
        n = _schedule_number(m.group("num"))
        if n:
            atoms.append(_Atom("sched", m.start(), m.end(), n))
    for m in _LIST_NAME_RE.finditer(text):
        number = _LIST_NAME_TO_NUMBER[m.group("name").lower()]
        atoms.append(_Atom("list", m.start(), m.end(), number))
    for m in _LIST_NUM_RE.finditer(text):
        raw = m.group("num").upper()
        number = int(raw) if raw.isdigit() else roman_to_int(raw)
        atoms.append(_Atom("list", m.start(), m.end(), number))
    for m in _ENTRY_RE.finditer(text):
        atoms.append(_Atom("entry", m.start(), m.end(), _normalize_clause(m.group("num"))))

    # Drop atoms overlapping an earlier, longer one.
    atoms.sort(key=lambda a: (a.start, -(a.end - a.start)))
    kept: list[_Atom] = []
    for a in atoms:
        if kept and a.start < kept[-1].end:
            continue
        kept.append(a)

    groups: list[list[_Atom]] = []
    for a in kept:
        if groups:
            g = groups[-1]
            gap = text[g[-1].end : a.start]
            if _SCHED_CONNECTOR_RE.match(gap) and all(x.kind != a.kind for x in g):
                g.append(a)
                continue
        groups.append([a])

    out: list[_Candidate] = []
    for g in groups:
        by_kind = {a.kind: a.value for a in g}
        schedule = by_kind.get("sched")
        list_no = by_kind.get("list")
        entry = by_kind.get("entry")
        if list_no is not None and schedule is None:
            schedule = 7
        if list_no is not None and schedule != 7:
            list_no = None  # Lists exist only in the Seventh Schedule
        if schedule is None:
            continue  # a lone "Entry 97" is too ambiguous to resolve
        start, end = g[0].start, g[-1].end
        out.append(
            _Candidate(
                start,
                end,
                2,
                [
                    LegalReference(
                        kind=RefKind.SCHEDULE,
                        raw=text[start:end],
                        start=start,
                        end=end,
                        schedule=int(schedule),
                        list_number=int(list_no) if list_no is not None else None,
                        entry=str(entry) if entry is not None else None,
                    )
                ],
            )
        )
    return out


def _scan_amendments(text: str) -> list[_Candidate]:
    out: list[_Candidate] = []
    for rx in (_AMEND_ACT_RE, _AMEND_SHORT_RE):
        for m in rx.finditer(text):
            try:
                n = ordinal_to_int(m.group("ord"))
            except ValueError:
                continue
            if not 1 <= n <= MAX_AMENDMENT:
                continue
            year = m.groupdict().get("year")
            out.append(
                _Candidate(
                    m.start(),
                    m.end(),
                    4,
                    [
                        LegalReference(
                            kind=RefKind.AMENDMENT,
                            raw=m.group(0),
                            start=m.start(),
                            end=m.end(),
                            amendment=n,
                            amendment_year=int(year) if year else None,
                        )
                    ],
                )
            )
    return out


def extract_references(
    text: str,
    *,
    allow_bare: bool = False,
    known_articles: Collection[str] | None = None,
) -> list[LegalReference]:
    """Find every constitutional reference in ``text``, in reading order.

    Args:
        text: Statutory text or a user query.
        allow_bare: Also accept Article identifiers without an "Article" prefix,
            such as ``"21A"`` or ``"19(1)(a)"``. Meant for user queries; leave
            off for statutory text, where bare numbers are usually something else.
            A bare plain number like ``"21"`` is never treated as an Article.
        known_articles: Optional set of canonical keys (``{"ART_21A", ...}``).
            When given, bare matches not in it are discarded.
    """
    candidates = (
        _scan_clause_of(text)
        + _scan_article_lists(text)
        + _scan_schedules(text)
        + _scan_parts(text)
        + _scan_amendments(text)
    )
    if allow_bare:
        candidates += _scan_bare_articles(text, known_articles)

    candidates.sort(key=lambda c: (c.start, -(c.end - c.start), c.priority))
    refs: list[LegalReference] = []
    last_end = -1
    for c in candidates:
        if c.start < last_end:
            continue
        refs.extend(c.refs)
        last_end = c.end
    return refs


def canonical_keys(text: str, *, allow_bare: bool = True) -> list[str]:
    """Distinct provision keys in ``text`` (``ART_21A``, ``PART_III``, ...), in order."""
    seen: dict[str, None] = {}
    for ref in extract_references(text, allow_bare=allow_bare):
        seen.setdefault(ref.canonical_key, None)
    return list(seen)


def identifier_tokens(text: str, *, allow_bare: bool = True) -> list[str]:
    """Identifier tokens for BM25 (``art_21a``, ``art_19_1_a``, ``seventh_schedule``)."""
    out: list[str] = []
    for ref in extract_references(text, allow_bare=allow_bare):
        out.extend(ref.tokens)
    return out


# --------------------------------------------------------------------------- #
# Single-value normalizers
# --------------------------------------------------------------------------- #

_SINGLE_ARTICLE_RE = re.compile(
    r"\s*(?:art_|(?:articles?|arts?)(?![A-Za-z])\.?\s*(?:no\.?\s*)?)?"
    rf"(?P<num>\d{{1,3}})\s*(?:{_H}\s*)?(?P<suffix>[A-Za-z]{{1,2}})?"
    rf"(?P<clauses>(?:\s*{_CLAUSE_ATOM})*)\s*",
    re.IGNORECASE,
)


def parse_article(value: str) -> LegalReference:
    """Parse a single Article identifier, clauses included.

    Accepts ``"Article 19(1)(a)"``, ``"Art. 21-A"``, ``"21A"``, ``"ART_21A"``,
    ``"21 A"``. Raises ``ValueError`` for anything else.
    """
    m = _SINGLE_ARTICLE_RE.fullmatch(value)
    if not m:
        raise ValueError(f"Not an Article reference: {value!r}")
    ref = _article_ref(value, m, start=0)
    if ref is None:
        raise ValueError(f"Article number out of range (1-{MAX_ARTICLE}): {value!r}")
    return ref


def normalize_article_id(value: str) -> str:
    """Canonical Article key, ignoring clauses.

    >>> normalize_article_id("Art. 21-A")
    'ART_21A'
    >>> normalize_article_id("39(a)")
    'ART_39'
    """
    return parse_article(value).canonical_key


_SINGLE_PART_RE = re.compile(
    rf"\s*(?:part_|parts?\s*{_H}?\s*)?(?P<num>[IVXLivxl]{{1,5}}|\d{{1,2}})"
    rf"(?:\s*{_H}?\s*(?P<suffix>[A-Ca-c]))?\s*",
    re.IGNORECASE,
)


def normalize_part(value: str) -> str:
    """``"Part IV-A"``, ``"part 4a"``, ``"IVA"``, ``"PART_IVA"`` -> ``"PART_IVA"``."""
    m = _SINGLE_PART_RE.fullmatch(value)
    key = _part_key(m.group("num"), m.group("suffix")) if m else None
    if key is None:
        raise ValueError(f"Not a valid Part of the Constitution: {value!r}")
    return key


def part_display_name(key: str) -> str:
    """``"PART_III"`` -> ``"Part III - Fundamental Rights"``."""
    key = normalize_part(key)
    return f"Part {key.removeprefix('PART_')} - {PART_TITLES[key]}"


def normalize_schedule(value: str) -> str:
    """Canonical Schedule key.

    ``"Seventh Schedule"``, ``"Schedule VII"``, ``"7"``, ``"SCHED_7"`` -> ``"SCHED_7"``;
    ``"Union List"`` or ``"List I of the Seventh Schedule"`` -> ``"SCHED_7_LIST_1"``.
    """
    s = value.strip()
    if re.fullmatch(r"SCHED_\d{1,2}(?:_LIST_[1-3])?(?:_ENTRY_\d{1,3}[A-Z]?)?", s):
        return s
    n = _schedule_number(s)
    if n is not None:
        return f"SCHED_{n}"
    for ref in extract_references(s):
        if ref.kind is RefKind.SCHEDULE:
            return ref.canonical_key
    raise ValueError(f"Not a Schedule reference: {value!r}")


def normalize_amendment(value: str) -> str:
    """``"44th Amendment"``, ``"Constitution (Forty-fourth Amendment) Act, 1978"``,
    ``"forty-fourth"`` or ``"44"`` -> ``"AMEND_44"``."""
    s = value.strip()
    for ref in extract_references(s):
        if ref.kind is RefKind.AMENDMENT:
            return ref.canonical_key
    try:
        n = int(s) if s.isdigit() else ordinal_to_int(s)
    except ValueError as exc:
        raise ValueError(f"Not an Amendment reference: {value!r}") from exc
    if not 1 <= n <= MAX_AMENDMENT:
        raise ValueError(f"Amendment number out of range: {value!r}")
    return f"AMEND_{n}"


def canonicalize(value: str) -> str:
    """Canonical key for a single reference of any kind.

    Tries, in order: Article, Part, Schedule, Amendment.
    """
    for fn in (normalize_article_id, normalize_part, normalize_schedule, normalize_amendment):
        try:
            return fn(value)
        except ValueError:
            continue
    refs = extract_references(value, allow_bare=True)
    if refs:
        return refs[0].canonical_key
    raise ValueError(f"No constitutional reference found in {value!r}")
