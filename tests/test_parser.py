"""Parser tests: layout handling on a fixture, then checks on the full document."""

from __future__ import annotations

import pytest

from constitution_rag.parser import (
    ParsedConstitution,
    RawPage,
    load_pages_from_text,
    parse_constitution,
    parse_footnote,
)
from constitution_rag.schemas import ProvisionStatus

# --------------------------------------------------------------------------- #
# Page handling
# --------------------------------------------------------------------------- #


def test_pages_split_on_blank_lines() -> None:
    pages = load_pages_from_text("A\nB\n\nC\r\nD\n \nE")
    assert [p.lines for p in pages] == [["A", "B"], ["C", "D"], ["E"]]


def test_stray_blank_before_footnotes_stays_on_page() -> None:
    pages = load_pages_from_text(
        "body line\n\n1. Ins. by the Constitution (Forty-second Amendment) Act"
    )
    assert len(pages) == 1


def test_headers_page_numbers_and_running_heads_removed(sample_doc: ParsedConstitution) -> None:
    text = "\n".join(p.text for p in sample_doc.provisions)
    assert "THE CONSTITUTION OF INDIA" not in text
    assert "(Part III.—Fundamental Rights)" not in text
    assert "\n10\n" not in text


def test_contents_and_appendix_are_skipped(sample_doc: ParsedConstitution) -> None:
    assert sample_doc.provisions[0].key == "PREAMBLE"
    assert "Short title" not in sample_doc.provisions[-1].text


# --------------------------------------------------------------------------- #
# Articles and structure
# --------------------------------------------------------------------------- #


def test_article_keys_in_order(sample_doc: ParsedConstitution) -> None:
    assert sample_doc.article_keys == [
        "ART_1",
        "ART_2A",
        "ART_19",
        "ART_21",
        "ART_21A",
        "ART_31",
        "ART_31D",
        "ART_39",
        "ART_39A",
        "ART_51A",
        "ART_52",
    ]


def test_39A_is_its_own_article_not_a_clause_of_39(sample_doc: ParsedConstitution) -> None:
    art39 = sample_doc.get("ART_39")
    art39a = sample_doc.get("ART_39A")
    assert art39.clauses_present == ["a", "b"]
    assert "free legal aid" not in art39.text
    assert art39a.title == "Equal justice and free legal aid"
    assert art39a.part == "PART_IV"


def test_inserted_article_after_marker_line(sample_doc: ParsedConstitution) -> None:
    art = sample_doc.get("ART_21A")
    assert art.title == "Right to education"
    assert art.text.startswith("[21A. Right to education.")
    assert [(n.action, n.amendment) for n in art.amendment_history] == [("inserted", "AMEND_86")]
    assert art.amendment_history[0].effective_date == "2010-04-01"


def test_part_heading_after_marker(sample_doc: ParsedConstitution) -> None:
    art = sample_doc.get("ART_51A")
    assert art.part == "PART_IVA"
    assert art.part_title == "Fundamental Duties"


def test_chapter_and_subheading(sample_doc: ParsedConstitution) -> None:
    assert sample_doc.get("ART_19").chapter == "Right to Freedom"
    assert sample_doc.get("ART_52").chapter == (
        "Chapter I - The Executive / The President and Vice-President"
    )


def test_clause_hierarchy(sample_doc: ParsedConstitution) -> None:
    art1 = sample_doc.get("ART_1")
    assert art1.clauses_present == ["1", "2", "3", "3(a)", "3(b)", "3(c)"]
    # Wrapped line "and" stays inside sub-clause (b).
    seg_b = next(s for s in art1.segments if s.label == "3(b)")
    assert seg_b.text.endswith("First Schedule; and")


def test_roman_items_and_letter_i(sample_doc: ParsedConstitution) -> None:
    assert "6(i)" in sample_doc.get("ART_19").clauses_present
    # (i) after (h) is a sub-clause letter, not a Roman numeral.
    assert sample_doc.get("ART_51A").clauses_present == ["a", "h", "i", "j"]


def test_omitted_subclause_flagged(sample_doc: ParsedConstitution) -> None:
    art19 = sample_doc.get("ART_19")
    assert art19.omitted_clauses == ["1(f)"]
    assert art19.status is ProvisionStatus.ACTIVE


@pytest.mark.parametrize("key", ["ART_2A", "ART_31", "ART_31D"])
def test_omitted_articles(sample_doc: ParsedConstitution, key: str) -> None:
    art = sample_doc.get(key)
    assert art.status is ProvisionStatus.OMITTED
    assert art.amendment_history[0].action == "omitted"


def test_glued_marker_split_from_article_number(sample_doc: ParsedConstitution) -> None:
    art = sample_doc.get("ART_31D")  # "731D." in the source: marker 7 + Article 31D
    assert art.title == "Saving of laws in respect of anti-national activities"
    assert ("inserted", "AMEND_42") in [(n.action, n.amendment) for n in art.amendment_history]


def test_footnotes_attach_by_marker(sample_doc: ParsedConstitution) -> None:
    art1 = sample_doc.get("ART_1")
    assert [(n.action, n.amendment) for n in art1.amendment_history] == [("substituted", "AMEND_7")]
    art2a = sample_doc.get("ART_2A")
    assert ("inserted", "AMEND_35") in [(n.action, n.amendment) for n in art2a.amendment_history]


def test_ibid_resolves_previous_amendment(sample_doc: ParsedConstitution) -> None:
    notes = sample_doc.get("ART_19").amendment_history
    omitted = next(n for n in notes if n.action == "omitted")
    assert omitted.amendment == "AMEND_44"


def test_footnotes_printed_above_body(sample_doc: ParsedConstitution) -> None:
    art19 = sample_doc.get("ART_19")
    assert ("substituted", "AMEND_1") in [(n.action, n.amendment) for n in art19.amendment_history]
    assert "Subs. by" not in art19.text


def test_markers_removed_from_text(sample_doc: ParsedConstitution) -> None:
    pre = sample_doc.get("PREAMBLE").text
    assert "[SOVEREIGN SOCIALIST SECULAR DEMOCRATIC REPUBLIC]" in pre
    assert "1[" not in sample_doc.get("ART_19").text


def test_seventh_schedule_lists(sample_doc: ParsedConstitution) -> None:
    union = sample_doc.get("SCHED_7_LIST_1")
    assert union.label == "Seventh Schedule, List I (Union List)"
    assert union.clauses_present == ["1", "2", "2A", "3"]
    assert sample_doc.get("SCHED_7_LIST_2").clauses_present == ["1", "2"]
    assert union.amendment_history[0].amendment == "AMEND_42"


def test_devanagari_lines_dropped() -> None:
    page = RawPage(
        index=1,
        lines=[
            "THE CONSTITUTION OF INDIA",
            "PREAMBLE",
            "WE, THE PEOPLE OF INDIA,",
            "भारत का संविधान",
        ],
    )
    doc = parse_constitution([page])
    assert "भारत" not in doc.get("PREAMBLE").text


# --------------------------------------------------------------------------- #
# Footnote parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "action", "amendment", "date"),
    [
        (
            "Ins. by the Constitution (Eighty-sixth Amendment) Act, 2002, s. 2 (w.e.f. 1-4-2010).",
            "inserted",
            "AMEND_86",
            "2010-04-01",
        ),
        (
            "Subs. by the Constitution (Forty-second Amendment) Act, 1976, s.2, for "
            "“SOVEREIGN DEMOCRATIC REPUBLIC” (w.e.f. 3-1-1977).",
            "substituted",
            "AMEND_42",
            "1977-01-03",
        ),
        (
            "Cl. (2) omitted by the Constitution (Forty-fourth Amendment) Act, 1978, s. 17",
            "omitted",
            "AMEND_44",
            None,
        ),
        (
            "Entries 2 to 30 renumbered as entries 3 to 31 respectively by the Andhra Pradesh "
            "Reorganisation Act, 2014",
            "renumbered",
            None,
            None,
        ),
        (
            "Added by the State of Nagaland Act, 1962 (27 of 1962), s. 4 (w.e.f. 1-12-1963).",
            "inserted",
            None,
            "1963-12-01",
        ),
        (
            "Paragraph 2 has been amended in its application to the State of Assam",
            "amended",
            None,
            None,
        ),
        (
            "Subs. by the Government of Union Territories (Amendment) Act, 1971 "
            "(w.r.e.f. 16-2-1972).",
            "substituted",
            None,
            "1972-02-16",
        ),
    ],
)
def test_parse_footnote(text: str, action: str, amendment: str | None, date: str | None) -> None:
    note = parse_footnote(text)
    assert (note.action, note.amendment, note.effective_date) == (action, amendment, date)


def test_ibid_uses_previous() -> None:
    note = parse_footnote(
        "Subs. by s. 2, ibid., for “Unity of the Nation”", previous_amendment="AMEND_42"
    )
    assert note.amendment == "AMEND_42"


# --------------------------------------------------------------------------- #
# Full document (skipped unless the source is in data/raw/)
# --------------------------------------------------------------------------- #


class TestFullDocument:
    def test_article_count(self, full_doc: ParsedConstitution) -> None:
        # 395 numbered Articles plus ~110 inserted ones; Article 238 is not printed.
        assert 495 <= len(full_doc.article_keys) <= 520
        assert len(full_doc.article_keys) == len(set(full_doc.article_keys))

    @pytest.mark.parametrize(
        ("key", "title", "part"),
        [
            ("ART_1", "Name and territory of the Union", "PART_I"),
            ("ART_14", "Equality before law", "PART_III"),
            ("ART_21", "Protection of life and personal liberty", "PART_III"),
            ("ART_21A", "Right to education", "PART_III"),
            ("ART_32", "Remedies for enforcement of rights conferred by this Part", "PART_III"),
            ("ART_39A", "Equal justice and free legal aid", "PART_IV"),
            ("ART_51A", "Fundamental duties", "PART_IVA"),
            ("ART_243", "Definitions", "PART_IX"),
            ("ART_243P", "Definitions", "PART_IXA"),
            ("ART_243ZH", "Definitions", "PART_IXB"),
            (
                "ART_300A",
                "Persons not to be deprived of property save by authority of law",
                "PART_XII",
            ),
            ("ART_323A", "Administrative tribunals", "PART_XIVA"),
            (
                "ART_368",
                "Power of Parliament to amend the Constitution and procedure therefor",
                "PART_XX",
            ),
            ("ART_371J", "Special provisions with respect to State of Karnataka", "PART_XXI"),
            ("ART_395", "Repeals", "PART_XXII"),
        ],
    )
    def test_key_articles(
        self, full_doc: ParsedConstitution, key: str, title: str, part: str
    ) -> None:
        art = full_doc.get(key)
        assert art.title == title
        assert art.part == part

    def test_every_part_present(self, full_doc: ParsedConstitution) -> None:
        parts = {p.part for p in full_doc.provisions if p.part}
        assert {
            "PART_I",
            "PART_III",
            "PART_IVA",
            "PART_IXA",
            "PART_IXB",
            "PART_XIVA",
            "PART_XXII",
        } <= parts

    @pytest.mark.parametrize(
        "key",
        [
            "ART_2A",
            "ART_31",
            "ART_31D",
            "ART_32A",
            "ART_131A",
            "ART_257A",
            "ART_291",
            "ART_362",
            "ART_379",
            "ART_391",
        ],
    )
    def test_omitted_articles_flagged(self, full_doc: ParsedConstitution, key: str) -> None:
        assert full_doc.get(key).status is ProvisionStatus.OMITTED

    def test_article_19_1_f_omitted(self, full_doc: ParsedConstitution) -> None:
        art = full_doc.get("ART_19")
        assert art.status is ProvisionStatus.ACTIVE
        assert "1(f)" in art.omitted_clauses
        assert {"1(a)", "1(g)", "2", "6"} <= set(art.clauses_present)

    def test_21A_inserted_by_86th(self, full_doc: ParsedConstitution) -> None:
        notes = full_doc.get("ART_21A").amendment_history
        assert ("inserted", "AMEND_86") in [(n.action, n.amendment) for n in notes]

    def test_part_iii_subheadings(self, full_doc: ParsedConstitution) -> None:
        assert full_doc.get("ART_14").chapter == "Right to Equality"
        assert full_doc.get("ART_21").chapter == "Right to Freedom"
        assert full_doc.get("ART_32").chapter == "Right to Constitutional Remedies"

    def test_schedules(self, full_doc: ParsedConstitution) -> None:
        keys = {p.key for p in full_doc.provisions if p.key.startswith("SCHED")}
        assert {f"SCHED_{n}" for n in range(1, 13)} <= keys
        assert {"SCHED_7_LIST_1", "SCHED_7_LIST_2", "SCHED_7_LIST_3"} <= keys
        union = full_doc.get("SCHED_7_LIST_1")
        assert {"1", "2A", "92A", "97"} <= set(union.clauses_present)

    def test_no_footnote_text_left_in_articles(self, full_doc: ParsedConstitution) -> None:
        leaked = [
            p.key
            for p in full_doc.provisions
            if p.status is ProvisionStatus.ACTIVE
            and p.key.startswith("ART_")
            and any(s.text.startswith(("Ins. by", "Subs. by")) for s in p.segments)
        ]
        assert leaked == []

    def test_footnotes_mostly_attached(self, full_doc: ParsedConstitution) -> None:
        assert len(full_doc.footnotes) > 600
        assert len(full_doc.unattached_footnotes) <= 10
