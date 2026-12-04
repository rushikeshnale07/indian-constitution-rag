"""Edge cases for the legal numbering normalizer."""

from __future__ import annotations

import pytest

from constitution_rag.normalizer import (
    RefKind,
    canonical_keys,
    canonicalize,
    clause_label,
    clause_prefixes,
    extract_references,
    identifier_tokens,
    int_to_roman,
    normalize_amendment,
    normalize_article_id,
    normalize_part,
    normalize_schedule,
    ordinal_to_int,
    parse_article,
    part_display_name,
    roman_to_int,
)


def keys(text: str, **kw: object) -> list[str]:
    return [r.citation_key for r in extract_references(text, **kw)]  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# 39A vs 39(a): the core disambiguation
# --------------------------------------------------------------------------- #


class TestInsertedArticleVsClause:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("39A", "ART_39A"),
            ("39(a)", "ART_39"),
            ("Article 39A", "ART_39A"),
            ("Article 39(a)", "ART_39"),
            ("Article 39 (a)", "ART_39"),
            ("21A", "ART_21A"),
            ("21-A", "ART_21A"),
            ("Art. 21-A", "ART_21A"),
            ("Art.21A", "ART_21A"),
            ("Art 21A", "ART_21A"),
            ("article 21a", "ART_21A"),
            ("Article 21 A", "ART_21A"),
            ("ART_21A", "ART_21A"),
            ("Article 300-A", "ART_300A"),
            ("Article 300A", "ART_300A"),
            ("300\u2013A", "ART_300A"),  # en dash from PDFs
            ("300\u2011A", "ART_300A"),  # non-breaking hyphen
            ("Article 371J", "ART_371J"),
            ("Article 243ZG", "ART_243ZG"),
            ("Article 51A", "ART_51A"),
            ("Article No. 21", "ART_21"),
        ],
    )
    def test_normalize_article_id(self, raw: str, expected: str) -> None:
        assert normalize_article_id(raw) == expected

    def test_39A_and_39a_are_different_provisions(self) -> None:
        text = "Article 39A provides free legal aid, while Article 39(a) covers livelihood."
        refs = extract_references(text)
        assert [r.canonical_key for r in refs] == ["ART_39A", "ART_39"]
        assert refs[0].clause_path == ()
        assert refs[1].clause_path == ("a",)
        assert refs[1].citation_key == "ART_39(a)"

    def test_21_and_21A_never_share_a_token(self) -> None:
        t21 = set(identifier_tokens("Article 21"))
        t21a = set(identifier_tokens("Article 21A"))
        assert t21 == {"art_21"}
        assert t21a == {"art_21a"}
        assert not t21 & t21a

    def test_inserted_article_with_clause(self) -> None:
        ref = parse_article("Article 21A(1)")
        assert ref.canonical_key == "ART_21A"
        assert ref.clause_path == ("1",)


class TestClauses:
    @pytest.mark.parametrize(
        ("raw", "article", "path"),
        [
            ("Article 19(1)(a)", "19", ("1", "a")),
            ("Article 19 (1) (f)", "19", ("1", "f")),
            ("Article 368(2)", "368", ("2",)),
            ("Article 366(26C)", "366", ("26C",)),
            ("Article 31A(1)(b)", "31A", ("1", "b")),
            ("Article 243(d)", "243", ("d",)),
            ("Article 19(1)(A)", "19", ("1", "a")),  # sloppy capital sub-clause
            ("Article 77(3)(iv)", "77", ("3", "iv")),
        ],
    )
    def test_clause_paths(self, raw: str, article: str, path: tuple[str, ...]) -> None:
        ref = parse_article(raw)
        assert ref.article == article
        assert ref.clause_path == path

    def test_citation_label_and_tokens(self) -> None:
        ref = parse_article("Art. 19(1)(a)")
        assert ref.canonical_key == "ART_19"
        assert ref.citation_key == "ART_19(1)(a)"
        assert ref.label == "Article 19(1)(a)"
        assert ref.clause == "1(a)"
        assert ref.tokens == ["art_19", "art_19_1", "art_19_1_a"]

    def test_clause_of_article_phrasing(self) -> None:
        assert keys("sub-clause (f) of clause (1) of article 19") == ["ART_19(1)(f)"]
        assert keys("clause (2) of Article 368") == ["ART_368(2)"]
        assert keys("clause (a) of Article 19(1)") == ["ART_19(1)(a)"]

    def test_parenthetical_words_are_not_clauses(self) -> None:
        ref = extract_references("Article 21 (life and liberty)")[0]
        assert ref.citation_key == "ART_21"

    def test_clause_helpers(self) -> None:
        assert clause_label(("1", "a")) == "1(a)"
        assert clause_label(()) == ""
        assert clause_prefixes(("1", "a", "ii")) == ["1", "1(a)", "1(a)(ii)"]


class TestArticleLists:
    def test_comma_and_list(self) -> None:
        assert keys("Articles 14, 19(1)(a) and 21") == ["ART_14", "ART_19(1)(a)", "ART_21"]

    def test_hyphenated_inserted_articles_in_list(self) -> None:
        assert keys("Articles 21-A and 300-A") == ["ART_21A", "ART_300A"]

    def test_range_is_expanded(self) -> None:
        refs = extract_references("Articles 245 to 248")
        assert [r.canonical_key for r in refs] == ["ART_245", "ART_246", "ART_247", "ART_248"]
        assert [r.from_range for r in refs] == [False, True, True, False]

    def test_hyphen_range_vs_hyphen_suffix(self) -> None:
        assert keys("Articles 14-18") == ["ART_14", "ART_15", "ART_16", "ART_17", "ART_18"]
        assert keys("Article 14-A") == ["ART_14A"]

    def test_range_with_inserted_endpoints_is_not_expanded(self) -> None:
        assert keys("Articles 243P to 243ZG") == ["ART_243P", "ART_243ZG"]

    def test_list_stops_at_unrelated_words(self) -> None:
        assert keys("Article 21 and Part III") == ["ART_21", "PART_III"]
        assert keys("Article 21 to the citizens") == ["ART_21"]

    def test_years_are_not_articles(self) -> None:
        assert keys("Article 21, 1950") == ["ART_21"]


class TestInvalidArticles:
    @pytest.mark.parametrize(
        "raw", ["Article 0", "Article 396", "Article 999", "Part III", "hello"]
    )
    def test_rejected(self, raw: str) -> None:
        with pytest.raises(ValueError):
            normalize_article_id(raw)

    def test_out_of_range_skipped_in_text(self) -> None:
        assert keys("Article 999 and Article 21") == ["ART_21"]

    def test_ordinals_never_become_suffixes(self) -> None:
        assert keys("Article 21st century", allow_bare=True) == []
        assert keys("the 44th time", allow_bare=True) == []


# --------------------------------------------------------------------------- #
# Bare identifiers in user queries
# --------------------------------------------------------------------------- #


class TestBareQueryMode:
    def test_bare_identifiers_need_opt_in(self) -> None:
        assert keys("what does 21A say?") == []
        assert keys("what does 21A say?", allow_bare=True) == ["ART_21A"]

    def test_bare_clause_chain(self) -> None:
        assert keys("explain 19(1)(a)", allow_bare=True) == ["ART_19(1)(a)"]

    def test_bare_plain_number_is_not_an_article(self) -> None:
        assert keys("I have 21 questions", allow_bare=True) == []

    @pytest.mark.parametrize(
        "text", ["COVID-19 rules", "Form 10A", "Section 3A of the Act", "Rs 300A", "Entry 2A"]
    )
    def test_false_positives_blocked(self, text: str) -> None:
        assert [k for k in keys(text, allow_bare=True) if k.startswith("ART_")] == []

    def test_known_articles_filter(self) -> None:
        known = {"ART_21A", "ART_39A"}
        assert keys("21A vs 5G", allow_bare=True, known_articles=known) == ["ART_21A"]

    def test_21_vs_21A_query(self) -> None:
        assert canonical_keys("Is Article 21 the same as 21A?") == ["ART_21", "ART_21A"]


# --------------------------------------------------------------------------- #
# Parts
# --------------------------------------------------------------------------- #


class TestParts:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Part I", "PART_I"),
            ("Part III", "PART_III"),
            ("part iii", "PART_III"),
            ("Part IVA", "PART_IVA"),
            ("Part IV-A", "PART_IVA"),
            ("Part IV A", "PART_IVA"),
            ("part 4a", "PART_IVA"),
            ("Part IXA", "PART_IXA"),
            ("Part IXB", "PART_IXB"),
            ("Part XIVA", "PART_XIVA"),
            ("Part XXII", "PART_XXII"),
            ("Part 3", "PART_III"),
            ("IVA", "PART_IVA"),
            ("PART_IVA", "PART_IVA"),
        ],
    )
    def test_normalize_part(self, raw: str, expected: str) -> None:
        assert normalize_part(raw) == expected

    @pytest.mark.parametrize("raw", ["Part XXIII", "Part IVB", "Part IIII", "Part VX", "Part 0"])
    def test_invalid_parts(self, raw: str) -> None:
        with pytest.raises(ValueError):
            normalize_part(raw)

    def test_part_I_is_not_article_1(self) -> None:
        refs = extract_references("Part I and Article 1")
        assert [(r.kind, r.canonical_key) for r in refs] == [
            (RefKind.PART, "PART_I"),
            (RefKind.ARTICLE, "ART_1"),
        ]

    def test_pronoun_I_is_not_a_part(self) -> None:
        assert keys("I think Article 21 matters", allow_bare=True) == ["ART_21"]
        assert keys("the part I liked most was the preamble") == []
        assert keys("Part I deals with the Union and its territory") == ["PART_I"]

    def test_part_list(self) -> None:
        assert keys("Parts IX and IXA") == ["PART_IX", "PART_IXA"]

    def test_part_is_not_mistaken_inside_words(self) -> None:
        assert keys("department III") == []

    def test_display_name(self) -> None:
        assert part_display_name("PART_III") == "Part III - Fundamental Rights"
        assert part_display_name("Part IVA") == "Part IVA - Fundamental Duties"


# --------------------------------------------------------------------------- #
# Schedules
# --------------------------------------------------------------------------- #


class TestSchedules:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Seventh Schedule", "SCHED_7"),
            ("seventh schedule", "SCHED_7"),
            ("Schedule VII", "SCHED_7"),
            ("Schedule 7", "SCHED_7"),
            ("7th Schedule", "SCHED_7"),
            ("Sch. VII", "SCHED_7"),
            ("VII", "SCHED_7"),
            ("7", "SCHED_7"),
            ("SCHED_7", "SCHED_7"),
            ("Tenth Schedule", "SCHED_10"),
            ("Twelfth Schedule", "SCHED_12"),
            ("Union List", "SCHED_7_LIST_1"),
            ("State List", "SCHED_7_LIST_2"),
            ("Concurrent List", "SCHED_7_LIST_3"),
            ("List II", "SCHED_7_LIST_2"),
            ("List-III", "SCHED_7_LIST_3"),
            ("List I of the Seventh Schedule", "SCHED_7_LIST_1"),
            ("Entry 97 of List I", "SCHED_7_LIST_1_ENTRY_97"),
            ("Entry 17A of List III", "SCHED_7_LIST_3_ENTRY_17A"),
            ("Union List, Entry 97", "SCHED_7_LIST_1_ENTRY_97"),
            ("Entry 97 of List I of the Seventh Schedule", "SCHED_7_LIST_1_ENTRY_97"),
        ],
    )
    def test_normalize_schedule(self, raw: str, expected: str) -> None:
        assert normalize_schedule(raw) == expected

    @pytest.mark.parametrize("raw", ["Thirteenth Schedule", "Schedule 13", "Entry 97"])
    def test_invalid_or_ambiguous(self, raw: str) -> None:
        with pytest.raises(ValueError):
            normalize_schedule(raw)

    def test_separate_mentions_are_not_merged(self) -> None:
        assert keys("State List; Schedule VII") == ["SCHED_7_LIST_2", "SCHED_7"]
        assert keys("Entry 5 of List I and Entry 6 of List II") == [
            "SCHED_7_LIST_1_ENTRY_5",
            "SCHED_7_LIST_2_ENTRY_6",
        ]

    def test_schedule_tokens(self) -> None:
        assert identifier_tokens("Entry 97 of the Union List") == [
            "sched_7",
            "seventh_schedule",
            "sched_7_list_1",
            "union_list",
            "sched_7_list_1_entry_97",
        ]

    def test_entry_is_not_bare_article(self) -> None:
        assert keys("Entry 2A of List I", allow_bare=True) == ["SCHED_7_LIST_1_ENTRY_2A"]

    def test_schedule_label(self) -> None:
        ref = extract_references("Entry 97 of List I")[0]
        assert ref.label == "Seventh Schedule, List I (Union List), Entry 97"


# --------------------------------------------------------------------------- #
# Amendments
# --------------------------------------------------------------------------- #


class TestAmendments:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("44th Amendment", "AMEND_44"),
            ("42nd Constitutional Amendment", "AMEND_42"),
            ("Forty-fourth Amendment", "AMEND_44"),
            ("Constitution (Forty-fourth Amendment) Act, 1978", "AMEND_44"),
            ("Constitution (One Hundred and First Amendment) Act, 2016", "AMEND_101"),
            ("Constitution (Eighty-sixth Amendment) Act, 2002", "AMEND_86"),
            ("Constitution (Seventh Amendment) Act, 1956", "AMEND_7"),
            ("forty-fourth", "AMEND_44"),
            ("44", "AMEND_44"),
        ],
    )
    def test_normalize_amendment(self, raw: str, expected: str) -> None:
        assert normalize_amendment(raw) == expected

    def test_act_year_captured(self) -> None:
        ref = extract_references("Constitution (Forty-fourth Amendment) Act, 1978")[0]
        assert ref.amendment == 44
        assert ref.amendment_year == 1978

    def test_footnote_with_article_and_amendment(self) -> None:
        text = (
            "Ins. by the Constitution (Eighty-sixth Amendment) Act, 2002, s. 2 "
            "(w.e.f. 1-4-2010). Article 21A."
        )
        assert canonical_keys(text, allow_bare=False) == ["AMEND_86", "ART_21A"]


# --------------------------------------------------------------------------- #
# Numerals and generic helpers
# --------------------------------------------------------------------------- #


class TestNumerals:
    @pytest.mark.parametrize(
        ("roman", "value"),
        [("I", 1), ("IV", 4), ("IX", 9), ("XIV", 14), ("XXII", 22), ("xix", 19), ("CCCXCV", 395)],
    )
    def test_roman_round_trip(self, roman: str, value: int) -> None:
        assert roman_to_int(roman) == value
        assert int_to_roman(value) == roman.upper()

    @pytest.mark.parametrize("bad", ["", "IIII", "VX", "IC", "ABC"])
    def test_bad_roman(self, bad: str) -> None:
        with pytest.raises(ValueError):
            roman_to_int(bad)

    @pytest.mark.parametrize(
        ("text", "value"),
        [
            ("first", 1),
            ("Seventh", 7),
            ("twelfth", 12),
            ("Twentieth", 20),
            ("Forty-fourth", 44),
            ("forty fourth", 44),
            ("Ninety-ninth", 99),
            ("Hundredth", 100),
            ("One Hundred and First", 101),
            ("One Hundred and Sixth", 106),
            ("44th", 44),
            ("1st", 1),
        ],
    )
    def test_ordinals(self, text: str, value: int) -> None:
        assert ordinal_to_int(text) == value

    def test_bad_ordinal(self) -> None:
        with pytest.raises(ValueError):
            ordinal_to_int("umpteenth")


class TestCanonicalize:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Art. 21-A", "ART_21A"),
            ("Part IVA", "PART_IVA"),
            ("Schedule VII", "SCHED_7"),
            ("Union List", "SCHED_7_LIST_1"),
            ("44th Amendment", "AMEND_44"),
        ],
    )
    def test_canonicalize(self, raw: str, expected: str) -> None:
        assert canonicalize(raw) == expected

    def test_nothing_found(self) -> None:
        with pytest.raises(ValueError):
            canonicalize("what is the basic structure doctrine?")

    def test_spans_point_into_text(self) -> None:
        text = "See Art. 21-A, Part IVA and the Union List."
        for ref in extract_references(text):
            assert text[ref.start : ref.end] == ref.raw

    def test_mixed_query_order(self) -> None:
        text = (
            "Does Article 19(1)(f) still apply, or was it repealed by the 44th Amendment "
            "like Article 31 in Part III?"
        )
        assert keys(text) == ["ART_19(1)(f)", "AMEND_44", "ART_31", "PART_III"]
