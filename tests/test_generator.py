"""Grounded generation: citation checking, repair, and the LLM providers."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

import httpx
import pytest

from constitution_rag.chunker import chunk_constitution
from constitution_rag.config import Settings
from constitution_rag.generator import (
    NOT_FOUND,
    AnthropicProvider,
    GroundedGenerator,
    LLMError,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProvisionInfo,
    build_messages,
    check_citations,
    format_citation,
    provider_from_settings,
    provision_index,
    wants_case_law,
)
from constitution_rag.parser import ParsedConstitution
from constitution_rag.schemas import Chunk, RetrievalHit


@pytest.fixture(scope="module")
def chunks(sample_doc: ParsedConstitution) -> list[Chunk]:
    return chunk_constitution(sample_doc)


@pytest.fixture(scope="module")
def provisions(chunks: list[Chunk]) -> dict[str, ProvisionInfo]:
    return provision_index(chunks)


def hits_for(chunks: list[Chunk], *keys: str) -> list[RetrievalHit]:
    by_key = {c.metadata.article_number: c for c in chunks}
    return [RetrievalHit(chunk=by_key[k], score=1.0 / (i + 1)) for i, k in enumerate(keys)]


class ScriptedLLM:
    """Returns canned replies in order and records what it was sent."""

    name = "scripted"

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, list[dict[str, str]]]] = []

    def chat(self, system: str, messages: Sequence[dict[str, str]]) -> str:
        self.calls.append((system, list(messages)))
        return self.replies.pop(0)


# -- formatting ------------------------------------------------------------------ #


def test_format_citation(provisions: dict[str, ProvisionInfo]) -> None:
    assert format_citation(provisions["ART_21A"]) == "[Article 21A, Part III]"
    assert format_citation(provisions["ART_19"], "1(a)") == "[Article 19(1)(a), Part III]"
    assert format_citation(provisions["ART_39"], "a") == "[Article 39(a), Part IV]"
    assert format_citation(provisions["ART_51A"]) == "[Article 51A, Part IVA]"
    assert format_citation(provisions["PREAMBLE"]) == "[Preamble]"
    assert format_citation(provisions["SCHED_7_LIST_1"], "2A") == (
        "[Seventh Schedule, List I, Entry 2A]"
    )


# -- citation checking ------------------------------------------------------------ #


def test_valid_citations_are_canonicalized(chunks: list[Chunk], provisions: dict) -> None:
    hits = hits_for(chunks, "ART_21A", "ART_21", "ART_19")
    check = check_citations(
        "Education is a right [Art. 21-A]. Life is protected [article 21, part iii]. "
        "Speech too [Article 19(1)(a), Part III].",
        hits,
        provisions,
    )
    assert check.ok and not check.issues
    assert "[Article 21A, Part III]" in check.text
    assert "[Article 21, Part III]" in check.text
    assert [c.text for c in check.citations] == [
        "[Article 21A, Part III]",
        "[Article 21, Part III]",
        "[Article 19(1)(a), Part III]",
    ]


def test_wrong_part_is_corrected_with_a_warning(chunks: list[Chunk], provisions: dict) -> None:
    check = check_citations(
        "Education [Article 21A, Part IV].", hits_for(chunks, "ART_21A"), provisions
    )
    assert check.ok and "[Article 21A, Part III]" in check.text
    assert any("Part III" in w for w in check.warnings)


def test_source_numbers_become_citations(chunks: list[Chunk], provisions: dict) -> None:
    check = check_citations(
        "Free legal aid [Source 2]; see also [S1].",
        hits_for(chunks, "ART_39", "ART_39A"),
        provisions,
    )
    assert "[Article 39A, Part IV]" in check.text and "[Article 39, Part IV]" in check.text


def test_near_miss_citation_is_flagged(chunks: list[Chunk], provisions: dict) -> None:
    """39A was retrieved; citing 39(a) is a different provision."""
    check = check_citations(
        "Legal aid [Article 39A, Part IV]. Livelihood [Article 21, Part III].",
        hits_for(chunks, "ART_39A"),
        provisions,
    )
    assert [i.problem for i in check.issues] == ["not_in_sources"]
    assert "Article 21" in check.issues[0].detail


def test_unknown_provision_and_clause(chunks: list[Chunk], provisions: dict) -> None:
    hits = hits_for(chunks, "ART_19", "ART_39")
    check = check_citations(
        "A [Article 19(1)(z), Part III]. B [Article 39(c), Part IV]. C [Article 400, Part XXII]. "
        "D [Article 19(1), Part III]. E [Article 19(1)(a), Part III].",
        hits,
        provisions,
    )
    problems = sorted(i.problem for i in check.issues)
    assert problems == ["unknown_clause", "unknown_clause", "unknown_provision"]
    assert {c.text for c in check.citations} == {
        "[Article 19(1), Part III]",
        "[Article 19(1)(a), Part III]",
    }


def test_schedule_entries(chunks: list[Chunk], provisions: dict) -> None:
    hits = hits_for(chunks, "SCHED_7_LIST_1")
    check = check_citations(
        "Defence [Seventh Schedule, List I (Union List), Entry 1]. "
        "Other [Schedule VII, List I, Entry 97].",
        hits,
        provisions,
    )
    assert [c.text for c in check.citations] == ["[Seventh Schedule, List I, Entry 1]"]
    assert [i.problem for i in check.issues] == ["unknown_clause"]


def test_quoted_brackets_are_not_citations(chunks: list[Chunk], provisions: dict) -> None:
    check = check_citations(
        "It reads [SOVEREIGN SOCIALIST SECULAR] [Preamble].",
        hits_for(chunks, "PREAMBLE"),
        provisions,
    )
    assert check.ok and "[SOVEREIGN SOCIALIST SECULAR]" in check.text


def test_multiple_citations_in_one_bracket(chunks: list[Chunk], provisions: dict) -> None:
    check = check_citations(
        "Both [Articles 21 and 21A, Part III].", hits_for(chunks, "ART_21", "ART_21A"), provisions
    )
    assert "[Article 21A, Part III; Article 21, Part III]" in check.text or (
        "[Article 21, Part III; Article 21A, Part III]" in check.text
    )


def test_drop_invalid_removes_bad_citations(chunks: list[Chunk], provisions: dict) -> None:
    check = check_citations(
        "Good [Article 21, Part III]. Bad [Article 21A, Part III].",
        hits_for(chunks, "ART_21"),
        provisions,
        drop_invalid=True,
    )
    assert check.text == "Good [Article 21, Part III]. Bad."
    assert len(check.issues) == 1


def test_case_law_section_is_not_checked(chunks: list[Chunk], provisions: dict) -> None:
    answer = (
        "Life and liberty are protected [Article 21, Part III].\n\n"
        "### Case law (general knowledge, not from the sources)\n"
        "Maneka Gandhi v. Union of India (1978) read [Article 14] with it."
    )
    check = check_citations(answer, hits_for(chunks, "ART_21"), provisions)
    assert check.ok and "Maneka Gandhi" in check.text


def test_refusal_and_inactive_warning(chunks: list[Chunk], provisions: dict) -> None:
    check = check_citations(NOT_FOUND, hits_for(chunks, "ART_21"), provisions)
    assert check.refused and check.ok
    check = check_citations(
        "It was omitted [Article 31, Part III].", hits_for(chunks, "ART_31"), provisions
    )
    assert check.citations[0].in_force is False
    assert any("no longer in force" in w for w in check.warnings)


def test_uncited_passages_are_counted(chunks: list[Chunk], provisions: dict) -> None:
    check = check_citations(
        "Article 21 protects the life and personal liberty of every person.\n"
        "- It applies to citizens and non-citizens alike [Article 21, Part III].",
        hits_for(chunks, "ART_21"),
        provisions,
    )
    assert check.uncited_passages == 1


# -- prompt ------------------------------------------------------------------------ #


def test_prompt_lists_sources_with_citations(chunks: list[Chunk], provisions: dict) -> None:
    hits = hits_for(chunks, "ART_21A", "ART_31")
    system, user = build_messages("Is education a fundamental right?", hits, provisions)
    assert "SOURCE 1. Cite as: [Article 21A, Part III] (in force)" in user
    assert "SOURCE 2. Cite as: [Article 31, Part III] (OMITTED)" in user
    assert "Eighty-sixth Amendment" in user
    assert user.rstrip().endswith("QUESTION: Is education a fundamental right?")
    assert "Do not discuss court judgments" in system


def test_case_law_only_when_asked() -> None:
    assert wants_case_law("How has the Supreme Court interpreted Article 21?")
    assert wants_case_law("What did Kesavananda Bharati v. State of Kerala hold?")
    assert not wants_case_law("What does Article 21 say?")


# -- generator --------------------------------------------------------------------- #


def test_generate_clean_answer(chunks: list[Chunk], provisions: dict) -> None:
    llm = ScriptedLLM("Every child aged six to fourteen [Article 21A, Part III].")
    ans = GroundedGenerator(llm, provisions).generate(
        "Right to education?", hits_for(chunks, "ART_21A")
    )
    assert ans.verified and not ans.repaired and len(llm.calls) == 1
    assert ans.citations[0].provision == "ART_21A"


def test_generate_repairs_once(chunks: list[Chunk], provisions: dict) -> None:
    llm = ScriptedLLM(
        "Education is guaranteed [Article 21, Part III].",  # wrong: 21 not retrieved
        "Education is guaranteed [Article 21A, Part III].",
    )
    ans = GroundedGenerator(llm, provisions).generate(
        "Right to education?", hits_for(chunks, "ART_21A")
    )
    assert ans.verified and ans.repaired
    repair_prompt = llm.calls[1][1][-1]["content"]
    assert "Article 21 was not among the retrieved sources" in repair_prompt
    assert "[Article 21A, Part III]" in repair_prompt
    assert llm.calls[1][1][1] == {
        "role": "assistant",
        "content": "Education is guaranteed [Article 21, Part III].",
    }


def test_generate_repairs_missing_citations(chunks: list[Chunk], provisions: dict) -> None:
    llm = ScriptedLLM("Education is a right.", "Education is a right [Article 21A, Part III].")
    ans = GroundedGenerator(llm, provisions).generate("q", hits_for(chunks, "ART_21A"))
    assert ans.verified and ans.repaired
    assert "no citations" in llm.calls[1][1][-1]["content"]


def test_generate_drops_citations_that_stay_wrong(chunks: list[Chunk], provisions: dict) -> None:
    bad = "Education [Article 21A, Part III] and life [Article 21, Part III]."
    llm = ScriptedLLM(bad, bad)
    ans = GroundedGenerator(llm, provisions).generate("q", hits_for(chunks, "ART_21A"))
    assert not ans.verified and ans.repaired
    assert ans.answer == "Education [Article 21A, Part III] and life."
    assert [i.problem for i in ans.issues] == ["not_in_sources"]
    assert any("Removed 1 citation" in w for w in ans.warnings)


def test_generate_without_hits_refuses_without_calling_llm() -> None:
    llm = ScriptedLLM()
    ans = GroundedGenerator(llm).generate("Anything?", [])
    assert ans.refused and ans.answer == NOT_FOUND and not llm.calls


def test_generate_refusal_is_verified(chunks: list[Chunk], provisions: dict) -> None:
    ans = GroundedGenerator(ScriptedLLM(NOT_FOUND), provisions).generate(
        "Who won the 2024 election?", hits_for(chunks, "ART_52")
    )
    assert ans.refused and ans.verified and not ans.repaired


# -- providers ---------------------------------------------------------------------- #


def mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ollama_provider_request_and_think_stripping() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "<think>hmm</think>Answer"}}
        )

    p = OllamaProvider("qwen3.5:9b", client=mock_client(handler))
    assert p.chat("sys", [{"role": "user", "content": "hi"}]) == "Answer"
    body = seen[0]
    assert body["model"] == "qwen3.5:9b" and body["stream"] is False and body["think"] is False
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["options"]["num_ctx"] == 8192


def test_ollama_retries_without_think_flag() -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "model does not support thinking"})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    assert OllamaProvider("m", client=mock_client(handler)).chat("s", []) == "ok"
    assert len(bodies) == 2 and "think" not in bodies[1]


def test_ollama_errors_are_actionable() -> None:
    missing = mock_client(lambda r: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(LLMError, match="ollama pull qwen3.5:9b"):
        OllamaProvider("qwen3.5:9b", client=missing).chat("s", [])

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="ollama serve"):
        OllamaProvider("m", client=mock_client(down)).chat("s", [])
    tags = mock_client(lambda r: httpx.Response(200, json={"models": [{"name": "qwen3.5:9b"}]}))
    assert OllamaProvider("m", client=tags).available_models() == ["qwen3.5:9b"]


def test_openai_compatible_provider() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer k"
        body = json.loads(request.content)
        assert body["messages"][0]["role"] == "system" and body["model"] == "local"
        return httpx.Response(200, json={"choices": [{"message": {"content": " hi "}}]})

    p = OpenAICompatibleProvider("local", "http://x/v1", api_key="k", client=mock_client(handler))
    assert p.chat("s", [{"role": "user", "content": "q"}]) == "hi"
    with pytest.raises(LLMError):
        OpenAICompatibleProvider("", "")


def test_anthropic_provider_request_shape() -> None:
    anthropic = pytest.importorskip("anthropic")
    import httpx2  # the HTTP library the anthropic SDK is built on

    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "Answer [Article 21, Part III]"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    client = anthropic.Anthropic(
        api_key="test",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    p = AnthropicProvider(client=client)
    assert p.chat("sys", [{"role": "user", "content": "q"}]) == "Answer [Article 21, Part III]"
    body = json.loads(seen[0].content)
    assert body["model"] == "claude-opus-5-5" and body["system"] == "sys"
    assert body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default" and "temperature" not in body
    assert "server-side-fallback-2026-07-01" in seen[0].headers["anthropic-beta"]


def test_anthropic_refusal_raises() -> None:
    class Resp:
        stop_reason = "refusal"
        content: list[object] = []

    class Fake:
        class beta:  # noqa: N801
            class messages:  # noqa: N801
                @staticmethod
                def create(**kw: object) -> Resp:
                    return Resp()

    pytest.importorskip("anthropic")
    with pytest.raises(LLMError, match="declined"):
        AnthropicProvider(client=Fake()).chat("s", [])


def test_provider_from_settings() -> None:
    assert isinstance(provider_from_settings(Settings()), OllamaProvider)
    assert provider_from_settings(Settings()).name == "ollama:qwen3.5:9b"
    with pytest.raises(LLMError):
        provider_from_settings(Settings(llm_provider="nope"))


def test_bold_and_parenthesized_citations_are_accepted(
    chunks: list[Chunk], provisions: dict
) -> None:
    """qwen3.5 sometimes writes **Article 85(2)(b), Part V** instead of brackets."""
    hits = hits_for(chunks, "ART_19", "ART_21")
    check = check_citations(
        "According to **Article 19(1)(a), Part III**, speech is free. Life is protected "
        "(Article 21, Part III). Article 21 is mentioned in prose without a Part.",
        hits,
        provisions,
    )
    assert check.ok
    assert [c.text for c in check.citations] == [
        "[Article 19(1)(a), Part III]",
        "[Article 21, Part III]",
    ]
    assert "According to [Article 19(1)(a), Part III], speech" in check.text
    assert "Article 21 is mentioned in prose" in check.text
