"""Streamlit UI: ``crag ui`` or ``streamlit run src/constitution_rag/app.py``."""

from __future__ import annotations

import re
from typing import Any

import streamlit as st

from constitution_rag.config import Settings
from constitution_rag.generator import (
    GroundedGenerator,
    LLMError,
    LLMProvider,
    OllamaProvider,
    provider_from_settings,
    provision_index,
)
from constitution_rag.retriever import HybridRetriever
from constitution_rag.schemas import GroundedAnswer, RetrievalHit

EXAMPLES = [
    "Is Article 21A different from Article 21?",
    "What does Article 39(a) require, and how is it different from Article 39A?",
    "What are the fundamental duties of citizens?",
    "Which list gives Parliament its residuary power of legislation?",
    "Is the right to property still a fundamental right?",
    "Can the President dissolve the Lok Sabha?",
]

st.set_page_config(page_title="Constitution of India Q&A", page_icon="⚖️", layout="wide")


@st.cache_resource(show_spinner="Loading the index ...")
def load_retriever(dense: bool, rerank: bool) -> tuple[HybridRetriever, str | None]:
    s = Settings.from_env()
    if not dense:
        return HybridRetriever.from_settings(s, dense=False, use_reranker=rerank), None
    try:
        return HybridRetriever.from_settings(s, dense=True, use_reranker=rerank), None
    except Exception as exc:  # model download or index failure: keep working on BM25
        note = f"Dense search unavailable ({exc.__class__.__name__}: {exc}). Using BM25 only."
        return HybridRetriever.from_settings(s, dense=False, use_reranker=False), note


@st.cache_resource
def load_provider(kind: str, model: str) -> LLMProvider:
    s = Settings.from_env()
    update: dict[str, Any] = {"llm_provider": kind}
    if model:
        update["ollama_model" if kind == "ollama" else "api_model"] = model
    return provider_from_settings(s.model_copy(update=update))


def sidebar(s: Settings) -> dict[str, Any]:
    st.sidebar.header("Settings")
    kind = st.sidebar.selectbox(
        "LLM provider",
        ["ollama", "anthropic", "openai"],
        index=["ollama", "anthropic", "openai"].index(s.llm_provider)
        if s.llm_provider in ("ollama", "anthropic", "openai")
        else 0,
    )
    default_model = {
        "ollama": s.ollama_model,
        "anthropic": s.api_model or "claude-opus-5-5",
        "openai": s.api_model,
    }[kind]
    model = st.sidebar.text_input("Model", value=default_model)
    if kind == "ollama":
        try:
            pulled = OllamaProvider(model, s.ollama_base_url).available_models()
            if model not in pulled and f"{model}:latest" not in pulled:
                st.sidebar.warning(f"`{model}` is not pulled. Run `ollama pull {model}`.")
        except LLMError as exc:
            st.sidebar.error(str(exc))
    k = st.sidebar.slider("Passages to retrieve", 3, 12, s.top_k)
    dense = st.sidebar.toggle("Dense search (bge-base)", value=True)
    rerank = st.sidebar.toggle(
        "Cross-encoder reranker",
        value=s.use_reranker,
        help="More accurate, slower, ~1 GB more memory.",
    )
    inactive = st.sidebar.radio(
        "Omitted / repealed provisions",
        ["Demote unless asked", "Include", "Exclude"],
        index=0,
    )
    show_scores = st.sidebar.toggle("Show retrieval scores", value=False)
    return {
        "kind": kind,
        "model": model,
        "k": k,
        "dense": dense,
        "rerank": rerank,
        "include_inactive": {"Demote unless asked": None, "Include": True, "Exclude": False}[
            inactive
        ],
        "show_scores": show_scores,
    }


def render_sources(hits: list[RetrievalHit], cited: set[str], show_scores: bool) -> None:
    for i, h in enumerate(hits, start=1):
        m = h.chunk.metadata
        mark = "✅ " if m.article_number in cited else ""
        status = "" if m.is_in_force else f" · {m.status.value.upper()}"
        title = f" - {m.article_title}" if m.article_title else ""
        with st.expander(f"{mark}{i}. {m.citation}{title}{status}"):
            if m.part:
                st.caption(
                    f"{m.part.replace('_', ' ')} · {m.part_title or ''}"
                    + (f" · {m.chapter}" if m.chapter else "")
                )
            body = h.chunk.text.split("\n", 1)[-1]
            st.text(body)
            if m.amendment_history:
                st.caption("Amendments: " + " | ".join(a.raw_text for a in m.amendment_history))
            if show_scores:
                st.caption(
                    f"score {h.score:.4f} · BM25 rank {h.bm25_rank or '-'} · dense rank "
                    f"{h.dense_rank or '-'}"
                    + (f" · rerank {h.rerank_score:.2f}" if h.rerank_score is not None else "")
                    + (" · exact match" if h.exact_match_boost else "")
                )


def render_answer(ans: GroundedAnswer, show_scores: bool) -> None:
    text = re.sub(r"(\[(?:Article|Preamble|[A-Z][a-z]+ Schedule)[^\]]*\])", r"**\1**", ans.answer)
    st.markdown(text)
    if ans.refused:
        st.info("The retrieved provisions did not answer this. Try naming an Article or Part.")
    elif ans.verified:
        st.success(
            f"All {len(ans.citations)} citation(s) checked against the retrieved text"
            + (" (after one repair pass)." if ans.repaired else ".")
        )
    else:
        st.warning("Some claims could not be tied to the retrieved text.")
    for w in ans.warnings:
        st.caption(f"Note: {w}")
    cited = {c.provision for c in ans.citations}
    st.markdown("**Sources**")
    render_sources(ans.hits, cited, show_scores)
    st.caption(f"Model: {ans.model}")


def main() -> None:
    s = Settings.from_env()
    opts = sidebar(s)
    st.title("Constitution of India Q&A")
    st.caption(
        "Answers come only from the official text (Legislative Department edition) and "
        "cite it as [Article X(Y), Part Z]. Not legal advice."
    )

    try:
        retriever, note = load_retriever(opts["dense"], opts["rerank"])
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    if note:
        st.warning(note)

    history: list[GroundedAnswer] = st.session_state.setdefault("history", [])
    cols = st.columns(3)
    clicked = None
    for i, q in enumerate(EXAMPLES):
        if cols[i % 3].button(q, use_container_width=True):
            clicked = q

    for past in history:
        with st.chat_message("user"):
            st.markdown(past.question)
        with st.chat_message("assistant"):
            render_answer(past, opts["show_scores"])

    question = st.chat_input("Ask about any Article, Part or Schedule") or clicked
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            provider = load_provider(opts["kind"], opts["model"])
            generator = GroundedGenerator(provider, provision_index(retriever.chunks))
            with st.spinner("Searching the text ..."):
                hits = retriever.retrieve(
                    question, opts["k"], include_inactive=opts["include_inactive"]
                )
            with st.spinner(f"Writing the answer with {provider.name} ..."):
                ans = generator.generate(question, hits)
        except LLMError as exc:
            st.error(str(exc))
            return
        render_answer(ans, opts["show_scores"])
    history.append(ans)


main()
