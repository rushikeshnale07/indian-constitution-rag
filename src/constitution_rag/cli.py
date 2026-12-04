"""``crag``: build the index, search, ask, and check the local setup.

crag doctor                       # what is installed, built and running
crag index                        # embed chunks into ChromaDB (once)
crag search "Article 21A"         # ranked passages, no LLM
crag ask "Is 21A different from Article 21?"
crag ui                           # Streamlit app
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from constitution_rag.config import Settings, detect_device
from constitution_rag.generator import LLMError, OllamaProvider, provider_from_settings
from constitution_rag.schemas import GroundedAnswer, RetrievalHit


def _settings(args: argparse.Namespace) -> Settings:
    s = Settings.from_env()
    updates: dict[str, object] = {}
    if getattr(args, "provider", None):
        updates["llm_provider"] = args.provider
    if getattr(args, "model", None):
        key = "ollama_model" if (args.provider or s.llm_provider) == "ollama" else "api_model"
        updates[key] = args.model
    if getattr(args, "rerank", False):
        updates["use_reranker"] = True
    return s.model_copy(update=updates)


def _retriever(args: argparse.Namespace, s: Settings):  # type: ignore[no-untyped-def]
    from constitution_rag.retriever import HybridRetriever

    return HybridRetriever.from_settings(s, dense=not args.no_dense)


def _print_hits(hits: Sequence[RetrievalHit]) -> None:
    for i, h in enumerate(hits, start=1):
        m = h.chunk.metadata
        flags = []
        if h.exact_match_boost:
            flags.append("exact")
        if not m.is_in_force:
            flags.append(m.status.value)
        ranks = f"bm25={h.bm25_rank or '-'} dense={h.dense_rank or '-'}"
        if h.rerank_score is not None:
            ranks += f" rerank={h.rerank_score:.2f}"
        title = f" - {m.article_title}" if m.article_title else ""
        part = f" ({m.part})" if m.part else ""
        print(f"{i:>2}. {m.citation}{title}{part}  [{h.chunk.chunk_id}]")
        print(f"    score={h.score:.4f} {ranks}{'  ' + ','.join(flags) if flags else ''}")


def _print_answer(ans: GroundedAnswer, show_sources: bool) -> None:
    print(ans.answer)
    print()
    status = "verified" if ans.verified else "NOT verified"
    extra = " after one repair pass" if ans.repaired else ""
    print(f"-- citations {status}{extra} | model {ans.model}")
    for w in ans.warnings:
        print(f"-- note: {w}")
    for issue in ans.issues:
        print(f"-- removed [{issue.citation}]: {issue.detail or issue.problem}")
    if show_sources:
        print()
        _print_hits(ans.hits)


def cmd_doctor(args: argparse.Namespace) -> int:
    s = _settings(args)
    ok = True
    print(f"device:      {detect_device()}")
    if s.chunks_path.exists():
        n = sum(1 for line in s.chunks_path.open(encoding="utf-8") if line.strip())
        print(f"chunks:      {n} in {s.chunks_path}")
    else:
        ok = False
        print(f"chunks:      MISSING ({s.chunks_path}); run `python -m constitution_rag.ingest`")
    try:
        from constitution_rag.retriever import ChromaDenseIndex, collection_name

        idx = ChromaDenseIndex(s.chroma_dir, collection_name(s.embedding_model))
        print(
            f"dense index: {idx.count()} vectors ({s.embedding_model})"
            + ("" if idx.count() else "; run `crag index`")
        )
    except ImportError:
        ok = False
        print('dense index: chromadb not installed; pip install -e ".[retrieval]"')
    if s.llm_provider == "ollama":
        try:
            models = OllamaProvider(s.ollama_model, s.ollama_base_url).available_models()
        except LLMError as exc:
            ok = False
            print(f"ollama:      {exc}")
        else:
            have = s.ollama_model in models or f"{s.ollama_model}:latest" in models
            ok = ok and have
            print(
                f"ollama:      running; {s.ollama_model} "
                + ("pulled" if have else f"NOT pulled; run `ollama pull {s.ollama_model}`")
            )
    else:
        print(f"llm:         {s.llm_provider} ({s.api_model or 'default model'})")
    return 0 if ok else 1


def cmd_index(args: argparse.Namespace) -> int:
    from constitution_rag.retriever import (
        ChromaDenseIndex,
        SentenceTransformerEmbedder,
        build_dense_index,
        collection_name,
        load_chunks,
    )

    s = _settings(args)
    chunks = load_chunks(s.chunks_path)
    index = ChromaDenseIndex(s.chroma_dir, collection_name(s.embedding_model))
    if index.count() == len(chunks) and not args.rebuild:
        print(f"Index already holds {len(chunks)} chunks. Use --rebuild to re-embed.")
        return 0
    embedder = SentenceTransformerEmbedder(s.embedding_model)
    print(f"Embedding {len(chunks)} chunks with {s.embedding_model} on {embedder.device} ...")
    n = build_dense_index(chunks, embedder, index)
    print(f"Indexed {n} chunks into {s.chroma_dir}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    s = _settings(args)
    retriever = _retriever(args, s)
    hits = retriever.retrieve(args.query, args.k, include_inactive=args.include_inactive)
    if args.json:
        print(json.dumps([h.model_dump(mode="json") for h in hits], indent=2))
    else:
        qa = retriever.analyze(args.query)
        if qa.provisions or qa.parts or qa.amendments:
            print("query cites: " + ", ".join(qa.provisions + qa.parts + qa.amendments))
        _print_hits(hits)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from constitution_rag.pipeline import ConstitutionQA

    s = _settings(args)
    qa = ConstitutionQA.build(_retriever(args, s), provider_from_settings(s))
    try:
        ans = qa.ask(args.question, args.k, include_inactive=args.include_inactive)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(ans.model_dump_json(indent=2))
    else:
        _print_answer(ans, args.sources)
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    import subprocess
    from pathlib import Path

    app = Path(__file__).with_name("app.py")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), *args.extra])


def cmd_eval(args: argparse.Namespace) -> int:
    from constitution_rag import evaluation as ev
    from constitution_rag.pipeline import ConstitutionQA

    s = _settings(args)
    questions = ev.load_golden(args.golden)
    if args.category:
        questions = [q for q in questions if q.category in args.category]
    if args.ids:
        questions = [q for q in questions if q.id in args.ids]
    if args.limit:
        questions = questions[: args.limit]
    retriever = _retriever(args, s)
    problems = ev.check_golden(questions, retriever.known)
    if problems:
        print("golden set problems:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1

    retrieval_reports: list[ev.RetrievalReport] = []
    answer_report: ev.AnswerReport | None = None
    if args.what == "retrieval":
        if args.modes:
            modes = args.modes
        elif retriever.dense is None:
            modes = ["bm25", "hybrid"]
            print("(no dense index: 'hybrid' here is BM25 plus the exact-provision boost)")
        else:
            modes = ["bm25", "dense", "rrf", "hybrid"]
            if retriever.reranker is not None:
                modes.append("hybrid+rerank")
        for mode in modes:
            report = ev.evaluate_retrieval(retriever, questions, mode)
            retrieval_reports.append(report)
            print(
                f"{mode:>14}: R@1 {report.recall[1]:.0%}  R@5 {report.recall[5]:.0%}  "
                f"MRR {report.mrr:.2f}  ({report.seconds:.1f}s)"
            )
    else:
        provider = provider_from_settings(s)
        qa = ConstitutionQA.build(retriever, provider)
        judge = None if args.no_judge else provider

        def progress(i: int, n: int, r: ev.AnswerResult) -> None:
            status = (
                "error"
                if r.error
                else "refused"
                if r.refused
                else ("ok" if r.cites_expected else "miss" if r.answerable else "should refuse")
            )
            print(
                f"[{i}/{n}] {r.id:<16} {status:<13} "
                f"{'verified' if r.verified else 'unverified':<10}"
                f" {r.seconds:5.1f}s  cited: {', '.join(r.cited) or '-'}",
                flush=True,
            )

        answer_report = ev.evaluate_answers(qa, questions, judge, progress)
    folder = ev.save_reports(args.out or s.data_dir / "eval", retrieval_reports, answer_report)
    print()
    print(ev.report_markdown(retrieval_reports, answer_report))
    print(f"Saved {folder / 'report.md'} and report.json")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="crag", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def retrieval_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("-k", type=int, default=None, help="passages to return")
        p.add_argument("--no-dense", action="store_true", help="BM25 only (no embeddings)")
        p.add_argument("--rerank", action="store_true", help="cross-encoder reranking")
        p.add_argument(
            "--include-inactive",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="treat omitted/repealed provisions like others",
        )
        p.add_argument("--json", action="store_true")

    p = sub.add_parser("doctor", help="check data, index and LLM")
    p.set_defaults(func=cmd_doctor, provider=None, model=None)

    p = sub.add_parser("index", help="embed chunks into ChromaDB")
    p.add_argument("--rebuild", action="store_true")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="retrieve passages")
    p.add_argument("query")
    retrieval_flags(p)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="answer with citations")
    p.add_argument("question")
    retrieval_flags(p)
    p.add_argument("--provider", choices=["ollama", "openai", "anthropic"])
    p.add_argument("--model", help="override the model for the chosen provider")
    p.add_argument("--sources", action="store_true", help="list the passages used")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="score retrieval or answers on the golden questions")
    p.add_argument("what", choices=["retrieval", "answers"])
    p.add_argument(
        "--modes", nargs="+", help="retrieval modes: bm25 dense rrf hybrid hybrid+rerank"
    )
    p.add_argument("--category", nargs="+", help="only these categories (near_miss, clause, ...)")
    p.add_argument("--ids", nargs="+", help="only these question ids")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--no-dense", action="store_true", help="BM25 only (no embeddings)")
    p.add_argument("--rerank", action="store_true", help="load the cross-encoder")
    p.add_argument("--no-judge", action="store_true", help="skip the claim-by-claim check")
    p.add_argument("--provider", choices=["ollama", "openai", "anthropic"])
    p.add_argument("--model", help="override the model for the chosen provider")
    p.add_argument("--golden", help="a JSONL golden set (default: the bundled one)")
    p.add_argument("--out", help="report folder (default: data/eval)")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("ui", help="open the Streamlit app")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="passed to `streamlit run`")
    p.set_defaults(func=cmd_ui)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
