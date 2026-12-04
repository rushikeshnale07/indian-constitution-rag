"""Hybrid retrieval: legal BM25 + dense vectors, fused with Reciprocal Rank Fusion.

Pipeline for one query:

1. **Reference extraction.** The query is scanned with the normalizer, so
   ``"21A"``, ``"Art. 21-A"`` and ``"Article 21A"`` all become ``ART_21A``, while
   ``"Article 21"`` stays ``ART_21``.
2. **Lexical search.** BM25Okapi over a legal tokenizer that keeps exact
   identifiers (``art_21a``, ``art_19_1_a``, ``seventh_schedule``) next to
   stemmed words.
3. **Dense search.** ``bge-base-en-v1.5`` embeddings in ChromaDB (or an
   in-memory index), with metadata filters.
4. **Fusion.** Reciprocal Rank Fusion of both rankings.
5. **Exact-match boost.** Chunks of a provision the query names are injected if
   missing and lifted above everything else; a chunk holding the named clause
   ranks first. A near miss (21 for 21A) gets no boost.
6. **In-force handling.** Omitted/repealed provisions are demoted unless the
   query names them or asks about history.
7. **Optional cross-encoder reranking** of the fused candidates, keeping the
   exact matches pinned on top.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from constitution_rag.config import Settings, detect_device
from constitution_rag.normalizer import (
    LegalReference,
    RefKind,
    extract_references,
)
from constitution_rag.schemas import Chunk, ProvisionStatus, RetrievalHit

__all__ = [
    "ChromaDenseIndex",
    "DenseIndex",
    "Embedder",
    "HybridRetriever",
    "InMemoryDenseIndex",
    "LegalBM25",
    "LegalTokenizer",
    "QueryAnalysis",
    "RetrieverConfig",
    "SentenceTransformerEmbedder",
    "analyze_query",
    "build_dense_index",
    "collection_name",
    "expand_query",
    "load_chunks",
    "reciprocal_rank_fusion",
]

# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #

_STOPWORDS = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "what's",
        "whats",
        "tell",
        "explain",
        "say",
        "says",
        "said",
        "mean",
        "means",
        "meaning",
        "article",
        "articles",
        "art",
        "clause",
        "clauses",
        "constitution",
    ]
)
# Negations change legal meaning, so they are kept.
_STOPWORDS = _STOPWORDS - {"not", "no", "nor"}
_WORD_RE = re.compile(r"[a-z]+")

# Everyday names for bodies and offices, mapped to the words the Constitution uses.
# Applied to queries only, before stemming.
QUERY_SYNONYMS: dict[str, str] = {
    "lok sabha": "house of the people",
    "rajya sabha": "council of states",
    "vidhan sabha": "legislative assembly",
    "vidhan parishad": "legislative council",
    "prime minister": "prime minister council of ministers",
    "pm": "prime minister",
    "cji": "chief justice of india",
    "cag": "comptroller and auditor-general",
    "eci": "election commission",
    "mp": "member of parliament",
    "mla": "member of the legislative assembly",
    "ut": "union territory",
    "uts": "union territories",
    "sc": "scheduled castes",
    "st": "scheduled tribes",
    "obc": "socially and educationally backward classes",
    "president's rule": "failure of constitutional machinery in states",
    "centre": "union",
    "central government": "union government",
}
_SYNONYM_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(QUERY_SYNONYMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def expand_query(text: str) -> str:
    """Append the constitutional wording for everyday terms (``Lok Sabha``)."""
    extra = [QUERY_SYNONYMS[m.group(1).lower()] for m in _SYNONYM_RE.finditer(text)]
    return f"{text} {' '.join(extra)}" if extra else text


def _clause_path(label: str) -> tuple[str, ...]:
    """``"1(a)(ii)"`` -> ``("1", "a", "ii")``."""
    head = label.split("(", 1)[0]
    return (
        (head, *re.findall(r"\(([^()]+)\)", label))
        if head
        else tuple(re.findall(r"\(([^()]+)\)", label))
    )


def metadata_identifier_tokens(chunk: Chunk) -> list[str]:
    """Identifier tokens implied by a chunk's metadata (provision, clauses, Part)."""
    meta = chunk.metadata
    key = meta.article_number
    out: list[str] = []
    if key.startswith("ART_"):
        article = key.removeprefix("ART_")
        out.append(f"art_{article}".lower())
        for label in meta.clauses_present:
            ref = LegalReference(
                kind=RefKind.ARTICLE,
                raw="",
                start=0,
                end=0,
                article=article,
                clause_path=_clause_path(label),
            )
            out.extend(ref.tokens[1:])
    elif key.startswith("SCHED_"):
        m = re.match(r"SCHED_(\d+)(?:_LIST_(\d))?", key)
        assert m
        sched = int(m.group(1))
        list_no = int(m.group(2)) if m.group(2) else None
        ref = LegalReference(
            kind=RefKind.SCHEDULE, raw="", start=0, end=0, schedule=sched, list_number=list_no
        )
        out.extend(ref.tokens)
        if list_no is not None:
            out.extend(f"{ref.canonical_key}_ENTRY_{e}".lower() for e in meta.clauses_present)
    elif key == "PREAMBLE":
        out.append("preamble")
    if meta.part:
        out.append(meta.part.lower())
    return out


class LegalTokenizer:
    """Stemmed words plus exact legal identifiers.

    ``"Article 21A"`` yields ``["articl", "art_21a"]``; ``"Article 21"`` yields
    ``["articl", "art_21"]``: the two never share an identifier token.
    """

    def __init__(self, known_articles: Iterable[str] | None = None, metadata_weight: int = 2):
        import snowballstemmer  # type: ignore[import-untyped, unused-ignore]

        self._stemmer = snowballstemmer.stemmer("english")
        self.known_articles = set(known_articles) if known_articles is not None else None
        self.metadata_weight = metadata_weight

    def words(self, text: str) -> list[str]:
        tokens = [w for w in _WORD_RE.findall(text.lower()) if len(w) > 1 and w not in _STOPWORDS]
        return list(self._stemmer.stemWords(tokens))

    def identifiers(self, text: str, *, query: bool) -> list[str]:
        out: list[str] = []
        known = self.known_articles if query else None
        for ref in extract_references(text, allow_bare=query, known_articles=known):
            out.extend(ref.tokens)
        return out

    def document(self, chunk: Chunk) -> list[str]:
        return (
            self.words(chunk.text)
            + self.identifiers(chunk.text, query=False)
            + metadata_identifier_tokens(chunk) * self.metadata_weight
        )

    def query(self, text: str) -> list[str]:
        return self.words(expand_query(text)) + self.identifiers(text, query=True)


class LegalBM25:
    """BM25Okapi over :class:`LegalTokenizer` tokens."""

    def __init__(
        self, chunks: Sequence[Chunk], tokenizer: LegalTokenizer, k1: float = 1.5, b: float = 0.75
    ) -> None:
        from rank_bm25 import BM25Okapi  # type: ignore[import-untyped, unused-ignore]

        self.chunks = list(chunks)
        self.tokenizer = tokenizer
        self._bm25 = BM25Okapi([tokenizer.document(c) for c in self.chunks], k1=k1, b=b)

    def search(
        self,
        query: str,
        k: int,
        allowed: Callable[[Chunk], bool] | None = None,
    ) -> list[tuple[int, float]]:
        tokens = self.tokenizer.query(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out: list[tuple[int, float]] = []
        for i in order:
            if scores[i] <= 0:
                break
            if allowed is None or allowed(self.chunks[i]):
                out.append((i, float(scores[i])))
                if len(out) >= k:
                    break
        return out


# --------------------------------------------------------------------------- #
# Dense search
# --------------------------------------------------------------------------- #


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Local sentence-transformers model (MPS on Apple Silicon)."""

    # BGE v1.5 retrieval instruction for short queries.
    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.device = device or detect_device()
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name, device=self.device)
        self._query_prefix = self.BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vecs = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 64,
        )
        return [list(map(float, v)) for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode([self._query_prefix + text], normalize_embeddings=True)[0]
        return list(map(float, vec))


class DenseIndex(Protocol):
    def count(self) -> int: ...

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None: ...

    def search(
        self, vector: Sequence[float], k: int, where: dict[str, Any] | None = None
    ) -> list[tuple[str, float]]: ...


def _flat_metadata(chunk: Chunk) -> dict[str, str | int | bool]:
    m = chunk.metadata
    return {
        "article_number": m.article_number,
        "part": m.part or "",
        "status": m.status.value,
        "citation": m.citation,
        "is_split": m.is_split,
        "split_index": m.split_index,
    }


def _matches_where(chunk: Chunk, where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    flat = _flat_metadata(chunk)
    for key, value in where.items():
        if isinstance(value, dict) and "$in" in value:
            if flat.get(key) not in value["$in"]:
                return False
        elif isinstance(value, dict) and "$ne" in value:
            if flat.get(key) == value["$ne"]:
                return False
        elif flat.get(key) != value:
            return False
    return True


def _chroma_where(where: dict[str, Any] | None) -> dict[str, Any] | None:
    if not where:
        return None
    clauses = [{k: v} for k, v in where.items()]
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class ChromaDenseIndex:
    """Persistent ChromaDB collection (cosine space) keyed by chunk id."""

    def __init__(self, path: str | Path, collection: str = "constitution") -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._col = self._client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return int(self._col.count())

    def reset(self) -> None:
        name = self._col.name
        self._client.delete_collection(name)
        self._col = self._client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        for start in range(0, len(chunks), 256):
            batch = chunks[start : start + 256]
            vecs: list[Sequence[float]] = [list(e) for e in embeddings[start : start + 256]]
            self._col.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=vecs,
                metadatas=[_flat_metadata(c) for c in batch],
                documents=[c.text for c in batch],
            )

    def search(
        self, vector: Sequence[float], k: int, where: dict[str, Any] | None = None
    ) -> list[tuple[str, float]]:
        n = min(k, self.count())
        if n == 0:
            return []
        query: list[Sequence[float]] = [list(vector)]
        res = self._col.query(query_embeddings=query, n_results=n, where=_chroma_where(where))
        ids = res["ids"][0]
        dists = (res.get("distances") or [[0.0] * len(ids)])[0]
        return [(i, 1.0 - float(d)) for i, d in zip(ids, dists, strict=True)]


class InMemoryDenseIndex:
    """Brute-force cosine index; handy for tests and small corpora."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vecs: list[list[float]] = []

    def count(self) -> int:
        return len(self._chunks)

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        for c, e in zip(chunks, embeddings, strict=True):
            norm = sum(x * x for x in e) ** 0.5 or 1.0
            self._chunks.append(c)
            self._vecs.append([x / norm for x in e])

    def search(
        self, vector: Sequence[float], k: int, where: dict[str, Any] | None = None
    ) -> list[tuple[str, float]]:
        norm = sum(x * x for x in vector) ** 0.5 or 1.0
        q = [x / norm for x in vector]
        scored = [
            (c.chunk_id, sum(a * b for a, b in zip(q, v, strict=True)))
            for c, v in zip(self._chunks, self._vecs, strict=True)
            if _matches_where(c, where)
        ]
        scored.sort(key=lambda t: -t[1])
        return scored[:k]


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #


def reciprocal_rank_fusion(rankings: Iterable[Sequence[str]], k: int = 60) -> dict[str, float]:
    """``score(d) = sum over rankings of 1 / (k + rank(d))``, ranks starting at 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


_HISTORICAL_RE = re.compile(
    r"\b(repeal|omit|delet|histor|original|former|earlier|used to|abolish|remov|struck|"
    r"before the \w+ amendment|no longer|still (?:valid|in force|apply|exist))",
    re.IGNORECASE,
)


@dataclass
class QueryAnalysis:
    """What a query cites, resolved to canonical keys."""

    references: list[LegalReference]
    provisions: list[str]  # ART_21A, SCHED_7_LIST_1, PREAMBLE, ...
    clauses: dict[str, list[str]]  # ART_19 -> ["1(a)"]; SCHED_7_LIST_1 -> ["97"]
    parts: list[str]
    amendments: list[str]
    historical: bool


def analyze_query(query: str, known: Iterable[str] | None = None) -> QueryAnalysis:
    known_set = set(known) if known is not None else None
    refs = extract_references(query, allow_bare=True, known_articles=known_set)
    provisions: list[str] = []
    clauses: dict[str, list[str]] = {}
    parts: list[str] = []
    amendments: list[str] = []

    def add(key: str, clause: str | None = None) -> None:
        if known_set is not None and key not in known_set and not key.startswith("SCHED_7"):
            return
        if key not in provisions:
            provisions.append(key)
        if clause:
            clauses.setdefault(key, [])
            if clause not in clauses[key]:
                clauses[key].append(clause)

    for ref in refs:
        if ref.kind is RefKind.ARTICLE:
            add(ref.canonical_key, ref.clause or None)
        elif ref.kind is RefKind.SCHEDULE:
            base = f"SCHED_{ref.schedule}"
            if ref.list_number is not None:
                add(f"{base}_LIST_{ref.list_number}", ref.entry)
            else:
                add(base)
        elif ref.kind is RefKind.PART:
            parts.append(ref.canonical_key)
        elif ref.kind is RefKind.AMENDMENT:
            amendments.append(ref.canonical_key)
    if re.search(r"\bpreamble\b", query, re.IGNORECASE):
        add("PREAMBLE")
    return QueryAnalysis(
        references=refs,
        provisions=provisions,
        clauses=clauses,
        parts=parts,
        amendments=amendments,
        historical=bool(_HISTORICAL_RE.search(query)),
    )


# --------------------------------------------------------------------------- #
# Hybrid retriever
# --------------------------------------------------------------------------- #


class Reranker(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> Sequence[float]: ...


@dataclass
class RetrieverConfig:
    k: int = 6
    candidates: int = 40
    rrf_k: int = 60
    exact_boost: float = 2.0  # in units of 1/(rrf_k + 1): beats any unboosted chunk
    clause_bonus: float = 1.0
    context_boost: float = 0.25  # cited Part
    amendment_boost: float = 1.0  # provisions changed by a cited Amendment Act
    inactive_penalty: float = 0.5
    rerank_top: int = 20
    # Ablation switches, used by the evaluation to measure each stage on its own.
    use_bm25: bool = True
    use_dense: bool = True
    boosts: bool = True  # exact-provision, amendment and Part boosts


def load_chunks(path: str | Path) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as fh:
        return [Chunk.model_validate_json(line) for line in fh if line.strip()]


@dataclass
class HybridRetriever:
    chunks: list[Chunk]
    embedder: Embedder | None = None
    dense: DenseIndex | None = None
    reranker: Reranker | None = None
    config: RetrieverConfig = field(default_factory=RetrieverConfig)

    def __post_init__(self) -> None:
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.by_provision: dict[str, list[Chunk]] = {}
        for c in self.chunks:
            self.by_provision.setdefault(c.metadata.article_number, []).append(c)
        self.known = set(self.by_provision)
        self.tokenizer = LegalTokenizer(known_articles=self.known)
        self.bm25 = LegalBM25(self.chunks, self.tokenizer)

    # -- construction ------------------------------------------------------ #

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        dense: bool = True,
        use_reranker: bool | None = None,
    ) -> HybridRetriever:
        """Load chunks from ``data/processed`` and open (or build) the Chroma index."""
        s = settings or Settings.from_env()
        if not s.chunks_path.exists():
            raise FileNotFoundError(
                f"{s.chunks_path} not found. Run `python -m constitution_rag.ingest` first."
            )
        chunks = load_chunks(s.chunks_path)
        config = RetrieverConfig(k=s.top_k, candidates=s.candidates, rrf_k=s.rrf_k)
        embedder: Embedder | None = None
        index: DenseIndex | None = None
        if dense:
            embedder = SentenceTransformerEmbedder(s.embedding_model)
            chroma = ChromaDenseIndex(s.chroma_dir, collection=collection_name(s.embedding_model))
            if chroma.count() != len(chunks):
                build_dense_index(chunks, embedder, chroma)
            index = chroma
        reranker: Reranker | None = None
        if use_reranker if use_reranker is not None else s.use_reranker:
            from sentence_transformers import CrossEncoder

            reranker = CrossEncoder(s.reranker_model, device=detect_device())
        return cls(chunks=chunks, embedder=embedder, dense=index, reranker=reranker, config=config)

    # -- retrieval --------------------------------------------------------- #

    def analyze(self, query: str) -> QueryAnalysis:
        return analyze_query(query, self.known)

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        *,
        include_inactive: bool | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        """Top ``k`` chunks for ``query``.

        ``include_inactive``: ``None`` demotes omitted/repealed provisions unless
        the query names them or asks about history; ``True`` treats them like any
        other; ``False`` drops them unless named. ``where`` filters on metadata
        (``{"part": "PART_III"}``) in both the lexical and dense searches.
        """
        cfg = self.config
        k = k or cfg.k
        qa = self.analyze(query)

        def allowed(c: Chunk) -> bool:
            return _matches_where(c, where)

        bm25_ids: list[str] = []
        if cfg.use_bm25:
            bm25_ids = [
                self.chunks[i].chunk_id for i, _ in self.bm25.search(query, cfg.candidates, allowed)
            ]
        dense_ids: list[str] = []
        if cfg.use_dense and self.embedder is not None and self.dense is not None:
            vec = self.embedder.embed_query(query)
            dense_ids = [
                cid for cid, _ in self.dense.search(vec, cfg.candidates, where) if cid in self.by_id
            ]

        scores = reciprocal_rank_fusion([bm25_ids, dense_ids], k=cfg.rrf_k)
        unit = 1.0 / (cfg.rrf_k + 1)

        # Exact-match boost (and injection of named provisions).
        exact: set[str] = set()
        for key in qa.provisions if cfg.boosts else []:
            chunks = [c for c in self.by_provision.get(key, []) if allowed(c)]
            if not chunks and key == "SCHED_7":
                chunks = [
                    c
                    for p, cs in self.by_provision.items()
                    if p.startswith("SCHED_7")
                    for c in cs[:1]
                ]
            wanted = qa.clauses.get(key, [])
            for c in chunks:
                bonus = cfg.exact_boost
                if wanted and _holds_clause(c, wanted):
                    bonus += cfg.clause_bonus
                elif wanted or (c.metadata.is_split and c.metadata.split_index > 0):
                    bonus -= 0.5  # same provision, other part: still above non-matches
                scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + bonus * unit
                exact.add(c.chunk_id)

        # Provisions changed by a cited Amendment Act are what such a query is about.
        # Amendment history is per provision, so only its first chunk is lifted: a long
        # Schedule split into 20 chunks must not crowd out everything else.
        if qa.amendments and cfg.boosts:
            for c in self.chunks:
                if c.metadata.split_index:
                    continue
                if (
                    c.chunk_id not in exact
                    and allowed(c)
                    and any(n.amendment in qa.amendments for n in c.metadata.amendment_history)
                ):
                    scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + cfg.amendment_boost * unit

        for cid in list(scores):
            meta = self.by_id[cid].metadata
            if cfg.boosts and cid not in exact and meta.part and meta.part in qa.parts:
                scores[cid] += cfg.context_boost * unit
            inactive = meta.status is not ProvisionStatus.ACTIVE
            if inactive and cid not in exact:
                if include_inactive is False:
                    del scores[cid]
                elif include_inactive is None and not qa.historical:
                    scores[cid] *= cfg.inactive_penalty

        ranked = sorted(scores, key=lambda cid: -scores[cid])
        rerank: dict[str, float] = {}
        if self.reranker is not None and ranked:
            pool = ranked[: max(cfg.rerank_top, k)]
            preds = self.reranker.predict([(query, self.by_id[c].text) for c in pool])
            rerank = {c: float(p) for c, p in zip(pool, preds, strict=True)}
            pinned = sorted((c for c in pool if c in exact), key=lambda c: -scores[c])
            rest = sorted((c for c in pool if c not in exact), key=lambda c: -rerank[c])
            ranked = pinned + rest + ranked[len(pool) :]

        bm25_rank = {cid: i for i, cid in enumerate(bm25_ids, start=1)}
        dense_rank = {cid: i for i, cid in enumerate(dense_ids, start=1)}
        return [
            RetrievalHit(
                chunk=self.by_id[cid],
                score=scores[cid],
                bm25_rank=bm25_rank.get(cid),
                dense_rank=dense_rank.get(cid),
                rerank_score=rerank.get(cid),
                exact_match_boost=cid in exact,
            )
            for cid in ranked[:k]
        ]


def _holds_clause(chunk: Chunk, wanted: list[str]) -> bool:
    present = chunk.metadata.clauses_present
    for w in wanted:
        if w in present:
            return True
        # Asking for 19(1) matches a chunk holding 19(1)(a); asking for 19(1)(a)
        # matches the chunk holding clause (1) when sub-clauses were not split out.
        if any(p.startswith(w + "(") or w.startswith(p + "(") for p in present):
            return True
    return False


def collection_name(model_name: str) -> str:
    return "constitution_" + re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")[:40]


def build_dense_index(chunks: Sequence[Chunk], embedder: Embedder, index: DenseIndex) -> int:
    """Embed every chunk and (re)populate ``index``. Returns the number added."""
    if isinstance(index, ChromaDenseIndex) and index.count():
        index.reset()
    vectors = embedder.embed_documents([c.text for c in chunks])
    index.add(chunks, vectors)
    return len(chunks)


def load_catalog(path: str | Path) -> dict[str, list[str]]:
    data: dict[str, list[str]] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data
