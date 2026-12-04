"""Question in, grounded answer out: retrieval plus generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from constitution_rag.config import Settings
from constitution_rag.generator import (
    GroundedGenerator,
    LLMProvider,
    provider_from_settings,
    provision_index,
)
from constitution_rag.retriever import HybridRetriever
from constitution_rag.schemas import GroundedAnswer


@dataclass
class ConstitutionQA:
    retriever: HybridRetriever
    generator: GroundedGenerator

    @classmethod
    def build(cls, retriever: HybridRetriever, provider: LLMProvider) -> ConstitutionQA:
        return cls(retriever, GroundedGenerator(provider, provision_index(retriever.chunks)))

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        dense: bool = True,
        use_reranker: bool | None = None,
        provider: LLMProvider | None = None,
    ) -> ConstitutionQA:
        s = settings or Settings.from_env()
        retriever = HybridRetriever.from_settings(s, dense=dense, use_reranker=use_reranker)
        return cls.build(retriever, provider or provider_from_settings(s))

    def ask(
        self,
        question: str,
        k: int | None = None,
        *,
        include_inactive: bool | None = None,
        where: dict[str, Any] | None = None,
    ) -> GroundedAnswer:
        hits = self.retriever.retrieve(question, k, include_inactive=include_inactive, where=where)
        return self.generator.generate(question, hits)
