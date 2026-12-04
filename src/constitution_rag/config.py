"""Runtime settings, overridable with ``CRAG_*`` environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseModel):
    data_dir: Path = PROJECT_ROOT / "data"
    raw_pdf: Path = PROJECT_ROOT / "data" / "raw" / "constitution_of_india.pdf"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    index_dir: Path = PROJECT_ROOT / "data" / "index"

    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    max_chunk_tokens: int = 400  # headroom under bge-base-en-v1.5's 512-token limit

    # Retrieval
    rrf_k: int = 60
    top_k: int = 6
    candidates: int = 40
    use_reranker: bool = False

    # Generation. llm_provider: "ollama" (local), "openai" (any OpenAI-compatible
    # /chat/completions endpoint) or "anthropic".
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:9b"  # fits a 16 GB Apple Silicon Mac
    ollama_num_ctx: int = 8192
    api_base_url: str = ""  # e.g. http://localhost:1234/v1 for LM Studio
    api_model: str = ""  # "anthropic" defaults to claude-opus-5-5
    api_effort: str = "medium"  # Anthropic output_config.effort
    temperature: float = 0.1  # Ollama / OpenAI-compatible only
    max_answer_tokens: int = 1500

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings, letting ``CRAG_<FIELD>`` env vars override defaults."""
        overrides = {
            name: os.environ[f"CRAG_{name.upper()}"]
            for name in cls.model_fields
            if f"CRAG_{name.upper()}" in os.environ
        }
        return cls.model_validate(overrides)

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    @property
    def catalog_path(self) -> Path:
        return self.processed_dir / "catalog.json"

    @property
    def chroma_dir(self) -> Path:
        return self.index_dir / "chroma"


def detect_device() -> str:
    """Best available torch device: ``mps`` on Apple Silicon, then ``cuda``, else ``cpu``."""
    try:
        import torch  # type: ignore[import-not-found, unused-ignore]
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
