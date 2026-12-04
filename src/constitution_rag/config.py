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
    rrf_k: int = 60

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings, letting ``CRAG_<FIELD>`` env vars override defaults."""
        overrides = {
            name: os.environ[f"CRAG_{name.upper()}"]
            for name in cls.model_fields
            if f"CRAG_{name.upper()}" in os.environ
        }
        return cls.model_validate(overrides)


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
