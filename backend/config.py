"""Settings shared by the API and the indexing commands."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    database_path: Path = Path("storage/app.db")
    chroma_path: Path = Path("storage/chroma")
    dataset_path: Path = Path("data/versionqa_legal")
    embedding_model: str = "nomic-ai/nomic-embed-text-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str = "cpu"
    model_offline: bool = False
    groq_api_key: SecretStr | None = None
    # Optional extra keys, comma-separated. Each Groq account has its own per-minute token
    # limit, so keys from different accounts add capacity; on a 429 the next key is tried.
    groq_api_keys: SecretStr | None = None
    groq_rate_limit_wait_seconds: float = Field(default=90, ge=0)
    # gpt-oss reasoning budget: "low" uses far fewer tokens (Groq limits tokens per minute and per
    # day) and answers faster. Empty uses the model's default.
    groq_reasoning_effort: Literal["", "low", "medium", "high"] = "low"
    groq_model: str = ""
    jwt_secret: SecretStr | None = None
    session_minutes: int = Field(default=60, ge=5, le=1440)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    chunk_size: int = Field(default=400, ge=64, le=1024)
    chunk_overlap: int = Field(default=60, ge=0)
    vector_top_k: int = Field(default=20, ge=1, le=100)
    bm25_top_k: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    rerank_top_n: int = Field(default=20, ge=1, le=100)
    final_top_k: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=0, ge=0, le=1)
    max_output_tokens: int = Field(default=4096, ge=128)

    @model_validator(mode="after")
    def resolve_paths_and_validate_sizes(self) -> "Settings":
        self.database_path = PROJECT_ROOT / self.database_path
        self.chroma_path = PROJECT_ROOT / self.chroma_path
        self.dataset_path = PROJECT_ROOT / self.dataset_path
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.final_top_k > self.rerank_top_n:
            raise ValueError("FINAL_TOP_K must not exceed RERANK_TOP_N")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
