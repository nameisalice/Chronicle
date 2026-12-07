"""Application configuration for Chronicle backend."""

from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment or .env file."""

    model_config = SettingsConfigDict(
        env_prefix="CHRONICLE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_path: Path = Field(default=Path("data/chronicle.db"))
    api_token: str = Field(default="")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8787)

    embed_url: str = Field(default="http://127.0.0.1:8118/v1/embeddings")
    embed_api_key: str = Field(default="")
    embed_model: str = Field(default="embeddinggemma-2")
    embed_dim: int = Field(default=768)
    embed_timeout_sec: float = Field(default=5.0)

    cors_origins: str = Field(
        default="http://tauri.localhost,https://tauri.localhost,tauri://localhost,http://127.0.0.1:8000,http://localhost:8000"
    )

    settled_lag: int = Field(default=1, ge=0)
    chunk_size: int = Field(default=8, ge=2)
    default_budget: int = Field(default=1000, ge=400, le=2000)
    min_live_window: int = Field(default=16, ge=4)
    extractor_default_model: str = Field(default="google/gemma-3n-e4b")

    # Phase 4: Optional lightweight reranker (off | hybrid_lexical | remote_http)
    reranker_mode: str = Field(default="off")
    reranker_url: str = Field(default="")
    reranker_api_key: str = Field(default="")
    reranker_model: str = Field(default="")
    reranker_timeout_sec: float = Field(default=1.5)

    # Phase 4: Optional VPS fallback extractor for stale jobs (provider-agnostic)
    vps_extractor_enabled: bool = Field(default=False)
    extractor_url: str = Field(default="")
    extractor_api_key: str = Field(default="")
    extractor_model: str = Field(default="")
    vps_extractor_poll_sec: float = Field(default=30.0)
    vps_extractor_stale_age_sec: int = Field(default=120)

    # Phase 5: Optional Archivist Studio Agent proxy defaults (users typically configure per-browser in Studio UI)
    agent_allow_private_urls: bool = Field(default=True)
    agent_url: str = Field(default="")
    agent_model: str = Field(default="")
    agent_api_key: str = Field(default="")
    agent_timeout_sec: float = Field(default=90.0)

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origin allowlist."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
