"""Central configuration loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    postgres_host: str = "localhost"
    postgres_port: int = 5433
    postgres_db: str = "resolveai"
    postgres_admin_user: str = "resolveai_admin"
    postgres_admin_password: str = "resolveai_admin_pass"
    postgres_app_user: str = "resolveai_app"
    postgres_app_password: str = "resolveai_app_pass"

    database_url: str = "postgresql://resolveai_app:resolveai_app_pass@localhost:5433/resolveai"
    admin_database_url: str = "postgresql://resolveai_admin:resolveai_admin_pass@localhost:5433/resolveai"

    # LLM Provider Keys (if blank, deterministic offline adapter is used)
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""

    # Tiered Model Routing
    llm_provider: str = "auto"  # auto | openai | anthropic | gemini | mock
    fast_model: str = "gpt-4o-mini"
    reasoning_model: str = "gpt-4o"

    # Embeddings & Cross-Encoder Reranker
    embedding_provider: str = "local"  # local | openai | gemini | hash
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    reranker_provider: str = "local"  # local | lexical_cross
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Agent Guardrails & Hard Stops
    max_agent_steps: int = 6
    max_rewrite_attempts: int = 2
    token_budget_limit: int = 16000
    crag_relevance_threshold: float = 0.65
    min_verified_confidence: float = 0.60

    # MCP Diagnostics Server limits
    mcp_max_rows: int = 25
    mcp_timeout_seconds: float = 5.0

    # OpenTelemetry
    otel_service_name: str = "resolveai-backend"
    otel_console_export: bool = False

    def resolved_llm_provider(self) -> str:
        provider = self.llm_provider.strip().lower()
        if provider != "auto":
            return provider
        if self.openai_api_key.strip():
            return "openai"
        if self.anthropic_api_key.strip():
            return "anthropic"
        if self.gemini_api_key.strip():
            return "gemini"
        return "mock"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
