from functools import lru_cache
import json
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _parse_str_list(value: Any, *, lowercase: bool = False) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                items = [str(item).strip() for item in parsed if str(item).strip()]
            else:
                raise ValueError("Expected a JSON list of strings.")
        else:
            items = [item.strip() for item in raw.split(",") if item.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        raise ValueError("Expected a comma-separated string or list of strings.")

    return [item.lower() for item in items] if lowercase else items


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Nexora", min_length=1, max_length=100)
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_version: str = Field(default="0.1.0", min_length=1, max_length=32)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_host: str = Field(default="0.0.0.0", min_length=1)
    api_port: int = Field(default=8000, ge=1, le=65535)

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/nexora",
        min_length=1,
    )
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=50)
    db_echo: bool = False

    # Vector Store (Qdrant)
    qdrant_url: str = ""
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_name: str = Field(default="nexora_chunks", min_length=1)

    # LLM Inference (OpenRouter)
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    primary_llm_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    fallback_llm_model: str = "qwen/qwen-2.5-72b-instruct:free"
    llm_max_tokens: int = Field(default=800, ge=64, le=8192)

    # Security & Access Control
    demo_api_key: SecretStr | None = None
    admin_api_key: SecretStr | None = None
    default_department: str = Field(default="general", min_length=1, max_length=100)
    allowed_departments: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["general", "engineering", "hr", "finance", "legal"]
    )
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )

    # Rate Limiting & Upload Validation
    rate_limit_query: str = "5/minute"
    rate_limit_ingest: str = "3/minute"
    max_upload_size_bytes: int = Field(default=2 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    allowed_extensions: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [".pdf", ".docx", ".txt", ".md"]
    )

    # Embeddings & Reranking
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = Field(default=384, ge=1)
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    reranker_score_threshold: float = Field(default=0.35, ge=0.0, le=1.0)

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> str:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("DATABASE_URL must be a non-empty connection string.")
        url = value.strip()
        if url.startswith("postgres://"):
            return "postgresql+asyncpg://" + url[len("postgres://") :]
        if url.startswith("postgresql://"):
            return "postgresql+asyncpg://" + url[len("postgresql://") :]
        return url

    @field_validator(
        "qdrant_api_key",
        "openrouter_api_key",
        "demo_api_key",
        "admin_api_key",
        mode="before",
    )
    @classmethod
    def _empty_secret_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("default_department", mode="before")
    @classmethod
    def _normalize_default_department(cls, value: Any) -> str:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("allowed_departments", mode="before")
    @classmethod
    def _parse_allowed_departments(cls, value: Any) -> list[str]:
        departments = _parse_str_list(value, lowercase=True)
        if not departments:
            raise ValueError("ALLOWED_DEPARTMENTS must contain at least one department.")
        return departments

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        return _parse_str_list(value, lowercase=False)

    @field_validator("allowed_extensions", mode="before")
    @classmethod
    def _parse_allowed_extensions(cls, value: Any) -> list[str]:
        extensions = _parse_str_list(value, lowercase=True)
        normalized = [ext if ext.startswith(".") else f".{ext}" for ext in extensions]
        if not normalized:
            raise ValueError("ALLOWED_EXTENSIONS must contain at least one file extension.")
        return normalized


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
