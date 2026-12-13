"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Hybrid Abstention RAG."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Hybrid Abstention RAG"
    app_version: str = "1.0.0"
    kb_path: str = "data/college_kb.json"

    # Retrieval parameters
    top_k_retrieve: int = Field(default=8, ge=1, le=50)
    top_k_final: int = Field(default=3, ge=1, le=10)
    rrf_k: int = Field(default=60, ge=1, le=200)
    bm25_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    dense_weight: float = Field(default=0.5, ge=0.0, le=1.0)

    # Layer 1 Abstention Gate thresholds (Retrieval Confidence & Score-Gap)
    min_retrieval_score: float = Field(default=0.28, ge=0.0, le=1.0)
    borderline_confidence_band: float = Field(default=0.38, ge=0.0, le=1.0)
    min_score_gap: float = Field(default=0.025, ge=0.0, le=1.0)
    min_dense_similarity: float = Field(default=0.14, ge=0.0, le=1.0)
    min_bm25_confidence: float = Field(default=0.22, ge=0.0, le=1.0)

    # Layer 2 Abstention Gate thresholds (Grounding & Injection)
    min_grounding_score: float = Field(default=0.35, ge=0.0, le=1.0)
    injection_risk_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    # Optional BYOK LLM configuration (zero-key deterministic extractive is default)
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.0-flash"
    groq_api_key: Optional[str] = None
    groq_model: str = "llama-3.1-8b-instant"
    llm_timeout_seconds: float = Field(default=6.0, ge=0.5, le=30.0)

    # API & CORS settings
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
