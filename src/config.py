"""Centralized configuration loaded from environment variables and .env file."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings."""

    # LLM Settings
    gemini_api_key: Optional[str] = None
    gemini_model_id: str = "gemini-2.0-flash-lite"

    # Dataset & Factory Settings
    dataset_path: Path = Path("synthetic_factory/dataset")
    default_schedule_rule: str = "Forward ASAP"

    # Storage Settings (Local Prototype)
    sqlite_db_path: Path = Path("data/workflow_checkpoints.db")
    chroma_persist_dir: Path = Path("data/chroma_db")
    kg_persist_path: Path = Path("data/knowledge_graph.json")

    # Observability Settings
    enable_observability: bool = False
    langtrace_api_key: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def is_gemini_configured(self) -> bool:
        """Check if Gemini API key is provided and non-empty."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    def resolve_dataset_path(self, base_dir: Optional[Path] = None) -> Path:
        """Resolve dataset path relative to project root or provided base dir."""
        if self.dataset_path.is_absolute():
            return self.dataset_path
        root = base_dir or Path(__file__).resolve().parent.parent
        return (root / self.dataset_path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
