"""Observability setup using Langtrace."""
from __future__ import annotations

import logging
from typing import Optional
from src.config import Settings

logger = logging.getLogger(__name__)


class ObservabilityManager:
    """Manages LLM and workflow tracing with Langtrace."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize Langtrace tracing if enabled."""
        if not self.settings.enable_observability:
            logger.info("Observability is disabled by configuration.")
            return False

        if not self.settings.langtrace_api_key:
            logger.warning("Observability enabled but LANGTRACE_API_KEY is not set. Skipping.")
            return False

        try:
            from langtrace_python_sdk import langtrace  # type: ignore
            langtrace.init(api_key=self.settings.langtrace_api_key)
            self._initialized = True
            logger.info("Langtrace observability initialized successfully.")
            return True
        except ImportError:
            logger.warning("langtrace-python-sdk is not installed. Tracing is disabled.")
            return False
        except Exception as e:
            logger.error("Failed to initialize Langtrace: %s", e)
            return False

    @property
    def is_active(self) -> bool:
        return self._initialized
