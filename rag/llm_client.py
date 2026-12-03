"""OpenAI-compatible configurable LLM client."""

import logging
import os
from pathlib import Path
import time
from typing import Any, Dict

from .memory_diagnostics import log_cgroup_memory
from .safe_logging import log_exception_safely

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self) -> None:
        try:
            from dotenv import load_dotenv

            load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        except ImportError:
            pass
        self.api_key = os.getenv("LLM_API_KEY", "").strip()
        self.base_url = os.getenv("LLM_BASE_URL", "").strip() or None
        self.model = os.getenv("LLM_MODEL", "").strip()
        configured_timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "20"))
        if configured_timeout <= 0:
            raise ValueError("LLM_TIMEOUT_SECONDS must be greater than zero.")
        self.timeout = min(configured_timeout, 30.0)
        if self.timeout < configured_timeout:
            logger.warning("Capping LLM request timeout at %.0f seconds.", self.timeout)

    def generate(self, prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError("LLM_API_KEY is not configured.")
        if not self.model:
            raise RuntimeError("LLM_MODEL is not configured.")
        started = time.perf_counter()
        log_cgroup_memory("groq_generation_before", 0.0)
        try:
            from openai import OpenAI
        except ImportError as exc:
            log_exception_safely(
                logger,
                "OpenAI-compatible client is unavailable.",
                exc,
            )
            log_cgroup_memory(
                "groq_generation_after",
                time.perf_counter() - started,
            )
            raise RuntimeError("LLM generation requires the 'openai' package.") from exc
        try:
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,
            )
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("The LLM returned an empty response.")
            logger.info(
                "LLM request completed in %.2fs.",
                time.perf_counter() - started,
            )
            return content
        except Exception as exc:
            log_exception_safely(
                logger,
                f"LLM request failed after {time.perf_counter() - started:.2f}s.",
                exc,
            )
            raise RuntimeError("LLM request failed.") from None
        finally:
            log_cgroup_memory(
                "groq_generation_after",
                time.perf_counter() - started,
            )
