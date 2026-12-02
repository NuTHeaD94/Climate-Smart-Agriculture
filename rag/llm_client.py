"""OpenAI-compatible configurable LLM client."""

import os
from pathlib import Path
from typing import Any, Dict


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
        self.timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))

    def generate(self, prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError("LLM_API_KEY is not configured.")
        if not self.model:
            raise RuntimeError("LLM_MODEL is not configured.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("LLM generation requires the 'openai' package.") from exc
        try:
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("The LLM returned an empty response.")
            return content
        except Exception as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc
