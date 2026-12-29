"""OpenAI-compatible client configured by default for Groq (openai/gpt-oss-120b)."""

from __future__ import annotations

import time
from typing import Any, Optional

from inference.base import BackboneClient, BackboneResponse
from truthmeter.env import get_api_key


class OpenAICompatClient(BackboneClient):
    """Adapter for Groq (default) or OpenAI-compatible chat completion endpoints."""

    def __init__(
        self,
        model_id: str = "openai/gpt-oss-120b",
        base_url: Optional[str] = "https://api.groq.com/openai/v1",
        api_key_env: str = "GROQ_API_KEY",
        reasoning_effort: Optional[str] = "low",
        min_interval_sec: float = 2.1,
        max_retries: int = 5,
        base_backoff_sec: float = 3.0,
    ) -> None:
        super().__init__(
            model_id=model_id,
            min_interval_sec=min_interval_sec,
            max_retries=max_retries,
            base_backoff_sec=base_backoff_sec,
        )
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.reasoning_effort = reasoning_effort
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI  # type: ignore[import-not-found]

            api_key = get_api_key(self.api_key_env, required=True)
            self._client = OpenAI(api_key=api_key, base_url=self.base_url)
        return self._client

    def generate(
        self,
        prompt: str,
        *,
        image_path: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 128,
    ) -> BackboneResponse:
        if image_path is not None:
            raise ValueError(
                f"Model {self.model_id} on {self.base_url} is configured as text-only."
            )
        client = self._get_client()

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort

        def _invoke() -> BackboneResponse:
            t0 = time.perf_counter()
            resp = client.chat.completions.create(**kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            choice = resp.choices[0]
            text = (choice.message.content or "").strip()
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            return BackboneResponse(
                text=text,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=latency_ms,
                mean_logprob=None,
                raw_metadata={
                    "provider": "openai_compat",
                    "base_url": self.base_url,
                    "model": self.model_id,
                    "reasoning_effort": self.reasoning_effort,
                },
            )

        return self._call_with_backoff(_invoke)
