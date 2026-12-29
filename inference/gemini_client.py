"""Google Gemini API adapter defaulting to gemini-3.5-flash-lite."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from inference.base import BackboneClient, BackboneResponse
from truthmeter.env import get_api_key


class GeminiClient(BackboneClient):
    """Thin google-genai wrapper with RPM throttling and exponential backoff."""

    def __init__(
        self,
        model_id: str = "gemini-3.5-flash-lite",
        api_key_env: str = "GEMINI_API_KEY",
        min_interval_sec: float = 3.0,
        max_retries: int = 5,
        base_backoff_sec: float = 4.0,
    ) -> None:
        super().__init__(
            model_id=model_id,
            min_interval_sec=min_interval_sec,
            max_retries=max_retries,
            base_backoff_sec=base_backoff_sec,
        )
        self.api_key_env = api_key_env
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai  # type: ignore[import-not-found]

            api_key = get_api_key(self.api_key_env, required=True)
            self._client = genai.Client(api_key=api_key)
        return self._client

    def generate(
        self,
        prompt: str,
        *,
        image_path: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> BackboneResponse:
        from google.genai import types  # type: ignore[import-not-found]

        client = self._get_client()
        contents: list[object] = [prompt]
        if image_path is not None:
            from PIL import Image

            with Image.open(Path(image_path)) as im:
                contents.append(im.convert("RGB").copy())

        cfg = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        def _invoke() -> BackboneResponse:
            t0 = time.perf_counter()
            resp = client.models.generate_content(
                model=self.model_id,
                contents=contents,
                config=cfg,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            usage = getattr(resp, "usage_metadata", None)
            p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            text = (getattr(resp, "text", None) or "").strip()
            return BackboneResponse(
                text=text,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=latency_ms,
                mean_logprob=None,
                raw_metadata={"provider": "gemini", "model": self.model_id},
            )

        return self._call_with_backoff(_invoke)
