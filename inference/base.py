"""Abstract black-box backbone interface with token/latency accounting and backoff."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")


@dataclass
class BackboneResponse:
    """Standardized response payload returned by every BackboneClient."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    mean_logprob: Optional[float] = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class BackboneClient(ABC):
    """Abstract interface for open-weight or closed API LLM/VLM backbones."""

    def __init__(
        self,
        model_id: str,
        min_interval_sec: float = 0.0,
        max_retries: int = 5,
        base_backoff_sec: float = 2.0,
    ) -> None:
        self.model_id = model_id
        self.min_interval_sec = min_interval_sec
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self._last_call_ts: float = 0.0

    def _throttle(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        now = time.monotonic()
        elapsed = now - self._last_call_ts
        if self._last_call_ts > 0.0 and elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_call_ts = time.monotonic()

    def _call_with_backoff(self, fn: Callable[[], T]) -> T:
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            try:
                self._throttle()
                return fn()
            except Exception as exc:  # pragma: no cover - network retry path
                last_exc = exc
                if attempt + 1 >= self.max_retries:
                    break
                time.sleep(self.base_backoff_sec * (2 ** attempt))
        assert last_exc is not None
        raise last_exc

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        image_path: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> BackboneResponse:
        """Generate a single response for ``prompt``."""

    def generate_samples(
        self,
        prompt: str,
        n: int = 5,
        *,
        image_path: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> list[BackboneResponse]:
        """Draw ``n`` independent sampled completions (used for Stage-2 R_unc)."""
        return [
            self.generate(
                prompt,
                image_path=image_path,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            for _ in range(n)
        ]
