"""Black-box LLM/VLM inference adapters (Gemini, Groq/OpenAI-compat, conflict probe)."""

from inference.base import BackboneClient, BackboneResponse
from inference.gemini_client import GeminiClient
from inference.openai_compat_client import OpenAICompatClient
from inference.vlm_conflict_probe import VLMConflictProbe

__all__ = [
    "BackboneClient",
    "BackboneResponse",
    "GeminiClient",
    "OpenAICompatClient",
    "VLMConflictProbe",
]
