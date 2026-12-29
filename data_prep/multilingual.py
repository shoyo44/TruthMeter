"""EN/HI/TA/Hinglish/Tanglish language detection and Sarvam mayura:v1 translator."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Optional

import httpx

from truthmeter.env import get_api_key

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
LATIN_RE = re.compile(r"[A-Za-z]")
UNSUPPORTED_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0600-\u06FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0E00-\u0E7F]"
)

HINGLISH_MARKERS = {
    "kya", "kaise", "kyu", "kyun", "samjhao", "samjhaiye", "batao", "bataiye",
    "hai", "hain", "nahi", "mein", "aur", "kaun", "kiska", "iska", "chitra",
    "talika", "samikaran", "kitna", "kyunki", "lekin", "par", "se", "ko",
}
TANGLISH_MARKERS = {
    "enna", "eppadi", "epdi", "sollunga", "sollu", "vilakkam", "vilakkavum",
    "padam", "attavanai", "samanpadu", "irukku", "illa", "illai", "romba",
    "nalla", "athu", "ithu", "panni", "vandhu", "la", "oda",
}

SARVAM_LANG_MAP = {
    "EN": "en-IN",
    "HI": "hi-IN",
    "TA": "ta-IN",
    "en": "en-IN",
    "hi": "hi-IN",
    "ta": "ta-IN",
}


def detect_text_language(text: str) -> dict[str, Any]:
    """Detect EN/HI/TA (including Hinglish and Tanglish) and flag unsupported scripts."""
    raw = (text or "").strip()
    if not raw:
        return {"lang": "EN", "variant": "en", "supported": True}

    deva_count = len(DEVANAGARI_RE.findall(raw))
    tamil_count = len(TAMIL_RE.findall(raw))
    latin_count = len(LATIN_RE.findall(raw))
    unsupported_count = len(UNSUPPORTED_SCRIPT_RE.findall(raw))

    if unsupported_count > 0 and (deva_count + tamil_count + latin_count) < unsupported_count:
        return {"lang": "EN", "variant": "unsupported", "supported": False}

    if tamil_count >= max(2, deva_count):
        return {"lang": "TA", "variant": "ta", "supported": True}
    if deva_count >= 2:
        return {"lang": "HI", "variant": "hi", "supported": True}

    tokens = set(re.findall(r"[a-z]+", raw.lower()))
    hi_hits = len(tokens & HINGLISH_MARKERS)
    ta_hits = len(tokens & TANGLISH_MARKERS)
    if ta_hits >= 2 and ta_hits >= hi_hits:
        return {"lang": "TA", "variant": "tanglish", "supported": True}
    if hi_hits >= 2:
        return {"lang": "HI", "variant": "hinglish", "supported": True}

    return {"lang": "EN", "variant": "en", "supported": True}


class SarvamTranslator:
    """Client interface for Sarvam ``mayura:v1`` translation (with optional cache dict)."""

    def __init__(
        self,
        endpoint: str = "https://api.sarvam.ai/translate",
        model: str = "mayura:v1",
        api_key_env: str = "SARVAM_API_KEY",
        timeout_sec: float = 30.0,
        cache: Optional[dict[str, str]] = None,
        cache_path: Optional[str | Path] = None,
    ) -> None:
        self.endpoint = endpoint
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_sec = timeout_sec
        self.cache: dict[str, str] = cache if cache is not None else {}
        self.cache_path = Path(cache_path) if cache_path is not None else None
        if self.cache_path is not None and self.cache_path.exists():
            with self.cache_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    raw = line.strip()
                    if not raw:
                        continue
                    obj = json.loads(raw)
                    k = obj.get("key")
                    v = obj.get("translated_text")
                    if k is not None and v is not None:
                        self.cache[str(k)] = str(v)

    def _persist(self, key: str, translated_text: str) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps({"key": key, "translated_text": translated_text}, ensure_ascii=False)
                + "\n"
            )

    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        mode: str = "formal",
    ) -> str:
        """Translate ``text`` between EN/HI/TA using Sarvam ``mayura:v1``."""
        src = SARVAM_LANG_MAP.get(source_lang, source_lang)
        tgt = SARVAM_LANG_MAP.get(target_lang, target_lang)
        if src == tgt:
            return text

        cache_key = f"{self.model}|{src}|{tgt}|{mode}|{text}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        api_key = get_api_key(self.api_key_env, required=True)
        headers = {
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "input": text,
            "source_language_code": src,
            "target_language_code": tgt,
            "model": self.model,
            "mode": mode,
        }
        last_exc: Optional[BaseException] = None
        for attempt in range(5):
            try:
                time.sleep(0.25)
                with httpx.Client(timeout=self.timeout_sec) as client:
                    resp = client.post(self.endpoint, headers=headers, json=payload)
                    if getattr(resp, "status_code", 200) == 429:
                        time.sleep(2.0 * (2 ** attempt))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                translated = str(data["translated_text"])
                self.cache[cache_key] = translated
                self._persist(cache_key, translated)
                return translated
            except Exception as exc:
                last_exc = exc
                if attempt == 4:
                    raise
                time.sleep(1.5 * (2 ** attempt))
        assert last_exc is not None
        raise last_exc
