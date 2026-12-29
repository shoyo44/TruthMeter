"""Structured VLM probe scoring figure/chart vs. text-claim contradiction probability."""

from __future__ import annotations

import json
import re
from typing import Optional

from inference.base import BackboneClient
from inference.prompts import build_vlm_conflict_prompt
from truthmeter.schemas import EvidenceItem

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_FLOAT_RE = re.compile(r"\b(?:0(?:\.\d+)?|1(?:\.0+)?)\b")


def parse_contradiction_prob(raw_text: str) -> float:
    """Safely extract ``contradiction_prob in [0, 1]`` from a VLM JSON response."""
    text = (raw_text or "").strip()
    match = _JSON_OBJ_RE.search(text)
    if match:
        try:
            obj = json.loads(match.group(0))
            if "contradiction_prob" in obj:
                val = float(obj["contradiction_prob"])
                return float(min(1.0, max(0.0, val)))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    num_match = _FLOAT_RE.search(text)
    if num_match:
        return float(min(1.0, max(0.0, float(num_match.group(0)))))
    return 0.0


class VLMConflictProbe:
    """Computes P_contra(figure/chart, text_claim | q) via a multimodal BackboneClient."""

    def __init__(self, client: BackboneClient) -> None:
        self.client = client

    def score_pair(
        self,
        fig_item: EvidenceItem,
        text_item: EvidenceItem,
        question: str = "",
    ) -> float:
        """Score visual-textual contradiction in [0, 1]."""
        if not fig_item.image_path:
            return 0.0
        prompt = build_vlm_conflict_prompt(question=question, text_claim=text_item.text)
        resp = self.client.generate(
            prompt,
            image_path=fig_item.image_path,
            temperature=0.0,
            max_tokens=128,
        )
        return parse_contradiction_prob(resp.text)

    def __call__(
        self,
        fig_item: EvidenceItem,
        text_item: EvidenceItem,
        question: str = "",
        image_override: Optional[str] = None,
    ) -> float:
        target = (
            fig_item.model_copy(update={"image_path": image_override})
            if image_override is not None
            else fig_item
        )
        return self.score_pair(target, text_item, question=question)
