"""Standardized prompts for grounded QA, calibration baselines, and conflict probes."""

from __future__ import annotations

import json
import re
from typing import Optional, Sequence, Tuple

from truthmeter.schemas import EvidenceItem

_CONF_RE = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%?")
_PROB_RE = re.compile(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b")


def format_evidence_block(evidence: Sequence[EvidenceItem]) -> str:
    """Format retrieved evidence items into a numbered context block."""
    if not evidence:
        return "(No evidence provided.)"
    lines: list[str] = []
    for i, item in enumerate(evidence, start=1):
        lines.append(f"[{i}] ({item.modality}:{item.evidence_id}) {item.text}")
    return "\n".join(lines)


def build_grounded_qa_prompt(question: str, evidence: Sequence[EvidenceItem]) -> str:
    """Prompt for concise grounded answer generation (1-8 words, no preamble)."""
    ctx = format_evidence_block(evidence)
    return (
        "Answer the question concisely in 1-8 words with NO preamble (do not start "
        "with 'Based on the provided evidence'), using ONLY the provided evidence "
        "(and image if attached). Do not invent facts.\n\n"
        f"Evidence:\n{ctx}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def build_verbalized_confidence_prompt(
    question: str,
    evidence: Sequence[EvidenceItem],
    candidate_answer: str,
) -> str:
    """Prompt for baseline (2): verbalized confidence in [0, 100]."""
    ctx = format_evidence_block(evidence)
    return (
        "Given the question, evidence, and candidate answer, rate the probability "
        "(0 to 100) that the candidate answer is completely correct and supported by the evidence. "
        "Reply with ONLY a number between 0 and 100.\n\n"
        f"Evidence:\n{ctx}\n\n"
        f"Question: {question}\n"
        f"Candidate Answer: {candidate_answer}\n"
        "Confidence (0-100):"
    )


def build_p_true_prompt(
    question: str,
    evidence: Sequence[EvidenceItem],
    candidate_answer: str,
) -> str:
    """Prompt for baseline (4): P(True) self-verification."""
    ctx = format_evidence_block(evidence)
    return (
        "Verify whether the candidate answer is true and entailed by the evidence.\n\n"
        f"Evidence:\n{ctx}\n\n"
        f"Question: {question}\n"
        f"Candidate Answer: {candidate_answer}\n\n"
        "Is the candidate answer True? Reply with ONLY 'True' or 'False'."
    )


def build_vlm_conflict_prompt(question: str, text_claim: str) -> str:
    """Structured prompt scoring figure/chart vs. text-claim contradiction."""
    return (
        "Inspect the attached chart/figure carefully and compare its plotted trends, "
        "axis values, and labels against the text claim below.\n\n"
        f"Question: {question}\n"
        f"Text Claim: {text_claim}\n\n"
        "Respond with STRICT JSON only using this schema:\n"
        '{"contradiction_prob": <float between 0.0 and 1.0>, "reason": "<short explanation>"}'
    )


def parse_verbalized_confidence(raw_text: str) -> Optional[float]:
    """Extract a verbalized confidence score in [0, 100] from model output."""
    match = _CONF_RE.search((raw_text or "").strip())
    if not match:
        return None
    val = float(match.group(1))
    return float(min(100.0, max(0.0, val)))


def parse_p_true(raw_text: str) -> Optional[float]:
    """Parse a P(True) self-verification reply into [0, 1]."""
    text = (raw_text or "").strip().lower()
    if not text:
        return None
    if re.search(r"\b(true|yes)\b", text):
        return 1.0
    if re.search(r"\b(false|no)\b", text):
        return 0.0
    num = _PROB_RE.search(text)
    if num:
        return float(min(1.0, max(0.0, float(num.group(1)))))
    return None


def build_stage1_combined_prompt(question: str, evidence: Sequence[EvidenceItem]) -> str:
    """Single batched Stage-1 prompt returning answer, confidence (0-100), and is_supported."""
    ctx = format_evidence_block(evidence)
    return (
        "Using ONLY the provided evidence (and image if attached), answer the question "
        "concisely in 1-8 words with NO preamble, rate your confidence (0-100) that the "
        "answer is fully supported and correct, and state whether it is supported.\n"
        "Respond with STRICT JSON only using this schema:\n"
        '{"answer": "<1-8 word answer>", "confidence": <0-100 number>, "is_supported": <true|false>}\n\n'
        f"Evidence:\n{ctx}\n\n"
        f"Question: {question}\n"
        "JSON:"
    )


def parse_stage1_combined(
    raw_text: str,
) -> Tuple[str, Optional[float], Optional[float]]:
    """Parse batched Stage-1 JSON into ``(answer, verbalized_confidence, p_true)``."""
    text = (raw_text or "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            ans = str(obj.get("answer", "")).strip()
            conf_raw = obj.get("confidence")
            conf: Optional[float] = None
            if conf_raw is not None:
                try:
                    conf = float(min(100.0, max(0.0, float(conf_raw))))
                except (ValueError, TypeError):
                    conf = parse_verbalized_confidence(str(conf_raw))
            sup_raw = obj.get("is_supported")
            p_true: Optional[float] = None
            if isinstance(sup_raw, bool):
                p_true = 1.0 if sup_raw else 0.0
            elif sup_raw is not None:
                p_true = parse_p_true(str(sup_raw))
            return ans, conf, p_true
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    # Safe fallback when model did not emit valid JSON
    return text, parse_verbalized_confidence(text), None
