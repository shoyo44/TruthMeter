"""Hybrid answer grading (EM / token F1 / gold-span + NLI entailment) and Cohen's kappa."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Optional, Sequence

from sklearn.metrics import cohen_kappa_score

from scoring.nli import NLIScorer

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_CITATION_TAG_RE = re.compile(r"【[^】]*】|\[\d+\]")
_MD_EMPH_RE = re.compile(r"[*_`]+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WS_RE = re.compile(r"\s+")

_REFUSAL_PATTERNS = (
    "does not specify",
    "does not provide",
    "cannot determine",
    "cannot be determined",
    "not mentioned",
    "no information",
    "insufficient evidence",
    "unanswerable",
)


def _strip_markup(text: str) -> str:
    cleaned = _CITATION_TAG_RE.sub(" ", text or "")
    cleaned = _MD_EMPH_RE.sub("", cleaned)
    return cleaned


def _normalize_text(text: str) -> str:
    low = _strip_markup(text).lower().translate(_PUNCT_TABLE)
    no_art = _ARTICLES_RE.sub(" ", low)
    return _WS_RE.sub(" ", no_art).strip()


def _is_refusal(prediction: str) -> bool:
    low = _strip_markup(prediction).lower()
    return any(pat in low for pat in _REFUSAL_PATTERNS)


def exact_match(prediction: str, gold_answers: Sequence[str]) -> bool:
    """Return True if normalized ``prediction`` matches any normalized gold answer."""
    if not gold_answers:
        return False
    norm_pred = _normalize_text(prediction)
    return any(norm_pred == _normalize_text(g) for g in gold_answers)


def gold_span_match(prediction: str, gold_answers: Sequence[str]) -> bool:
    """Return True if a non-refusal prediction contains any gold span on word boundaries."""
    if not gold_answers or _is_refusal(prediction):
        return False
    norm_pred = _normalize_text(prediction)
    if not norm_pred:
        return False
    for g in gold_answers:
        norm_g = _normalize_text(g)
        if not norm_g:
            continue
        if re.search(rf"\b{re.escape(norm_g)}\b", norm_pred):
            return True
    return False


def token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    """Return max token-level F1 between ``prediction`` and ``gold_answers``."""
    if not gold_answers:
        return 0.0
    pred_toks = _normalize_text(prediction).split()
    if not pred_toks:
        return 0.0
    best = 0.0
    pred_cnt = Counter(pred_toks)
    for g in gold_answers:
        gold_toks = _normalize_text(g).split()
        if not gold_toks:
            continue
        common = sum((pred_cnt & Counter(gold_toks)).values())
        if common == 0:
            continue
        prec = common / float(len(pred_toks))
        rec = common / float(len(gold_toks))
        best = max(best, 2.0 * prec * rec / (prec + rec))
    return float(best)


def hybrid_grade(
    prediction: str,
    gold_answers: Sequence[str],
    is_unanswerable: bool,
    abstained: bool = False,
    nli_scorer: Optional[NLIScorer] = None,
    f1_threshold: float = 0.5,
    entail_threshold: float = 0.6,
) -> bool:
    """Grade whether a model answer/decision is correct.

    - Unanswerable query: correct iff the system abstained.
    - Answerable query: incorrect if abstained; otherwise EM, token-F1 >= threshold,
      whole-word gold-span match (non-refusal), or unidirectional entailment
      ``prediction => gold`` with low contradiction (when ``nli_scorer`` is provided).
    """
    if is_unanswerable:
        return bool(abstained)
    if abstained:
        return False
    if exact_match(prediction, gold_answers):
        return True
    if token_f1(prediction, gold_answers) >= f1_threshold:
        return True
    if gold_span_match(prediction, gold_answers):
        return True
    if nli_scorer is not None and not _is_refusal(prediction):
        for g in gold_answers:
            if not g.strip():
                continue
            s_pg = nli_scorer.score_pair(prediction, g)
            if float(s_pg.entailment) >= entail_threshold and float(s_pg.contradiction) < 0.3:
                return True
    return False


def cohens_kappa(labels_a: Sequence[int | bool], labels_b: Sequence[int | bool]) -> float:
    """Compute Cohen's kappa inter-annotator agreement for audited hybrid grading."""
    if len(labels_a) == 0 or len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must be non-empty and equal length.")
    return float(cohen_kappa_score(list(labels_a), list(labels_b)))
