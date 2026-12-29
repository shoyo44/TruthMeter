"""Axis 2: Inter-Source & Cross-Modal Conflict Risk (R_conf) in [0, 1].

R_conf(q, E) = max_{1 <= i < j <= k} P_contra(e_i, e_j | q)
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Tuple

from scoring.nli import NLIScorer
from truthmeter.schemas import EvidenceItem

VLMConflictFn = Callable[[EvidenceItem, EvidenceItem, str], float]
_VISUAL_MODALITIES = {"figure", "chart"}


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def compute_r_conf(
    evidence_items: Sequence[EvidenceItem],
    nli_scorer: NLIScorer,
    query: str = "",
    vlm_conflict_fn: Optional[VLMConflictFn] = None,
) -> Tuple[float, Optional[Tuple[str, str]], list[dict[str, Any]]]:
    """Compute max pairwise contradiction risk across text-text and visual-text pairs.

    Returns ``(r_conf, dominant_pair_ids, pair_records)``.
    """
    k = len(evidence_items)
    if k < 2:
        return 0.0, None, []

    max_contra = 0.0
    best_pair: Optional[Tuple[str, str]] = None
    records: list[dict[str, Any]] = []

    q_prefix = f"Question: {query.strip()} | " if query.strip() else ""

    for i in range(k):
        for j in range(i + 1, k):
            a = evidence_items[i]
            b = evidence_items[j]
            a_vis = a.modality in _VISUAL_MODALITIES
            b_vis = b.modality in _VISUAL_MODALITIES

            if vlm_conflict_fn is not None and (a_vis ^ b_vis):
                fig_item, txt_item = (a, b) if a_vis else (b, a)
                p_contra = _clamp01(float(vlm_conflict_fn(fig_item, txt_item, query)))
                mode = "cross_modal_vlm"
            else:
                ta = f"{q_prefix}{a.text}"
                tb = f"{q_prefix}{b.text}"
                s_ab = nli_scorer.score_pair(ta, tb)
                s_ba = nli_scorer.score_pair(tb, ta)
                p_contra = _clamp01(max(float(s_ab.contradiction), float(s_ba.contradiction)))
                mode = "text_nli_sym"

            records.append(
                {
                    "id_i": a.evidence_id,
                    "id_j": b.evidence_id,
                    "modality_i": a.modality,
                    "modality_j": b.modality,
                    "mode": mode,
                    "p_contra": p_contra,
                }
            )
            if p_contra >= max_contra:
                max_contra = p_contra
                best_pair = (a.evidence_id, b.evidence_id)

    return _clamp01(max_contra), best_pair, records
