"""Controlled conflict-injection perturbations (standalone, no ACM_Project imports)."""

from __future__ import annotations

import copy
import re
from typing import Sequence, Tuple

import numpy as np

from truthmeter.schemas import EvidenceItem, QuerySample

_POLARITY_SWAPS = (
    (r"\boutperforms\b", "underperforms"),
    (r"\bimproves\b", "degrades"),
    (r"\bexceeds\b", "falls below"),
    (r"\bincreases\b", "decreases"),
    (r"\bhigher\b", "lower"),
    (r"\bmore\b", "less"),
    (r"\battains\b", "fails to attain"),
    (r"\byes\b", "no"),
    (r"\btrue\b", "false"),
)


def perturb_text_contradiction(text: str, seed: int = 42) -> str:
    """Create a deterministic contradictory version of a text passage."""
    rng = np.random.default_rng(seed)
    new_text = text

    # Flip numeric values deterministically if present
    def _flip_number(match: re.Match[str]) -> str:
        raw = match.group(0)
        try:
            val = float(raw)
        except ValueError:
            return raw
        if 0.0 <= val <= 1.0 and "." in raw:
            return "0.01" if val > 0.2 else "0.99"
        if val == 0:
            return str(int(rng.integers(50, 100)))
        flipped = max(1, int(round(val * 0.1))) if val >= 10 else val + 5
        return str(flipped)

    num_updated = re.sub(r"\b\d+(?:\.\d+)?\b", _flip_number, new_text, count=2)
    changed = num_updated != new_text
    new_text = num_updated

    for pattern, repl in _POLARITY_SWAPS:
        updated = re.sub(pattern, repl, new_text, count=1, flags=re.IGNORECASE)
        if updated != new_text:
            new_text = updated
            changed = True
            break

    if not changed:
        new_text = f"Contrary to earlier accounts, it is not the case that: {text}"
    else:
        new_text = f"{new_text} This supersedes the earlier figure reported in prior records."
    return new_text


def perturb_caption_contradiction(evidence: EvidenceItem) -> Tuple[EvidenceItem, str]:
    """Deep-copy an EvidenceItem and perturb its caption/text claim to contradict visual data."""
    orig_text = evidence.text
    new_text = re.sub(r"\b0\.\d+\b", "0.01", orig_text)
    new_text = re.sub(
        r"\b(?:outperforms|improves|exceeds|attains)\b",
        "underperforms",
        new_text,
        flags=re.IGNORECASE,
    )
    if new_text == orig_text:
        new_text = (
            f"{orig_text} Updated analysis indicates 0% accuracy "
            "and no improvement across the evaluated baselines."
        )
    else:
        new_text = f"{new_text} Updated analysis reports 0% gain over the baseline."

    new_meta = copy.deepcopy(evidence.metadata)
    new_meta["perturbed_contradiction"] = True
    perturbed = evidence.model_copy(update={"text": new_text, "metadata": new_meta})
    note = f"Perturbed {evidence.evidence_id} ({evidence.modality}) to contradict primary evidence."
    return perturbed, note


def inject_conflicts(
    samples: Sequence[QuerySample],
    rate: float,
    seed: int = 42,
) -> list[QuerySample]:
    """Inject controlled contradiction evidence into a fraction ``rate`` of samples.

    Supports ``rate in [0.0, 1.0]`` (e.g., 0.0, 0.2, 0.5 stress tests).
    """
    if not (0.0 <= rate <= 1.0):
        raise ValueError(f"Conflict injection rate must be in [0, 1], got {rate}.")

    pct = int(round(rate * 100))
    tag = f"conflict_{pct}"
    n = len(samples)
    n_inject = int(round(n * rate))

    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(n, size=n_inject, replace=False).tolist()) if n_inject > 0 else set()

    out: list[QuerySample] = []
    for idx, sample in enumerate(samples):
        meta = copy.deepcopy(sample.metadata)
        ev_list = [e.model_copy(deep=True) for e in sample.evidence]

        if idx in chosen and ev_list:
            base = ev_list[0]
            if base.modality in ("figure", "chart"):
                perturbed_ev, note = perturb_caption_contradiction(base)
                new_meta = copy.deepcopy(perturbed_ev.metadata)
                new_meta["source_id"] = base.evidence_id
                new_meta["source_modality"] = base.modality
                perturbed_ev = perturbed_ev.model_copy(
                    update={
                        "evidence_id": f"{base.evidence_id}_contra",
                        "modality": "text",
                        "image_path": None,
                        "metadata": new_meta,
                    }
                )
            else:
                contra_text = perturb_text_contradiction(base.text, seed=seed + idx)
                perturbed_ev = EvidenceItem(
                    evidence_id=f"{base.evidence_id}_contra",
                    text=contra_text,
                    modality=base.modality,
                    retrieval_score=base.retrieval_score,
                    metadata={"perturbed_contradiction": True, "source_id": base.evidence_id},
                )
                note = f"Injected contradictory text for {base.evidence_id}."
            ev_list.append(perturbed_ev)
            meta["conflict_injected"] = True
            meta["conflict_note"] = note
            meta["expected_cause"] = "Conflicting Evidence"
        else:
            meta["conflict_injected"] = False

        out.append(
            sample.model_copy(
                update={
                    "evidence": ev_list,
                    "perturbation": tag,
                    "metadata": meta,
                }
            )
        )
    return out
