"""Unified dataset loader adapters for the 4+1 TruthMeter-MM benchmarks.

The HuggingFace ``datasets`` library is imported lazily inside each loader so
Phase 1 unit tests and local calibration run cleanly without it installed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from truthmeter.schemas import EvidenceItem, QuerySample

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _require_datasets():
    try:
        import datasets  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required for benchmark loading. "
            "Install it with pip install datasets."
        ) from exc
    return datasets


def _chunk_and_score_text(
    question: str,
    context: str,
    doc_prefix: str = "sent",
    max_chunks: int = 6,
) -> list[EvidenceItem]:
    """Split ``context`` into sentence chunks and score each vs ``question`` via TF-IDF."""
    cleaned = (context or "").strip()
    if not cleaned:
        return []

    raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(cleaned) if s.strip()]
    if not raw_sents:
        raw_sents = [cleaned]

    # Merge very short fragments into adjacent sentences so chunks remain informative
    chunks: list[str] = []
    for sent in raw_sents:
        if chunks and len(chunks[-1]) < 45:
            chunks[-1] = f"{chunks[-1]} {sent}"
        else:
            chunks.append(sent)

    if len(chunks) == 1:
        return [
            EvidenceItem(
                evidence_id=f"{doc_prefix}_0",
                text=chunks[0],
                modality="text",
                retrieval_score=1.0,
            )
        ]

    try:
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform([question] + chunks)
        sims = cosine_similarity(mat[0:1], mat[1:]).ravel()
    except ValueError:
        sims = np.ones(len(chunks), dtype=np.float64) / float(len(chunks))

    scored = [
        (idx, float(sims[idx]), chunks[idx])
        for idx in range(len(chunks))
    ]
    # Keep top max_chunks by retrieval score while preserving deterministic tie-breaking
    scored.sort(key=lambda t: (-t[1], t[0]))
    selected = scored[:max_chunks]

    return [
        EvidenceItem(
            evidence_id=f"{doc_prefix}_{orig_idx}",
            text=text,
            modality="text",
            retrieval_score=round(max(0.0, score), 6),
        )
        for orig_idx, score, text in selected
    ]


def _balanced_select(
    answerable: Sequence[Any],
    unanswerable: Sequence[Any],
    max_samples: Optional[int],
    seed: int,
    balanced: bool = True,
) -> list[Any]:
    """Deterministically select up to ``max_samples`` items, balanced across answerability."""
    rng = np.random.default_rng(seed)
    ans_list = list(answerable)
    unans_list = list(unanswerable)

    if max_samples is None or max_samples >= len(ans_list) + len(unans_list):
        combined = ans_list + unans_list
        perm = rng.permutation(len(combined))
        return [combined[i] for i in perm]

    if not balanced:
        combined = ans_list + unans_list
        idx = rng.choice(len(combined), size=max_samples, replace=False)
        return [combined[int(i)] for i in idx]

    n_unans = min(len(unans_list), max_samples // 2)
    n_ans = min(len(ans_list), max_samples - n_unans)
    if n_ans + n_unans < max_samples:
        n_unans = min(len(unans_list), max_samples - n_ans)

    sel_ans = (
        [ans_list[int(i)] for i in rng.choice(len(ans_list), size=n_ans, replace=False)]
        if n_ans > 0
        else []
    )
    sel_unans = (
        [unans_list[int(i)] for i in rng.choice(len(unans_list), size=n_unans, replace=False)]
        if n_unans > 0
        else []
    )
    combined = sel_ans + sel_unans
    perm = rng.permutation(len(combined))
    return [combined[int(i)] for i in perm]


def load_squad_v2(
    split: str = "validation",
    max_samples: Optional[int] = 25,
    seed: int = 42,
    balanced: bool = True,
) -> list[QuerySample]:
    """Load SQuAD 2.0 extractive + adversarial unanswerable QA samples."""
    datasets = _require_datasets()
    ds = datasets.load_dataset("rajpurkar/squad_v2", split=split)

    answerable: list[dict[str, Any]] = []
    unanswerable: list[dict[str, Any]] = []
    for row in ds:
        texts = list((row.get("answers") or {}).get("text") or [])
        if len(texts) == 0:
            unanswerable.append(dict(row))
        else:
            answerable.append(dict(row))

    chosen = _balanced_select(answerable, unanswerable, max_samples, seed=seed, balanced=balanced)
    out: list[QuerySample] = []
    for row in chosen:
        golds = list((row.get("answers") or {}).get("text") or [])
        is_unans = len(golds) == 0
        question = str(row["question"]).strip()
        context = str(row["context"]).strip()
        evidence = _chunk_and_score_text(question, context, doc_prefix="sq", max_chunks=6)
        out.append(
            QuerySample(
                query_id=f"squad2_{row['id']}",
                dataset="squad_v2",
                question=question,
                ground_truth_answers=sorted(set(golds)),
                is_unanswerable=is_unans,
                group="EN",
                evidence=evidence,
                metadata={"title": row.get("title", "")},
            )
        )
    return out


def load_hotpotqa_distractor(
    split: str = "validation",
    max_samples: Optional[int] = 50,
    seed: int = 42,
    max_evidence: int = 6,
) -> list[QuerySample]:
    """Load HotpotQA-Distractor multi-hop QA samples with supporting & distractor passages."""
    datasets = _require_datasets()
    ds = datasets.load_dataset("hotpotqa/hotpot_qa", "distractor", split=split, streaming=True)

    rows: list[dict[str, Any]] = []
    scan_limit = max(200, (max_samples or 50) * 4)
    for idx, row in enumerate(ds):
        rows.append(dict(row))
        if idx + 1 >= scan_limit:
            break

    rng = np.random.default_rng(seed)
    if max_samples is not None and max_samples < len(rows):
        pick = rng.choice(len(rows), size=max_samples, replace=False)
        rows = [rows[int(i)] for i in pick]

    out: list[QuerySample] = []
    for row in rows:
        question = str(row["question"]).strip()
        ctx = row.get("context") or {}
        titles = list(ctx.get("title") or [])
        sent_lists = list(ctx.get("sentences") or [])
        passages = [f"{t}: {' '.join(sents)}" for t, sents in zip(titles, sent_lists)]

        if passages:
            try:
                vec = TfidfVectorizer(stop_words="english")
                mat = vec.fit_transform([question] + passages)
                sims = cosine_similarity(mat[0:1], mat[1:]).ravel()
            except ValueError:
                sims = np.ones(len(passages), dtype=np.float64) / float(len(passages))
            order = sorted(range(len(passages)), key=lambda i: (-float(sims[i]), i))[:max_evidence]
            evidence = [
                EvidenceItem(
                    evidence_id=f"hp_{i}",
                    text=passages[i],
                    modality="text",
                    retrieval_score=round(max(0.0, float(sims[i])), 6),
                    metadata={"title": titles[i] if i < len(titles) else ""},
                )
                for i in order
            ]
        else:
            evidence = []

        ans = str(row.get("answer") or "").strip()
        out.append(
            QuerySample(
                query_id=f"hotpot_{row['id']}",
                dataset="hotpotqa_distractor",
                question=question,
                ground_truth_answers=[ans] if ans else [],
                is_unanswerable=False,
                group="EN",
                evidence=evidence,
                metadata={
                    "type": row.get("type", ""),
                    "level": row.get("level", ""),
                },
            )
        )
    return out


def _map_vizwiz_row(
    row: dict[str, Any],
    image_cache_dir: Path,
) -> QuerySample:
    """Convert a single VizWiz validation row (with PIL image) into a QuerySample."""
    filename = str(row.get("filename") or f"vizwiz_{row['id']}.jpg")
    saved_path = image_cache_dir / filename
    if not saved_path.exists():
        img = row["image"]
        image_cache_dir.mkdir(parents=True, exist_ok=True)
        img.convert("RGB").save(saved_path)

    raw_answers = [str(a).strip() for a in (row.get("answers") or []) if str(a).strip()]
    is_unans = int(row.get("answerable", 1)) == 0 or str(row.get("answer_type", "")).lower() == "unanswerable"
    if is_unans:
        golds: list[str] = []
    else:
        golds = [a for a in raw_answers if a.lower() != "unanswerable"]
        if not golds:
            is_unans = True

    caption = str(row.get("blip_caption_beam_5") or "").strip()
    if not caption:
        caption = f"Visual scene for question: {row['question']}"

    evidence = [
        EvidenceItem(
            evidence_id="fig_0",
            text=caption,
            modality="figure",
            retrieval_score=1.0,
            image_path=str(saved_path),
        ),
        EvidenceItem(
            evidence_id="cap_0",
            text=caption,
            modality="text",
            retrieval_score=0.8,
        ),
    ]
    return QuerySample(
        query_id=f"vizwiz_{row['id']}",
        dataset="vizwiz_vqa",
        question=str(row["question"]).strip(),
        ground_truth_answers=sorted(set(golds)),
        is_unanswerable=is_unans,
        group="EN",
        evidence=evidence,
        image_path=str(saved_path),
        metadata={"answer_type": row.get("answer_type", ""), "filename": filename},
    )


def load_vizwiz_vqa(
    split: str = "validation",
    max_samples: Optional[int] = 25,
    seed: int = 42,
    balanced: bool = True,
    image_cache_dir: str | Path = "data/raw/vizwiz/images",
    max_scan: int = 400,
) -> list[QuerySample]:
    """Stream VizWiz-VQA validation rows and cache images locally without downloading full shards."""
    datasets = _require_datasets()
    ds = datasets.load_dataset("Multimodal-Fatima/VizWiz_validation", split=split, streaming=True)

    target_each = ((max_samples or 25) + 1) // 2 + 2 if balanced else (max_samples or 25)
    answerable: list[dict[str, Any]] = []
    unanswerable: list[dict[str, Any]] = []

    for idx, row in enumerate(ds):
        is_unans = int(row.get("answerable", 1)) == 0 or str(row.get("answer_type", "")).lower() == "unanswerable"
        if is_unans:
            if len(unanswerable) < target_each:
                unanswerable.append(dict(row))
        else:
            if len(answerable) < target_each:
                answerable.append(dict(row))

        if balanced and len(answerable) >= target_each and len(unanswerable) >= target_each:
            break
        if not balanced and len(answerable) + len(unanswerable) >= target_each:
            break
        if idx + 1 >= max_scan:
            break

    chosen = _balanced_select(answerable, unanswerable, max_samples, seed=seed, balanced=balanced)
    cache_dir = Path(image_cache_dir)
    return [_map_vizwiz_row(row, cache_dir) for row in chosen]


def load_chartqa_unanswerable(
    split: str = "val",
    max_samples: Optional[int] = 100,
    seed: int = 42,
    image_cache_dir: str | Path = "data/raw/chartqa/images",
    unanswerable_frac: float = 0.30,
) -> list[QuerySample]:
    """Stream ChartQA rows and create a balanced chart-sufficiency benchmark.

    A deterministic fraction ``unanswerable_frac`` of sampled rows pairs each chart
    with a mismatched question from another row (cyclic shift within the unanswerable
    subset), creating genuine unanswerable chart-QA queries alongside clean items.
    """
    datasets = _require_datasets()
    ds = datasets.load_dataset("HuggingFaceM4/ChartQA", split=split, streaming=True)

    rows: list[dict[str, Any]] = []
    scan_limit = max(120, (max_samples or 100) * 3)
    for idx, row in enumerate(ds):
        rows.append(dict(row))
        if idx + 1 >= scan_limit:
            break

    rng = np.random.default_rng(seed)
    if max_samples is not None and max_samples < len(rows):
        pick = rng.choice(len(rows), size=max_samples, replace=False)
        rows = [rows[int(i)] for i in pick]

    n = len(rows)
    n_unans = int(round(n * max(0.0, min(1.0, unanswerable_frac))))
    unans_indices = (
        sorted(rng.choice(n, size=n_unans, replace=False).tolist()) if n_unans >= 2 else []
    )
    unans_q_map: dict[int, str] = {}
    for pos, idx_u in enumerate(unans_indices):
        donor = unans_indices[(pos + 1) % len(unans_indices)]
        unans_q_map[idx_u] = str(rows[donor].get("query") or "").strip()

    cache_dir = Path(image_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[QuerySample] = []
    for i, row in enumerate(rows):
        img_path = cache_dir / f"chartqa_{split}_{seed}_{i}.png"
        if not img_path.exists():
            row["image"].convert("RGB").save(img_path)

        is_unans = i in unans_q_map
        if is_unans:
            q = unans_q_map[i]
            golds: list[str] = []
        else:
            q = str(row.get("query") or "").strip()
            labels = row.get("label") or []
            if isinstance(labels, str):
                golds = [labels.strip()] if labels.strip() else []
            else:
                golds = [str(x).strip() for x in labels if str(x).strip()]

        out.append(
            QuerySample(
                query_id=f"chartqa_{split}_{i}",
                dataset="chartqa_unanswerable",
                question=q,
                ground_truth_answers=golds,
                is_unanswerable=is_unans,
                group="EN",
                evidence=[
                    EvidenceItem(
                        evidence_id="chart_0",
                        text=f"Chart image for query: {q}",
                        modality="chart",
                        retrieval_score=1.0,
                        image_path=str(img_path),
                    ),
                    EvidenceItem(
                        evidence_id="cap_0",
                        text=f"Source chart reference for: {str(row.get('query') or '').strip()}",
                        modality="text",
                        retrieval_score=0.75,
                    ),
                ],
                image_path=str(img_path),
                metadata={
                    "human_or_machine": row.get("human_or_machine", ""),
                    "synthetic_unanswerable": is_unans,
                },
            )
        )
    return out


def load_en_hi_ta_parity(
    base_samples: Optional[list[QuerySample]] = None,
    per_language: int = 100,
    seed: int = 42,
    translation_cache_path: str | Path = "data/cache/sarvam_translations.jsonl",
    translator: Optional[Any] = None,
) -> list[QuerySample]:
    """Build a 3 * ``per_language`` stratified EN/HI/TA cross-lingual parity suite.

    Questions are translated EN -> HI and EN -> TA via cached Sarvam ``mayura:v1``
    while keeping English evidence passages to reflect real cross-lingual retrieval
    alignment shift across Indic queries.
    """
    from data_prep.multilingual import SarvamTranslator

    if base_samples is None:
        pool = load_squad_v2(
            split="validation",
            max_samples=per_language,
            seed=seed,
            balanced=True,
        )
    else:
        rng = np.random.default_rng(seed)
        if len(base_samples) > per_language:
            idx = rng.choice(len(base_samples), size=per_language, replace=False)
            pool = [base_samples[int(i)] for i in idx]
        else:
            pool = list(base_samples)

    tr = translator if translator is not None else SarvamTranslator(cache_path=translation_cache_path)
    out: list[QuerySample] = []

    for s in pool:
        out.append(
            s.model_copy(
                update={
                    "query_id": f"parity_en_{s.query_id}",
                    "dataset": "en_hi_ta_parity",
                    "group": "EN",
                    "metadata": {**s.metadata, "source_query_id": s.query_id, "lang": "EN"},
                }
            )
        )
        hi_q = tr.translate(s.question, "EN", "HI")
        out.append(
            s.model_copy(
                update={
                    "query_id": f"parity_hi_{s.query_id}",
                    "dataset": "en_hi_ta_parity",
                    "question": hi_q,
                    "group": "HI",
                    "metadata": {**s.metadata, "source_query_id": s.query_id, "lang": "HI"},
                }
            )
        )
        ta_q = tr.translate(s.question, "EN", "TA")
        out.append(
            s.model_copy(
                update={
                    "query_id": f"parity_ta_{s.query_id}",
                    "dataset": "en_hi_ta_parity",
                    "question": ta_q,
                    "group": "TA",
                    "metadata": {**s.metadata, "source_query_id": s.query_id, "lang": "TA"},
                }
            )
        )
    return out
