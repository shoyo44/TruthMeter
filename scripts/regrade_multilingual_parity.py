"""Back-translate cached HI/TA draft answers to EN via Sarvam mayura:v1 and re-grade.

Only updates ``is_correct`` and ``metadata['draft_answer_en']``; never modifies
``entailment_probs``, ``pair_contradiction_probs``, ``semantic_cluster_ids``, or
any other model risk signal.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep.multilingual import SarvamTranslator
from eval.grading import hybrid_grade
from scoring.nli import DeBERTaNLIScorer
from truthmeter.cache import RecordCache
from truthmeter.env import load_project_env
from truthmeter.schemas import GenerationRecord, QuerySample

CACHE_PATH = ROOT / "data" / "cache" / "llama31_8b_parity_en_hi_ta.jsonl"
MANIFEST_PATH = ROOT / "data" / "manifests" / "parity_clean_seed42.jsonl"
TRANS_CACHE = ROOT / "data" / "cache" / "sarvam_translations.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Back-translate cached HI/TA draft answers to EN via Sarvam mayura:v1 and re-grade."
    )
    parser.add_argument(
        "--cache",
        type=str,
        default=str(CACHE_PATH),
        help="Path to GenerationRecord JSONL cache (default: llama31_8b_parity_en_hi_ta.jsonl).",
    )
    args = parser.parse_args()
    cache_path = Path(args.cache)

    load_project_env()
    samples = [
        QuerySample.model_validate(json.loads(l))
        for l in MANIFEST_PATH.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    by_qid = {s.query_id: s for s in samples}
    recs = [
        GenerationRecord.model_validate(json.loads(l))
        for l in cache_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    tr = SarvamTranslator(model="mayura:v1", cache_path=TRANS_CACHE)
    nli = DeBERTaNLIScorer(
        model_name="cross-encoder/nli-deberta-v3-small", device="cpu", batch_size=16
    )

    updated: list[GenerationRecord] = []
    examples: list[tuple[str, str, str, list[str], bool, bool]] = []
    old_stats = {"EN": [0, 0], "HI": [0, 0], "TA": [0, 0]}
    new_stats = {"EN": [0, 0], "HI": [0, 0], "TA": [0, 0]}
    n_translated = 0
    n_flipped = 0

    for idx, rec in enumerate(recs, start=1):
        s = by_qid.get(rec.query_id)
        if s is None:
            raise RuntimeError(f"Missing manifest sample for {rec.query_id}")

        meta = dict(rec.metadata)
        old_corr = bool(rec.is_correct)
        en_ans = meta.get("draft_answer_en", "")

        if rec.group in ("HI", "TA") and rec.draft_answer.strip() and not s.is_unanswerable:
            en_ans = tr.translate(rec.draft_answer.strip(), rec.group, "EN")
            meta["draft_answer_en"] = en_ans
            n_translated += 1

        if s.is_unanswerable:
            new_corr = False
        else:
            new_corr = hybrid_grade(
                rec.draft_answer, s.ground_truth_answers, False, False, nli_scorer=nli
            )
            if (not new_corr) and en_ans:
                new_corr = hybrid_grade(
                    en_ans, s.ground_truth_answers, False, False, nli_scorer=nli
                )

            old_stats[rec.group][1] += 1
            new_stats[rec.group][1] += 1
            old_stats[rec.group][0] += int(old_corr)
            new_stats[rec.group][0] += int(new_corr)

        if old_corr != new_corr:
            n_flipped += 1
            if rec.group in ("HI", "TA") and len(examples) < 8:
                examples.append(
                    (
                        rec.group,
                        rec.draft_answer,
                        en_ans,
                        s.ground_truth_answers[:2],
                        old_corr,
                        new_corr,
                    )
                )

        updated.append(rec.model_copy(update={"is_correct": new_corr, "metadata": meta}))
        if idx % 50 == 0 or idx == len(recs):
            print(f"Processed {idx}/{len(recs)} (translated={n_translated}, flipped={n_flipped})", flush=True)

    with cache_path.open("w", encoding="utf-8") as fh:
        for r in updated:
            fh.write(json.dumps(r.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n")
    RecordCache(cache_path).export_parquet(cache_path.with_suffix(".parquet"))

    print(f"\n=== BEFORE vs AFTER ANSWERABLE ACCURACY ({cache_path.name}) ===")
    for g in ("EN", "HI", "TA"):
        oc, ot = old_stats[g]
        nc, nt = new_stats[g]
        print(f"  {g}: {oc}/{ot} ({oc/max(1,ot):.1%})  -->  {nc}/{nt} ({nc/max(1,nt):.1%})")
    print(f"Total flipped labels: {n_flipped} | Translated answers: {n_translated}")
    print("\nSample HI/TA flipped predictions:")
    for g, raw, en, golds, oc, nc in examples:
        print(f"  [{g}] {oc}->{nc} | raw={raw[:45]!r} | en={en[:45]!r} | gold={golds}")


if __name__ == "__main__":
    main()
