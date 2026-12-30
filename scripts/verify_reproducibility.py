"""Zero-GPU, zero-API-key reproducibility verifier for TruthMeter-MM.

Audits all committed raw JSONL inference logs (`data/cache/*.jsonl`) and
deterministic dataset manifests (`data/manifests/*.jsonl`) with SHA-256 hashes,
verifies GenerationRecord schema integrity and non-empty raw model outputs,
and recomputes paper metrics directly from cache to verify exact agreement with
`outputs/final_report/paper_summary.json`.

Usage:
    python scripts/verify_reproducibility.py         # audit all files + 2-suite live recompute
    python scripts/verify_reproducibility.py --full  # audit all files + all 10 suites recompute
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ablations import run_leave_one_axis_out
from truthmeter.schemas import GenerationRecord

CACHE_DIR = ROOT / "data" / "cache"
MAN_DIR = ROOT / "data" / "manifests"
SUMMARY_PATH = ROOT / "outputs" / "final_report" / "paper_summary.json"

SPOT_CHECK_SUITES = {
    "Gemini-3.5-FL / EN-HI-TA (60)",
    "Llama-3.1-8B / HotpotQA-0% (300)",
}

METRIC_MAP = [
    ("full_3axis_aurc_mean", "Full_3Axis", "aurc"),
    ("r_unc_aurc_mean", "R_unc", "aurc"),
    ("r_suff_aurc_mean", "R_suff", "aurc"),
    ("full_3axis_sel70_mean", "Full_3Axis", "sel_acc_70"),
    ("full_3axis_ece_mean", "Full_3Axis", "ece"),
    ("full_3axis_risk_viol_mean", "Full_3Axis", "risk_violation"),
]


def _sha256_prefix(path: Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def _audit_caches() -> tuple[int, int, list[str]]:
    errors: list[str] = []
    cache_files = sorted(CACHE_DIR.glob("*.jsonl"))
    print(f"=== RAW INFERENCE CACHES ({len(cache_files)} JSONL files) ===")
    total_rows = 0
    model_rows = 0
    for p in cache_files:
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        n = len(lines)
        total_rows += n
        digest = _sha256_prefix(p)
        if p.name in ("sarvam_translations.jsonl", "nli_baselines_gpu.jsonl"):
            kind = "translation_cache" if p.name == "sarvam_translations.jsonl" else "gpu_nli_baselines_cache"
            print(f"  {p.name:42s} | n={n:4d} | sha256={digest} | {kind}")
            continue
        model_rows += n
        models_seen: set[str] = set()
        nonempty_draft = 0
        has_samples = 0
        has_entail = 0
        has_timing = 0
        for idx, raw in enumerate(lines):
            try:
                rec = GenerationRecord.model_validate(json.loads(raw))
            except Exception as exc:
                errors.append(f"{p.name}:{idx + 1} schema error: {exc}")
                continue
            if not rec.query_id:
                errors.append(f"{p.name}:{idx + 1} empty query_id")
            models_seen.add(rec.model)
            if str(rec.draft_answer or "").strip():
                nonempty_draft += 1
            if rec.sampled_answers:
                has_samples += 1
            if rec.entailment_probs:
                has_entail += 1
            if rec.latency_ms is not None or rec.prompt_tokens is not None:
                has_timing += 1
        model_str = ",".join(sorted(models_seen)) or "?"
        if n > 0 and (nonempty_draft == 0 or has_entail == 0 or has_timing == 0):
            errors.append(
                f"{p.name} missing raw fields: draft={nonempty_draft}, "
                f"samples={has_samples}, entail={has_entail}, timing={has_timing}"
            )
        print(
            f"  {p.name:42s} | n={n:4d} | sha256={digest} | model={model_str:22s} "
            f"| draft={nonempty_draft}/{n} | samples={has_samples}/{n} | entail={has_entail}/{n}"
        )
    print(f"  TOTAL: {model_rows} LLM/VLM rows + {total_rows - model_rows} translation rows = {total_rows} cached JSONL rows\n")
    return total_rows, model_rows, errors


def _audit_manifests() -> tuple[int, list[str]]:
    errors: list[str] = []
    man_files = sorted(MAN_DIR.glob("*.jsonl"))
    print(f"=== DATASET MANIFESTS ({len(man_files)} JSONL files) ===")
    total_rows = 0
    for p in man_files:
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        n = len(lines)
        total_rows += n
        digest = _sha256_prefix(p)
        datasets: set[str] = set()
        for idx, raw in enumerate(lines):
            try:
                obj = json.loads(raw)
                if not obj.get("query_id"):
                    errors.append(f"{p.name}:{idx + 1} missing query_id")
                datasets.add(str(obj.get("dataset", "?")))
            except Exception as exc:
                errors.append(f"{p.name}:{idx + 1} JSON error: {exc}")
        print(f"  {p.name:42s} | n={n:4d} | sha256={digest} | dataset={','.join(sorted(datasets))}")
    print(f"  TOTAL: {total_rows} manifest records\n")
    return total_rows, errors


def _verify_metrics(full: bool) -> tuple[int, list[str]]:
    errors: list[str] = []
    if not SUMMARY_PATH.exists():
        return 0, [f"Missing summary file: {SUMMARY_PATH}"]
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    suites = summary.get("suites", {})
    targets = list(suites.items()) if full else [
        (k, v) for k, v in suites.items() if k in SPOT_CHECK_SUITES
    ]
    mode = "FULL (all suites)" if full else "SPOT-CHECK (2 suites; pass --full for all 10)"
    print(f"=== LIVE METRIC RECOMPUTATION [{mode}] ===")
    checked = 0
    for label, expected in targets:
        fname = expected["file"]
        p = CACHE_DIR / fname
        if not p.exists():
            errors.append(f"Missing cache file for {label}: {p}")
            continue
        recs = [
            GenerationRecord.model_validate(json.loads(l))
            for l in p.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        if len(recs) != expected["n_records"]:
            errors.append(
                f"{label}: row count mismatch got={len(recs)} expected={expected['n_records']}"
            )
            continue
        loao = run_leave_one_axis_out(recs, alpha=0.10)
        suite_ok = True
        deltas = []
        for sum_key, var_name, metric_key in METRIC_MAP:
            got = round(float(loao["variants"][var_name][metric_key]["mean"]), 4)
            exp = float(expected[sum_key])
            diff = abs(got - exp)
            deltas.append(f"{sum_key.replace('_mean', '')}={got:.4f} (Δ={diff:.4f})")
            if diff > 1e-4:
                suite_ok = False
                errors.append(f"{label} [{sum_key}]: got={got:.4f} expected={exp:.4f} (Δ={diff:.4f})")
        status = "PASS" if suite_ok else "FAIL"
        checked += 1
        print(f"  [{status}] {label:36s} | n={len(recs):3d} | {', '.join(deltas[:3])}")
    print()
    return checked, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Recompute leave-one-axis-out metrics for all 10 summary suites.",
    )
    args = parser.parse_args()

    total_cache_rows, model_rows, cache_errs = _audit_caches()
    total_man_rows, man_errs = _audit_manifests()
    checked, metric_errs = _verify_metrics(full=args.full)

    all_errors = cache_errs + man_errs + metric_errs
    if all_errors:
        print(f"VERIFICATION FAILED ({len(all_errors)} error(s)):")
        for err in all_errors:
            print(f"  - {err}")
        return 1

    print(
        f"VERIFICATION PASSED | model_rows={model_rows} | total_cache_rows={total_cache_rows} "
        f"| manifest_rows={total_man_rows} | suites_recomputed={checked} | errors=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
