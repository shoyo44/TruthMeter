"""Phase 2 50-sample end-to-end smoke test (SQuAD 2.0/Groq + VizWiz/Gemini)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep.loaders import load_squad_v2, load_vizwiz_vqa
from data_prep.splits import assert_disjoint_splits, stratified_three_way_split
from inference.gemini_client import GeminiClient
from inference.openai_compat_client import OpenAICompatClient
from inference.vlm_conflict_probe import VLMConflictProbe
from scoring.nli import DeBERTaNLIScorer
from truthmeter.cache import RecordCache
from truthmeter.env import load_project_env
from truthmeter.pipeline import collect_and_cache_records, evaluate_split_records


def _run_suite(
    name: str,
    samples,
    model_name: str,
    client,
    nli_scorer: DeBERTaNLIScorer,
    cache_path: Path,
    seed: int,
    m: int,
    vlm_probe=None,
    regrade_cached: bool = False,
) -> dict:
    tune, cal, test = stratified_three_way_split(
        samples, tune_frac=0.20, cal_frac=0.40, test_frac=0.40, seed=seed
    )
    assert_disjoint_splits(tune, cal, test)

    cache = RecordCache(cache_path)
    tune_recs, th, tm = collect_and_cache_records(
        tune, model_name, client, nli_scorer, cache, m=m, vlm_conflict_probe=vlm_probe, seed=seed, regrade_cached=regrade_cached
    )
    cal_recs, ch, cm = collect_and_cache_records(
        cal, model_name, client, nli_scorer, cache, m=m, vlm_conflict_probe=vlm_probe, seed=seed, regrade_cached=regrade_cached
    )
    test_recs, eh, em = collect_and_cache_records(
        test, model_name, client, nli_scorer, cache, m=m, vlm_conflict_probe=vlm_probe, seed=seed, regrade_cached=regrade_cached
    )
    parquet_path = cache_path.with_suffix(".parquet")
    cache.export_parquet(parquet_path)

    metrics = evaluate_split_records(tune_recs, cal_recs, test_recs)
    return {
        "suite": name,
        "model": model_name,
        "n_samples": len(samples),
        "cache_jsonl": str(cache_path),
        "cache_parquet": str(parquet_path),
        "cache_hits": th + ch + eh,
        "cache_misses": tm + cm + em,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TruthMeter-MM Phase 2 smoke test")
    parser.add_argument("--n-squad", type=int, default=25)
    parser.add_argument("--n-vizwiz", type=int, default=25)
    parser.add_argument("--m", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nli-model", type=str, default="cross-encoder/nli-deberta-v3-small")
    parser.add_argument(
        "--dataset",
        choices=["all", "squad", "vizwiz", "squad_gemini", "all_gemini"],
        default="all",
    )
    parser.add_argument("--regrade-cached", action="store_true")
    args = parser.parse_args()

    load_project_env()
    nli_scorer = DeBERTaNLIScorer(model_name=args.nli_model, device="cpu", batch_size=16)

    out_dir = ROOT / "outputs" / "smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "smoke_summary.json"
    existing_suites: dict = {}
    if summary_path.exists():
        try:
            existing_suites = json.loads(summary_path.read_text(encoding="utf-8")).get("suites", {})
        except Exception:
            existing_suites = {}

    summary: dict = {
        "seed": args.seed,
        "m": args.m,
        "nli_model": args.nli_model,
        "suites": dict(existing_suites) if args.dataset not in ("all", "all_gemini") else {},
    }

    if args.dataset in ("all", "squad"):
        print(f"Loading SQuAD 2.0 (n={args.n_squad})...", flush=True)
        sq_samples = load_squad_v2(split="validation", max_samples=args.n_squad, seed=args.seed, balanced=True)
        groq_client = OpenAICompatClient(
            model_id="openai/gpt-oss-120b",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            reasoning_effort="low",
            min_interval_sec=2.1,
            max_retries=5,
            base_backoff_sec=3.0,
        )
        summary["suites"]["squad2_groq"] = _run_suite(
            "squad2_groq",
            sq_samples,
            "groq_gpt_oss_120b",
            groq_client,
            nli_scorer,
            cache_dir / "smoke_squad2_groq.jsonl",
            seed=args.seed,
            m=args.m,
            vlm_probe=None,
            regrade_cached=args.regrade_cached,
        )

    if args.dataset in ("squad_gemini", "all_gemini"):
        print(f"Loading SQuAD 2.0 for Gemini (n={args.n_squad})...", flush=True)
        sq_samples = load_squad_v2(split="validation", max_samples=args.n_squad, seed=args.seed, balanced=True)
        gemini_text_client = GeminiClient(
            model_id="gemini-3.5-flash-lite",
            api_key_env="GEMINI_API_KEY",
            min_interval_sec=2.0,
            max_retries=5,
            base_backoff_sec=4.0,
        )
        summary["suites"]["squad2_gemini"] = _run_suite(
            "squad2_gemini",
            sq_samples,
            "gemini_35_flash_lite",
            gemini_text_client,
            nli_scorer,
            cache_dir / "smoke_squad2_gemini.jsonl",
            seed=args.seed,
            m=args.m,
            vlm_probe=None,
            regrade_cached=args.regrade_cached,
        )

    if args.dataset in ("all", "vizwiz", "all_gemini"):
        print(f"Loading VizWiz-VQA (n={args.n_vizwiz})...", flush=True)
        vw_samples = load_vizwiz_vqa(
            split="validation",
            max_samples=args.n_vizwiz,
            seed=args.seed,
            balanced=True,
            image_cache_dir=ROOT / "data" / "raw" / "vizwiz" / "images",
        )
        gemini_client = GeminiClient(
            model_id="gemini-3.5-flash-lite",
            api_key_env="GEMINI_API_KEY",
            min_interval_sec=3.0,
            max_retries=5,
            base_backoff_sec=4.0,
        )
        vlm_probe = VLMConflictProbe(gemini_client)
        summary["suites"]["vizwiz_gemini"] = _run_suite(
            "vizwiz_gemini",
            vw_samples,
            "gemini_35_flash_lite",
            gemini_client,
            nli_scorer,
            cache_dir / "smoke_vizwiz_gemini.jsonl",
            seed=args.seed,
            m=args.m,
            vlm_probe=vlm_probe,
            regrade_cached=args.regrade_cached,
        )

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved smoke test summary to {summary_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
