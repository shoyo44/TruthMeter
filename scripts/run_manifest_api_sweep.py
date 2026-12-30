"""Manifest-backed cached API sweep runner with batch_stage1 and clean-cache reuse."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep.splits import assert_disjoint_splits, stratified_three_way_split
from inference.gemini_client import GeminiClient
from inference.openai_compat_client import OpenAICompatClient
from inference.vlm_conflict_probe import VLMConflictProbe
from scoring.nli import DeBERTaNLIScorer
from truthmeter.cache import RecordCache, make_cache_key
from truthmeter.env import load_project_env
from truthmeter.pipeline import collect_and_cache_records
from truthmeter.schemas import GenerationRecord, QuerySample


def _load_manifest(path: Path) -> list[QuerySample]:
    samples: list[QuerySample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            samples.append(QuerySample.model_validate(json.loads(raw)))
    return samples


def _subsample_per_group(
    samples: list[QuerySample],
    max_per_group: int,
    seed: int,
) -> list[QuerySample]:
    """Deterministically select up to ``max_per_group`` balanced items per group."""
    by_group: dict[str, list[QuerySample]] = defaultdict(list)
    for s in samples:
        by_group[s.group].append(s)

    rng = np.random.default_rng(seed)
    out: list[QuerySample] = []
    for g in sorted(by_group.keys()):
        items = by_group[g]
        if len(items) <= max_per_group:
            out.extend(items)
            continue
        ans = [s for s in items if not s.is_unanswerable]
        unans = [s for s in items if s.is_unanswerable]
        n_unans = min(len(unans), max_per_group // 2)
        n_ans = min(len(ans), max_per_group - n_unans)
        if n_ans + n_unans < max_per_group:
            n_unans = min(len(unans), max_per_group - n_ans)
        picked: list[QuerySample] = []
        if n_ans > 0:
            picked.extend(ans[int(i)] for i in rng.choice(len(ans), size=n_ans, replace=False))
        if n_unans > 0:
            picked.extend(unans[int(i)] for i in rng.choice(len(unans), size=n_unans, replace=False))
        out.extend(picked)
    return out


def _seed_from_clean_cache(
    samples: list[QuerySample],
    model_name: str,
    clean_cache_path: Path,
    target_cache: RecordCache,
) -> int:
    """Copy clean records into ``target_cache`` for unperturbed items to skip API calls."""
    if not clean_cache_path.exists():
        return 0
    clean_by_qid: dict[str, dict] = {}
    with clean_cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            clean_by_qid[str(obj["query_id"])] = obj

    reused = 0
    for s in samples:
        if s.metadata.get("conflict_injected"):
            continue
        src = clean_by_qid.get(s.query_id)
        if src is None:
            continue
        split = s.split or src.get("split") or "test"
        s_seed = s.seed if s.seed is not None else int(src.get("seed", 42))
        key = make_cache_key(s.dataset, split, model_name, s.query_id, s_seed, s.perturbation)
        if target_cache.contains(key):
            continue
        cloned = dict(src)
        cloned["cache_key"] = key
        cloned["split"] = split
        cloned["seed"] = s_seed
        cloned["perturbation"] = s.perturbation
        meta = dict(cloned.get("metadata") or {})
        meta["conflict_injected"] = False
        cloned["metadata"] = meta
        rec = GenerationRecord.model_validate(cloned)
        target_cache.put(key, rec)
        reused += 1
    return reused


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cached API sweep over a TruthMeter-MM manifest")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--model", choices=["gemini_35_flash_lite", "groq_gpt_oss_120b"], default="gemini_35_flash_lite")
    parser.add_argument("--cache-out", type=str, required=True)
    parser.add_argument("--max-per-group", type=int, default=None)
    parser.add_argument("--m", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nli-model", type=str, default="cross-encoder/nli-deberta-v3-small")
    parser.add_argument("--min-interval", type=float, default=1.8)
    parser.add_argument("--no-batch-stage1", action="store_true")
    parser.add_argument("--reuse-clean-cache", type=str, default=None)
    parser.add_argument("--use-vlm-conflict", action="store_true")
    args = parser.parse_args()

    load_project_env()
    samples = _load_manifest(Path(args.manifest))
    if args.max_per_group is not None:
        samples = _subsample_per_group(samples, max_per_group=args.max_per_group, seed=args.seed)
        tune, cal, test = stratified_three_way_split(
            samples, tune_frac=0.20, cal_frac=0.40, test_frac=0.40, seed=args.seed
        )
        assert_disjoint_splits(tune, cal, test)
        samples = tune + cal + test
    else:
        # Respect pre-assigned disjoint splits if present
        if any(s.split is None for s in samples):
            tune, cal, test = stratified_three_way_split(samples, seed=args.seed)
            assert_disjoint_splits(tune, cal, test)
            samples = tune + cal + test

    group_counts: dict[str, int] = defaultdict(int)
    for s in samples:
        group_counts[s.group] += 1
    print(
        f"Prepared {len(samples)} samples from {args.manifest} | groups={dict(sorted(group_counts.items()))} "
        f"| batch_stage1={not args.no_batch_stage1}",
        flush=True,
    )

    cache_path = Path(args.cache_out)
    cache = RecordCache(cache_path)
    if args.reuse_clean_cache:
        reused = _seed_from_clean_cache(samples, args.model, Path(args.reuse_clean_cache), cache)
        print(f"Reused {reused} clean unperturbed records from {args.reuse_clean_cache}", flush=True)

    if args.model == "gemini_35_flash_lite":
        client = GeminiClient(
            model_id="gemini-3.5-flash-lite",
            api_key_env="GEMINI_API_KEY",
            min_interval_sec=args.min_interval,
            max_retries=5,
            base_backoff_sec=4.0,
        )
    else:
        client = OpenAICompatClient(
            model_id="openai/gpt-oss-120b",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            reasoning_effort="low",
            min_interval_sec=max(2.1, args.min_interval),
            max_retries=5,
            base_backoff_sec=3.0,
        )

    vlm_probe = VLMConflictProbe(client) if args.use_vlm_conflict else None
    nli_scorer = DeBERTaNLIScorer(model_name=args.nli_model, device="cpu", batch_size=16)

    try:
        recs, hits, misses = collect_and_cache_records(
            samples=samples,
            model_name=args.model,
            client=client,
            nli_scorer=nli_scorer,
            cache=cache,
            m=args.m,
            vlm_conflict_probe=vlm_probe,
            seed=args.seed,
            progress_every=5,
            batch_stage1=not args.no_batch_stage1,
        )
    except Exception as exc:
        msg = str(exc)
        is_quota = any(
            tok in msg.upper()
            for tok in ("429", "RESOURCE_EXHAUSTED", "QUOTA", "RATE_LIMIT", "RATE LIMIT")
        )
        pq_path = cache_path.with_suffix(".parquet")
        if len(cache) > 0:
            cache.export_parquet(pq_path)
        if is_quota:
            print(
                f"QUOTA_PAUSED | cached={len(cache)}/{len(samples)} | jsonl={cache_path} | "
                f"parquet={pq_path} | err={msg[:200]}",
                flush=True,
            )
            return
        raise
    pq_path = cache_path.with_suffix(".parquet")
    cache.export_parquet(pq_path)
    print(
        f"Done! total={len(recs)} hits={hits} misses={misses} | jsonl={cache_path} | parquet={pq_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
