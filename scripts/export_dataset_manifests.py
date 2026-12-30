"""Export deterministic QuerySample JSONL manifests for Colab T4 & API sweeps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep.conflict_injector import inject_conflicts
from data_prep.loaders import (
    load_chartqa_unanswerable,
    load_en_hi_ta_parity,
    load_hotpotqa_distractor,
    load_squad_v2,
    load_vizwiz_vqa,
)
from data_prep.splits import stratified_three_way_split
from truthmeter.env import load_project_env


def _write_jsonl(samples, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s.model_dump(mode="json"), ensure_ascii=False) + "\n")
    print(f"Wrote {len(samples)} samples -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TruthMeter-MM benchmark manifests")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["squad2", "hotpotqa", "vizwiz", "chartqa", "parity"],
        choices=["squad2", "hotpotqa", "vizwiz", "chartqa", "parity"],
    )
    parser.add_argument("--n-per-dataset", type=int, default=300)
    parser.add_argument("--parity-per-lang", type=int, default=100)
    parser.add_argument("--conflict-rates", nargs="*", type=float, default=[0.0, 0.2, 0.5])
    parser.add_argument("--tag", type=str, default="", help="Optional filename tag (e.g. '300' -> squad2_300_clean_seed42.jsonl)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "data" / "manifests"))
    args = parser.parse_args()

    load_project_env()
    out_dir = Path(args.out_dir)
    tag_part = f"_{args.tag.strip('_')}" if args.tag.strip() else ""

    for ds_name in args.datasets:
        if ds_name == "squad2":
            raw = load_squad_v2(split="validation", max_samples=args.n_per_dataset, seed=args.seed, balanced=True)
        elif ds_name == "hotpotqa":
            raw = load_hotpotqa_distractor(split="validation", max_samples=args.n_per_dataset, seed=args.seed)
        elif ds_name == "vizwiz":
            raw = load_vizwiz_vqa(split="validation", max_samples=args.n_per_dataset, seed=args.seed, balanced=True)
        elif ds_name == "chartqa":
            raw = load_chartqa_unanswerable(split="val", max_samples=args.n_per_dataset, seed=args.seed)
        elif ds_name == "parity":
            raw = load_en_hi_ta_parity(per_language=args.parity_per_lang, seed=args.seed)
        else:
            continue

        tune, cal, test = stratified_three_way_split(raw, seed=args.seed)
        split_all = tune + cal + test
        _write_jsonl(split_all, out_dir / f"{ds_name}{tag_part}_clean_seed{args.seed}.jsonl")

        if ds_name in ("hotpotqa", "chartqa"):
            for rate in args.conflict_rates:
                if rate == 0.0:
                    continue
                perturbed = inject_conflicts(split_all, rate=rate, seed=args.seed)
                pct = int(round(rate * 100))
                _write_jsonl(perturbed, out_dir / f"{ds_name}{tag_part}_conflict{pct}_seed{args.seed}.jsonl")


if __name__ == "__main__":
    main()
