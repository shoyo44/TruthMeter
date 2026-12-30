"""Merge Colab T4 GPU DeBERTa-v3-NLI baseline scores into local data/cache/*.jsonl.

Reads ``data/cache/nli_baselines_gpu.jsonl`` (produced by
``notebooks/colab_t4_nli_baselines.ipynb``) and injects exact:
  - ``selfcheckgpt_nli_risk``
  - ``kle_nli_risk``
  - ``graph_degree_nli_risk``
into each matching ``GenerationRecord.metadata`` without altering any other field.

Usage:
    python scripts/merge_gpu_nli_baselines.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"


def merge_gpu_nli_scores(scores_path: Path, cache_dir: Path) -> dict[str, int]:
    if not scores_path.exists():
        raise FileNotFoundError(f"Missing GPU NLI scores file: {scores_path}")

    by_file_qid: dict[tuple[str, str], dict[str, float]] = {}
    with scores_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            key = (str(obj["file"]), str(obj["query_id"]))
            by_file_qid[key] = {
                "selfcheckgpt_nli_risk": float(obj["selfcheckgpt_nli_risk"]),
                "kle_nli_risk": float(obj["kle_nli_risk"]),
                "graph_degree_nli_risk": float(obj["graph_degree_nli_risk"]),
            }

    merged_counts: dict[str, int] = {}
    for p in sorted(cache_dir.glob("*.jsonl")):
        if p.name in ("sarvam_translations.jsonl", scores_path.name):
            continue
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        updated_lines: list[str] = []
        n_merged = 0
        for raw in lines:
            obj = json.loads(raw)
            qid = str(obj.get("query_id", ""))
            hit = by_file_qid.get((p.name, qid))
            if hit is not None:
                meta = dict(obj.get("metadata") or {})
                meta.update(hit)
                obj["metadata"] = meta
                n_merged += 1
            updated_lines.append(json.dumps(obj, ensure_ascii=False))
        if n_merged > 0:
            tmp = p.with_suffix(".jsonl.tmp")
            tmp.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
            tmp.replace(p)
            merged_counts[p.name] = n_merged
    return merged_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores",
        type=str,
        default=str(CACHE_DIR / "nli_baselines_gpu.jsonl"),
    )
    parser.add_argument("--cache-dir", type=str, default=str(CACHE_DIR))
    args = parser.parse_args()

    merged = merge_gpu_nli_scores(Path(args.scores), Path(args.cache_dir))
    total = sum(merged.values())
    for fname, cnt in sorted(merged.items()):
        print(f"  merged {cnt:4d} rows -> {fname}")
    print(f"DONE | files_updated={len(merged)} | total_rows_merged={total}")


if __name__ == "__main__":
    main()
