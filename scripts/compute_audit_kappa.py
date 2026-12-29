"""Compute exact agreement and Cohen's kappa from a completed human_audit_150.csv."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.grading import cohens_kappa


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Cohen's kappa for human grading audit")
    parser.add_argument(
        "--csv",
        type=str,
        default=str(ROOT / "outputs" / "paper" / "final_report" / "human_audit_150.csv"),
    )
    args = parser.parse_args()

    auto_labels: list[int] = []
    human_labels: list[int] = []
    with Path(args.csv).open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            hv = (row.get("human_grade") or "").strip()
            if hv == "":
                continue
            auto_labels.append(int(row["auto_grade"]))
            human_labels.append(int(hv))

    if not human_labels:
        print("No filled human_grade entries found yet. Fill 0/1 in the human_grade column first.")
        return

    agree = sum(a == h for a, h in zip(auto_labels, human_labels)) / float(len(human_labels))
    kappa = cohens_kappa(auto_labels, human_labels)
    print(f"n_audited={len(human_labels)} | agreement={agree:.4f} | cohens_kappa={kappa:.4f}")


if __name__ == "__main__":
    main()
