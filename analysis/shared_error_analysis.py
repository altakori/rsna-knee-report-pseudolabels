"""Shared-error analysis of six GT-blind LLM report labelers on the 58 image-adjudicated studies.

Reads the existing sealed cell-level comparison CSVs (prediction vs. common GT) and writes
aggregate-only statistics. No StudyInstanceUID, report text or per-case row is written.

Usage (from the paper folder):
    py -3.11 -I analysis/shared_error_analysis.py <reports_root> analysis/shared_error_summary.json
where <reports_root> is
    ../artifacts/reports/2026-08-28_58cases_3model_comparison
"""
import csv
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

LABELERS = {
    "Commercial LLM": "02_full_corrected_evidence/commercial_llm_vs_common_gt_cells.csv",
    "GPT-OSS-120B": "02_full_corrected_evidence/gptoss_vs_common_gt_cells.csv",
    "Qwen3.8-27B (NVFP4)": "02_full_corrected_evidence/qwen_nvfp4_vs_common_gt_cells.csv",
    "Qwen3.8-27B (low, repeat)": "11_qwen_low_repeat_rsna58_addendum/qwen_low_repeat_vs_common_gt_cells.csv",
    "Agent harness (Sol->Luna)": "07_hermes_actual_harness_addendum/hermes_actual_harness_vs_common_gt_cells.csv",
    "Luna only": "06_hermes_sol_luna_addendum/hermes_luna_only_vs_common_gt_cells.csv",
}
TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]


def main(root: Path, out: Path) -> None:
    pred, gt, hashes = {}, {}, {}
    for name, rel in LABELERS.items():
        path = root / rel
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                key = (row["StudyInstanceUID"], row["label"])
                pred.setdefault(key, {})[name] = int(row["prediction"])
                g = int(row["ground_truth"])
                if gt.setdefault(key, g) != g:
                    raise SystemExit("ground truth mismatch between files")
    keys = [k for k in pred if len(pred[k]) == len(LABELERS)]
    if len(keys) != 58 * 12:
        raise SystemExit(f"expected 696 complete cells, got {len(keys)}")

    n = len(keys)
    names = list(LABELERS)
    per_labeler_acc = {m: sum(pred[k][m] == gt[k] for k in keys) / n for m in names}
    per_labeler_err = {m: sum(pred[k][m] != gt[k] for k in keys) for m in names}
    all_wrong = [k for k in keys if all(v != gt[k] for v in pred[k].values())]
    any_wrong = [k for k in keys if any(v != gt[k] for v in pred[k].values())]
    unanimous = [k for k in keys if len(set(pred[k].values())) == 1]
    majority_acc = sum((2 * sum(pred[k].values()) > len(names)) == bool(gt[k]) for k in keys) / n
    oracle_acc = sum(any(v == gt[k] for v in pred[k].values()) for k in keys) / n
    pair_agree = {f"{a} | {b}": sum(pred[k][a] == pred[k][b] for k in keys) / n
                  for a, b in itertools.combinations(names, 2)}

    per_target = defaultdict(lambda: {"n": 0, "positives": 0, "all_wrong": 0,
                                      "all_wrong_false_negative": 0, "all_wrong_false_positive": 0,
                                      "labelers_disagree": 0})
    for k in keys:
        t = per_target[k[1]]
        t["n"] += 1
        t["positives"] += gt[k]
        if len(set(pred[k].values())) > 1:
            t["labelers_disagree"] += 1
        if k in set(all_wrong):
            t["all_wrong"] += 1
            t["all_wrong_false_negative" if gt[k] == 1 else "all_wrong_false_positive"] += 1

    summary = {
        "scope": "58 studies x 12 targets; report-derived forced-binary predictions vs common image-adjudicated GT; aggregate only",
        "input_sha256": hashes,
        "cells": n,
        "per_labeler_accuracy": per_labeler_acc,
        "per_labeler_error_cells": per_labeler_err,
        "unanimous_prediction_cells": len(unanimous),
        "cells_wrong_by_any_labeler": len(any_wrong),
        "cells_wrong_by_all_labelers": len(all_wrong),
        "shared_error_fraction_of_mean_labeler_errors": len(all_wrong) / (sum(per_labeler_err.values()) / len(names)),
        "majority_vote_accuracy": majority_acc,
        "oracle_any_labeler_correct_accuracy": oracle_acc,
        "pairwise_agreement": {"min": min(pair_agree.values()), "mean": sum(pair_agree.values()) / len(pair_agree),
                               "max": max(pair_agree.values())},
        "per_target": {t: per_target[t] for t in TARGETS},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_target", "input_sha256")}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
