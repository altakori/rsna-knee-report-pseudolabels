"""Harness comparison on GT58: same base model, different wrappers.

Reads the existing sealed cell-level comparison CSVs (prediction vs. common GT) and writes
aggregate-only statistics. No StudyInstanceUID, report text or per-case row is written.

Configurations (all GT-blind, same 58 blind inputs):
  Luna only            - GPT-5.6-Luna as sole classifier, one session per study
  Luna + Sol verify    - Luna draft, then an independent Sol full-report verification per study
  Sol-orchestrated     - Sol parent dispatches one Luna child per study and may revise (4 cells changed)
  Qwen (NVFP4) / Qwen (low effort, repeat) - two configurations of the same open-weight model

Usage (from the paper folder):
    py -3.11 -I analysis/harness_comparison.py <reports_root> analysis/harness_comparison.json
where <reports_root> is ../artifacts/reports/2026-08-28_58cases_3model_comparison
"""
import csv
import hashlib
import itertools
import json
import sys
from math import comb
from pathlib import Path

ARMS = {
    "Luna only": "06_hermes_sol_luna_addendum/hermes_luna_only_vs_common_gt_cells.csv",
    "Luna + Sol verify": "06_hermes_sol_luna_addendum/hermes_sol_luna_vs_common_gt_cells.csv",
    "Sol-orchestrated": "07_hermes_actual_harness_addendum/hermes_actual_harness_vs_common_gt_cells.csv",
    "Qwen (NVFP4)": "02_full_corrected_evidence/qwen_nvfp4_vs_common_gt_cells.csv",
    "Qwen (low effort, repeat)": "11_qwen_low_repeat_rsna58_addendum/qwen_low_repeat_vs_common_gt_cells.csv",
}
# the six labelers of the shared-error analysis (Luna + Sol verify is not one of them)
SIX = {
    "Commercial LLM": "02_full_corrected_evidence/commercial_llm_vs_common_gt_cells.csv",
    "GPT-OSS-120B": "02_full_corrected_evidence/gptoss_vs_common_gt_cells.csv",
    "Qwen (NVFP4)": ARMS["Qwen (NVFP4)"],
    "Qwen (low effort, repeat)": ARMS["Qwen (low effort, repeat)"],
    "Sol-orchestrated": ARMS["Sol-orchestrated"],
    "Luna only": ARMS["Luna only"],
}
PAIRS = [("Luna + Sol verify", "Luna only"), ("Sol-orchestrated", "Luna only"),
         ("Sol-orchestrated", "Luna + Sol verify"), ("Qwen (low effort, repeat)", "Qwen (NVFP4)")]


def load(root, files):
    pred, gt, hashes = {}, {}, {}
    for name, rel in files.items():
        path = root / rel
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                key = (row["StudyInstanceUID"], row["label"])
                pred.setdefault(key, {})[name] = int(row["prediction"])
                g = int(row["ground_truth"])
                if gt.setdefault(key, g) != g:
                    raise SystemExit("ground truth mismatch between files")
    keys = [k for k in pred if len(pred[k]) == len(files)]
    if len(keys) != 58 * 12:
        raise SystemExit(f"expected 696 complete cells, got {len(keys)}")
    return pred, gt, keys, hashes


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main(root: Path, out: Path) -> None:
    pred, gt, keys, hashes = load(root, ARMS)
    n = len(keys)
    arms = {}
    for m in ARMS:
        tp = sum(pred[k][m] == 1 and gt[k] == 1 for k in keys)
        tn = sum(pred[k][m] == 0 and gt[k] == 0 for k in keys)
        arms[m] = {"accuracy": (tp + tn) / n, "error_cells": n - tp - tn,
                   "positive_calls": sum(pred[k][m] for k in keys)}
    pairs = []
    for a, b in PAIRS:
        only_a = sum(pred[k][a] == gt[k] and pred[k][b] != gt[k] for k in keys)
        only_b = sum(pred[k][a] != gt[k] and pred[k][b] == gt[k] for k in keys)
        pairs.append({"a": a, "b": b, "cells_predictions_differ": sum(pred[k][a] != pred[k][b] for k in keys),
                      "only_a_correct": only_a, "only_b_correct": only_b,
                      "exact_mcnemar_p": exact_mcnemar(only_a, only_b)})

    # how the extra Sol-verify arm does on the 92 cells that all six original labelers got wrong
    p6, gt6, keys6, _ = load(root, SIX)
    shared = {k for k in keys6 if all(v != gt6[k] for v in p6[k].values())}
    verify_right_on_shared = sum(pred[k]["Luna + Sol verify"] == gt[k] for k in shared)

    luna_trio = ["Luna only", "Luna + Sol verify", "Sol-orchestrated"]
    summary = {
        "scope": "58 studies x 12 targets; forced-binary report-derived predictions vs common image-adjudicated GT; aggregate only",
        "input_sha256": hashes,
        "cells": n,
        "arms": arms,
        "pairs": pairs,
        "luna_trio_cells_any_disagreement": sum(len({pred[k][m] for m in luna_trio}) > 1 for k in keys),
        "luna_trio_cells_all_wrong": sum(all(pred[k][m] != gt[k] for m in luna_trio) for k in keys),
        "shared_error_cells_of_six": len(shared),
        "luna_sol_verify_correct_on_shared_error_cells": verify_right_on_shared,
        "recorded_elsewhere": {
            "sol_orchestrated_parent_changed_cells": 4,
            "source": "07_hermes_actual_harness_addendum/hermes_actual_harness_attestation.json total_changed_cells",
        },
    }
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "input_sha256"}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
