#!/usr/bin/env python3
"""Evaluate 3-arm DeepSeek prompt ablation against GT58 (aggregate-only output).

Reads:
  --train-csv path to RSNA train CSV (ground truth only; Report column ignored)
  --pred-dir  directory with baseline_qwen_predictions.csv, strict_effusion_predictions.csv, graded_3level_predictions.csv
  --output    aggregate-only JSON (zero StudyInstanceUIDs, zero report text)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from math import comb
from pathlib import Path

LABELS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]


def roc_auc(y_true: list[int], y_score: list[float]) -> float:
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n))


def eval_binary(gt: dict[tuple[str, str], int], pred: dict[tuple[str, str], int], uids: list[str]) -> dict:
    keys = [(u, t) for u in uids for t in LABELS]
    n = len(keys)
    acc = sum(pred[k] == gt[k] for k in keys) / n
    errs = sum(pred[k] != gt[k] for k in keys)
    per = {}
    sens_l, spec_l, f1_l, auc_l = [], [], [], []
    for t in LABELS:
        kt = [(u, t) for u in uids]
        tp = sum(pred[k] == 1 and gt[k] == 1 for k in kt)
        tn = sum(pred[k] == 0 and gt[k] == 0 for k in kt)
        fp = sum(pred[k] == 1 and gt[k] == 0 for k in kt)
        fn = sum(pred[k] == 0 and gt[k] == 1 for k in kt)
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        ba = roc_auc([gt[k] for k in kt], [float(pred[k]) for k in kt])
        per[t] = {
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": (tp + tn) / len(kt),
            "sensitivity": sens, "specificity": spec, "f1": f1, "binary_auc": ba,
        }
        sens_l.append(sens)
        spec_l.append(spec)
        f1_l.append(f1)
        auc_l.append(ba)
    return {
        "cells": n,
        "cell_accuracy": acc,
        "error_cells": errs,
        "macro_sensitivity": sum(sens_l) / len(LABELS),
        "macro_specificity": sum(spec_l) / len(LABELS),
        "macro_f1": sum(f1_l) / len(LABELS),
        "binary_macro_auc": sum(auc_l) / len(LABELS),
        "per_target": per,
    }


def load_preds(path: Path) -> tuple[dict[tuple[str, str], int], str]:
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            u = row["StudyInstanceUID"].strip()
            for t in LABELS:
                out[(u, t)] = int(row[t])
    return out, h


def ordinal_bootstrap_from_counts(
    summary: dict,
    targets: tuple[str, ...] = ("Effusion", "MCL"),
    n_boot: int = 2000,
    seed: int = 20261125,
) -> dict:
    """Reproducible study-level bootstrap CIs (percentile) for ordinal {0,1,2} AUC and delta vs graded>=1.

    Reconstructs the exact 58 (gt, level) pairs per target from the aggregate confusion matrices
    of graded_3level_ge1 and graded_3level_ge2 (zero StudyInstanceUIDs required).
    """
    rng = random.Random(seed)
    ge1 = summary["arms"]["graded_3level_ge1"]["per_target"]
    ge2 = summary["arms"]["graded_3level_ge2"]["per_target"]
    out = {"method": "percentile_study_bootstrap", "n_draws": n_boot, "seed": seed, "targets": {}}
    for t in targets:
        c1, c2 = ge1[t], ge2[t]
        pairs: list[tuple[int, int]] = (
            [(1, 2)] * c2["tp"]
            + [(1, 1)] * (c1["tp"] - c2["tp"])
            + [(1, 0)] * c1["fn"]
            + [(0, 2)] * c2["fp"]
            + [(0, 1)] * (c1["fp"] - c2["fp"])
            + [(0, 0)] * c1["tn"]
        )
        n = len(pairs)
        ord_aucs: list[float] = []
        deltas_vs_ge1: list[float] = []
        for _ in range(n_boot):
            sample = [pairs[rng.randrange(n)] for _ in range(n)]
            ys = [p[0] for p in sample]
            ao = roc_auc(ys, [float(p[1]) for p in sample])
            a1 = roc_auc(ys, [float(p[1] >= 1) for p in sample])
            if not math.isnan(ao) and not math.isnan(a1):
                ord_aucs.append(ao)
                deltas_vs_ge1.append(ao - a1)
        ord_aucs.sort()
        deltas_vs_ge1.sort()

        def pct(arr: list[float], q: float) -> float:
            pos = q * (len(arr) - 1)
            lo = int(math.floor(pos))
            hi = min(len(arr) - 1, lo + 1)
            return arr[lo] + (pos - lo) * (arr[hi] - arr[lo])

        out["targets"][t] = {
            "n_valid_draws": len(ord_aucs),
            "ordinal_auc_ci95": [pct(ord_aucs, 0.025), pct(ord_aucs, 0.975)],
            "delta_vs_ge1_ci95": [pct(deltas_vs_ge1, 0.025), pct(deltas_vs_ge1, 0.975)],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", type=Path, required=False)
    ap.add_argument("--pred-dir", type=Path, required=False)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--add-bootstrap-to-summary",
        type=Path,
        default=None,
        help="Recompute 2,000-draw ordinal bootstrap CIs directly from an existing aggregate summary JSON.",
    )
    args = ap.parse_args()

    if args.add_bootstrap_to_summary is not None:
        summary = json.loads(args.add_bootstrap_to_summary.read_text(encoding="utf-8"))
        summary["ordinal_bootstrap_2000"] = ordinal_bootstrap_from_counts(summary)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary["ordinal_bootstrap_2000"], indent=2))
        return

    if args.train_csv is None or args.pred_dir is None:
        ap.error("--train-csv and --pred-dir are required unless --add-bootstrap-to-summary is given")

    gt: dict[tuple[str, str], int] = {}
    uids: list[str] = []
    with args.train_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if all(row[t] in {"0", "1"} for t in LABELS):
                u = row["StudyInstanceUID"].strip()
                uids.append(u)
                for t in LABELS:
                    gt[(u, t)] = int(row[t])
    if len(uids) != 58:
        raise SystemExit(f"expected 58 GT studies, got {len(uids)}")

    base, h_base = load_preds(args.pred_dir / "baseline_qwen_predictions.csv")
    strict, h_strict = load_preds(args.pred_dir / "strict_effusion_predictions.csv")
    graded, h_graded = load_preds(args.pred_dir / "graded_3level_predictions.csv")

    graded_ge1 = {k: int(v >= 1) for k, v in graded.items()}
    graded_ge2 = {k: int(v >= 2) for k, v in graded.items()}

    # Continuous ordinal AUC on {0, 1, 2}
    graded_auc_per = {
        t: roc_auc([gt[(u, t)] for u in uids], [float(graded[(u, t)]) for u in uids])
        for t in LABELS
    }
    graded_level_counts = {
        t: {str(lv): sum(graded[(u, t)] == lv for u in uids) for lv in (0, 1, 2)}
        for t in LABELS
    }
    eff_level_by_gt = {
        f"gt_{g}": {str(lv): sum(graded[(u, "Effusion")] == lv and gt[(u, "Effusion")] == g for u in uids) for lv in (0, 1, 2)}
        for g in (0, 1)
    }

    def pair_mcnemar(a: dict[tuple[str, str], int], b: dict[tuple[str, str], int], subset: list[tuple[str, str]]) -> dict:
        only_a = sum(a[k] == gt[k] and b[k] != gt[k] for k in subset)
        only_b = sum(a[k] != gt[k] and b[k] == gt[k] for k in subset)
        return {
            "cells": len(subset),
            "differ": sum(a[k] != b[k] for k in subset),
            "only_a_correct": only_a,
            "only_b_correct": only_b,
            "exact_mcnemar_p": exact_mcnemar(only_a, only_b),
        }

    all_keys = [(u, t) for u in uids for t in LABELS]
    eff_keys = [(u, "Effusion") for u in uids]

    summary = {
        "scope": "Aggregate-only evaluation of 3-arm DeepSeek-V4.1-Flash-1017 prompt ablation on GT58 (zero UIDs, zero report text).",
        "prediction_sha256": {
            "baseline_qwen": h_base,
            "strict_effusion": h_strict,
            "graded_3level": h_graded,
        },
        "arms": {
            "baseline_qwen": eval_binary(gt, base, uids),
            "strict_effusion": eval_binary(gt, strict, uids),
            "graded_3level_ge1": eval_binary(gt, graded_ge1, uids),
            "graded_3level_ge2": eval_binary(gt, graded_ge2, uids),
        },
        "graded_3level_ordinal": {
            "macro_auc": sum(graded_auc_per.values()) / len(LABELS),
            "per_target_auc": graded_auc_per,
            "level_counts": graded_level_counts,
            "effusion_levels_by_gt": eff_level_by_gt,
        },
        "paired_mcnemar": {
            "strict_vs_baseline_all_696": pair_mcnemar(strict, base, all_keys),
            "strict_vs_baseline_effusion_58": pair_mcnemar(strict, base, eff_keys),
            "graded_ge2_vs_baseline_all_696": pair_mcnemar(graded_ge2, base, all_keys),
            "graded_ge2_vs_baseline_effusion_58": pair_mcnemar(graded_ge2, base, eff_keys),
            "graded_ge2_vs_graded_ge1_all_696": pair_mcnemar(graded_ge2, graded_ge1, all_keys),
            "graded_ge2_vs_graded_ge1_effusion_58": pair_mcnemar(graded_ge2, graded_ge1, eff_keys),
        },
    }
    summary["ordinal_bootstrap_2000"] = ordinal_bootstrap_from_counts(summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "arms_headline": {
            k: {
                "acc": round(v["cell_accuracy"], 4),
                "errs": v["error_cells"],
                "macro_auc": round(v["binary_macro_auc"], 4),
                "eff_acc": round(v["per_target"]["Effusion"]["accuracy"], 4),
                "eff_sens": round(v["per_target"]["Effusion"]["sensitivity"], 4),
                "eff_spec": round(v["per_target"]["Effusion"]["specificity"], 4),
                "eff_fp": v["per_target"]["Effusion"]["fp"],
                "eff_fn": v["per_target"]["Effusion"]["fn"],
            }
            for k, v in summary["arms"].items()
        },
        "graded_ordinal_macro_auc": round(summary["graded_3level_ordinal"]["macro_auc"], 4),
        "graded_ordinal_eff_auc": round(summary["graded_3level_ordinal"]["per_target_auc"]["Effusion"], 4),
        "effusion_levels_by_gt": eff_level_by_gt,
        "paired_mcnemar": summary["paired_mcnemar"],
    }, indent=2))


if __name__ == "__main__":
    main()
