"""Aggregate-only diagnostics addressing reviewer critiques on Items 1, 4, and 5.

Reads sealed cell-level comparison CSVs and sealed detailed JSONL outputs
(which contain no report plaintext) plus recorded V4 factorial summaries, and
writes aggregate-only statistics (zero StudyInstanceUIDs, zero report text).

Usage (from paper_arxiv_20261105):
    py -3.11 -I analysis/reviewer_response_diagnostics.py \
        ../artifacts/reports/2026-08-28_58cases_3model_comparison \
        analysis/reviewer_response_diagnostics.json
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

TARGETS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]

SIX = {
    "Commercial LLM": "02_full_corrected_evidence/commercial_llm_vs_common_gt_cells.csv",
    "GPT-OSS-120B": "02_full_corrected_evidence/gptoss_vs_common_gt_cells.csv",
    "Qwen3.8-27B (NVFP4)": "02_full_corrected_evidence/qwen_nvfp4_vs_common_gt_cells.csv",
    "Qwen3.8-27B (low, repeat)": "11_qwen_low_repeat_rsna58_addendum/qwen_low_repeat_vs_common_gt_cells.csv",
    "Agent harness (Sol->Luna)": "07_hermes_actual_harness_addendum/hermes_actual_harness_vs_common_gt_cells.csv",
    "Luna only": "06_hermes_sol_luna_addendum/hermes_luna_only_vs_common_gt_cells.csv",
}

DETAILED = {
    "Luna only": "06_hermes_sol_luna_addendum/hermes_luna_only_predictions_detailed.jsonl",
    "Luna + Sol verify": "06_hermes_sol_luna_addendum/hermes_sol_luna_predictions_detailed.jsonl",
    "Agent harness (Sol->Luna)": "07_hermes_actual_harness_addendum/hermes_actual_harness_predictions_detailed.jsonl",
}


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


def pearson(x: list[float], y: list[float]) -> float:
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den > 0 else float("nan")


def average_ranks(vals: list[float]) -> list[float]:
    ordered = sorted((v, i) for i, v in enumerate(vals))
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][0] == ordered[i][0]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[ordered[k][1]] = avg_r
        i = j + 1
    return ranks


def spearman_exact(x: list[float], y: list[float]) -> tuple[float, float]:
    rx = average_ranks(x)
    ry = average_ranks(y)
    r_obs = pearson(rx, ry)
    perms = list(itertools.permutations(ry))
    extreme = sum(abs(pearson(rx, list(p))) >= abs(r_obs) - 1e-12 for p in perms)
    return r_obs, extreme / len(perms)


def kendall_exact(x: list[float], y: list[float]) -> tuple[float, float]:
    n = len(x)

    def tau(a: list[float], b: list[float]) -> float:
        conc = disc = 0
        for i in range(n):
            for j in range(i + 1, n):
                s = (a[i] - a[j]) * (b[i] - b[j])
                if s > 0:
                    conc += 1
                elif s < 0:
                    disc += 1
        return (conc - disc) / (n * (n - 1) / 2.0)

    t_obs = tau(x, y)
    perms = list(itertools.permutations(y))
    extreme = sum(abs(tau(x, list(p))) >= abs(t_obs) - 1e-12 for p in perms)
    return t_obs, extreme / len(perms)


def main(reports_root: Path, out_path: Path) -> None:
    pred6: dict[tuple[str, str], dict[str, int]] = {}
    gt: dict[tuple[str, str], int] = {}
    input_sha256: dict[str, str] = {}

    for name, rel in SIX.items():
        path = reports_root / rel
        input_sha256[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                key = (row["StudyInstanceUID"], row["label"])
                pred6.setdefault(key, {})[name] = int(row["prediction"])
                g = int(row["ground_truth"])
                if gt.setdefault(key, g) != g:
                    raise SystemExit("ground truth mismatch between cell CSVs")

    keys = [k for k in pred6 if len(pred6[k]) == len(SIX)]
    if len(keys) != 58 * 12:
        raise SystemExit(f"expected 696 complete cells, got {len(keys)}")

    shared_wrong = {k for k in keys if all(v != gt[k] for v in pred6[k].values())}

    # Binary macro AUC (equivalent to macro balanced accuracy) for all 6 labelers + 6-labeler vote fraction
    six_binary_macro_auc = {}
    for name in SIX:
        per_t = []
        for t in TARGETS:
            kt = [k for k in keys if k[1] == t]
            per_t.append(roc_auc([gt[k] for k in kt], [float(pred6[k][name]) for k in kt]))
        six_binary_macro_auc[name] = sum(per_t) / len(TARGETS)

    vote_per_t = {}
    for t in TARGETS:
        kt = [k for k in keys if k[1] == t]
        vote_per_t[t] = roc_auc([gt[k] for k in kt], [sum(pred6[k].values()) / 6.0 for k in kt])
    vote_macro_auc = sum(vote_per_t.values()) / len(TARGETS)

    # Detailed semantic_status & probability audit for the 3 detailed JSONL runs
    detailed_results = {}
    for name, rel in DETAILED.items():
        path = reports_root / rel
        input_sha256[f"{name} (detailed jsonl)"] = hashlib.sha256(path.read_bytes()).hexdigest()
        det: dict[tuple[str, str], dict] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            uid = obj["StudyInstanceUID"]
            for t, val in obj["predictions"].items():
                det[(uid, t)] = val

        hard0_p_ge_05 = sum(int(det[k]["hard_label"]) == 0 and float(det[k]["probability"]) >= 0.5 for k in keys)
        hard1_p_lt_05 = sum(int(det[k]["hard_label"]) == 1 and float(det[k]["probability"]) < 0.5 for k in keys)
        polarity_valid = (hard0_p_ge_05 == 0 and hard1_p_lt_05 == 0)

        per_t_bin_auc = {}
        for t in TARGETS:
            kt = [k for k in keys if k[1] == t]
            yt = [gt[k] for k in kt]
            per_t_bin_auc[t] = roc_auc(yt, [float(det[k]["hard_label"]) for k in kt])

        cell_acc = sum(int(det[k]["hard_label"]) == gt[k] for k in keys) / len(keys)
        unc_pos = [k for k in keys if det[k]["semantic_status"] == "uncertain" and int(det[k]["hard_label"]) == 1]
        unc_pos_fp = sum(gt[k] == 0 for k in unc_pos)
        unc_pos_tp = sum(gt[k] == 1 for k in unc_pos)
        acc_unc_to_0 = sum(
            (0 if det[k]["semantic_status"] == "uncertain" else int(det[k]["hard_label"])) == gt[k]
            for k in keys
        ) / len(keys)
        certain_keys = [k for k in keys if det[k]["semantic_status"] != "uncertain"]
        acc_abstain_unc = sum(int(det[k]["hard_label"]) == gt[k] for k in certain_keys) / len(certain_keys)

        sw_status = dict(Counter(det[k]["semantic_status"] for k in shared_wrong))
        per_finding_sw_status = {
            t: dict(Counter(det[k]["semantic_status"] for k in shared_wrong if k[1] == t))
            for t in ["Effusion", "Synovitis", "MCL", "Contusion"]
        }

        entry: dict = {
            "cell_accuracy": cell_acc,
            "binary_macro_auc": sum(per_t_bin_auc.values()) / len(TARGETS),
            "probability_polarity_violations": {
                "hard0_prob_ge_05": hard0_p_ge_05,
                "hard1_prob_lt_05": hard1_p_lt_05,
                "polarity_valid": polarity_valid,
            },
            "uncertain_status_total": sum(det[k]["semantic_status"] == "uncertain" for k in keys),
            "uncertain_with_hard_1": {"total": len(unc_pos), "fp": unc_pos_fp, "tp": unc_pos_tp},
            "accuracy_if_uncertain_set_0": acc_unc_to_0,
            "accuracy_if_abstain_on_uncertain": acc_abstain_unc,
            "certain_cell_count": len(certain_keys),
            "shared_92_semantic_status": sw_status,
            "per_finding_shared_wrong_status": per_finding_sw_status,
        }

        # Only compute continuous probability AUC and threshold sweep when probability strictly matches hard_label polarity
        if polarity_valid:
            per_t_prob_auc = {}
            for t in TARGETS:
                kt = [k for k in keys if k[1] == t]
                yt = [gt[k] for k in kt]
                per_t_prob_auc[t] = roc_auc(yt, [float(det[k]["probability"]) for k in kt])
            entry["probability_macro_auc"] = sum(per_t_prob_auc.values()) / len(TARGETS)
            entry["per_target_probability_auc"] = per_t_prob_auc
            entry["shared_92_extreme_prob_p_ge_0_8_or_le_0_2"] = sum(
                (float(det[k]["probability"]) >= 0.8 and gt[k] == 0)
                or (float(det[k]["probability"]) <= 0.2 and gt[k] == 1)
                for k in shared_wrong
            )
            eff_keys = [k for k in keys if k[1] == "Effusion"]
            entry["effusion_threshold_sweep"] = [
                {
                    "threshold": thr,
                    "accuracy": sum((float(det[k]["probability"]) >= thr) == bool(gt[k]) for k in eff_keys) / len(eff_keys),
                    "fp": sum(float(det[k]["probability"]) >= thr and gt[k] == 0 for k in eff_keys),
                    "fn": sum(float(det[k]["probability"]) < thr and gt[k] == 1 for k in eff_keys),
                }
                for thr in [0.5, 0.7, 0.8, 0.9, 0.95]
            ]

        detailed_results[name] = entry

    # Table 3 (V4 factorial) exact correlation & seed spread statistics
    arms = [
        {"arm": "base", "k_sources": 3, "teacher_auc": 0.8918727754877356, "seed1_auc": 0.690175, "seed1_delta": 0.0, "seed2_auc": 0.692340, "seed2_delta": 0.0},
        {"arm": "+Qwen", "k_sources": 4, "teacher_auc": 0.890560900250942, "seed1_auc": 0.713584, "seed1_delta": 0.023409, "seed2_auc": 0.701806, "seed2_delta": 0.009466},
        {"arm": "Sol->Harness", "k_sources": 3, "teacher_auc": 0.8892051106061215, "seed1_auc": 0.706469, "seed1_delta": 0.016295, "seed2_auc": 0.696151, "seed2_delta": 0.003811},
        {"arm": "combined", "k_sources": 4, "teacher_auc": 0.888266493450775, "seed1_auc": 0.714199, "seed1_delta": 0.024024, "seed2_auc": 0.705184, "seed2_delta": 0.012844},
    ]
    tauc = [a["teacher_auc"] for a in arms]
    s1 = [a["seed1_delta"] for a in arms]
    s2 = [a["seed2_delta"] for a in arms]
    smean = [(a + b) / 2.0 for a, b in zip(s1, s2)]

    corr = {}
    for label, vals in [("seed1_delta", s1), ("seed2_delta", s2), ("two_seed_mean_delta", smean)]:
        rho, p_rho = spearman_exact(tauc, vals)
        kt, p_kt = kendall_exact(tauc, vals)
        corr[label] = {
            "n": len(arms),
            "pearson_r": pearson(tauc, vals),
            "spearman_rho": rho,
            "spearman_exact_two_sided_p": p_rho,
            "kendall_tau": kt,
            "kendall_exact_two_sided_p": p_kt,
        }

    seed_spread = {
        a["arm"]: {
            "k_sources": a["k_sources"],
            "seed1_delta": a["seed1_delta"],
            "seed2_delta": a["seed2_delta"],
            "mean_delta": (a["seed1_delta"] + a["seed2_delta"]) / 2.0,
            "abs_seed_diff": abs(a["seed1_delta"] - a["seed2_delta"]),
        }
        for a in arms if a["arm"] != "base"
    }

    summary = {
        "scope": "Aggregate-only diagnostics for reviewer revision (Items 1, 4, 5). Zero StudyInstanceUIDs, zero report text.",
        "input_sha256": input_sha256,
        "six_labelers_binary_macro_auc_gt58": six_binary_macro_auc,
        "six_labelers_vote_fraction_macro_auc_gt58": vote_macro_auc,
        "six_labelers_vote_fraction_per_target_auc": vote_per_t,
        "detailed_semantic_and_probability_audit_gt58": detailed_results,
        "v4_factorial_statistics": {
            "teacher_auc_min": min(tauc),
            "teacher_auc_max": max(tauc),
            "teacher_auc_span": max(tauc) - min(tauc),
            "correlations_teacher_auc_vs_student_delta": corr,
            "between_seed_spread": seed_spread,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Wrote", out_path, "bytes=", out_path.stat().st_size)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
