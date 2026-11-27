#!/usr/bin/env python3
"""Evaluate extended V4 teacher-control and multi-seed DINOv2 runs (aggregate-only JSON).

Uses the exact same GT58 OOF gold file, fold map, and 2,000-draw StudyInstanceUID bootstrap
indices as the original V4 Seed-1 and Seed-2 evaluations.

Outputs aggregate-only JSON (zero StudyInstanceUIDs, zero report text).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

TARGETS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]
PRED = [f"pred_{t}" for t in TARGETS]
GOLD = [f"gold_{t}" for t in TARGETS]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int8)
    s = np.asarray(s, dtype=float)
    pos = int(y.sum())
    neg = len(y) - pos
    if not pos or not neg:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    r = np.empty(len(s))
    a = 0
    while a < len(s):
        b = a + 1
        while b < len(s) and ss[b] == ss[a]:
            b += 1
        r[order[a:b]] = (a + 1 + b) / 2.0
        a = b
    return float((r[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def load_run(run_dir: Path, expected_arm: str, expected_seed: int) -> tuple[dict[str, tuple[int, list[float]]], dict, int]:
    done = json.loads((run_dir / "ALL_DONE.json").read_text())
    assert done["status"] == "completed" and done["arm"] == expected_arm and done["folds"] == [0, 1, 2, 3, 4]
    if "seed" in done:
        assert int(done["seed"]) == expected_seed
    pooled = []
    selected = {}
    failures = 0
    for fold in range(5):
        d = run_dir / f"fold{fold}"
        cfg = json.loads((d / "config.json").read_text())
        assert int(cfg["seed"]) == expected_seed and int(cfg["fold"]) == fold and int(cfg["epochs"]) == 12
        events = [json.loads(x) for x in (d / "progress.jsonl").read_text().splitlines()]
        epochs = [x for x in events if x.get("stage") == "epoch_complete" and x.get("masked_bce") is not None]
        assert sorted(int(x["epoch"]) for x in epochs) == list(range(1, 13))
        best = min(epochs, key=lambda x: (float(x["masked_bce"]), int(x["epoch"])))
        ep = int(best["epoch"])
        failures += int(best.get("dicom_failures", 0))
        op = d / f"oof_epoch{ep:02d}.csv"
        with op.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == int(cfg["valid_studies"])
        for z in rows:
            vals = [float(z[c]) for c in PRED]
            assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals)
            pooled.append((z["StudyInstanceUID"], fold, vals))
        selected[str(fold)] = {
            "epoch": ep,
            "masked_bce": float(best["masked_bce"]),
            "dicom_failures": int(best.get("dicom_failures", 0)),
        }
    assert len(pooled) == 4407 and len({x[0] for x in pooled}) == 4407
    return {u: (f, v) for u, f, v in pooled}, selected, failures


def pearson(x: list[float], y: list[float]) -> float:
    mx, my = sum(x) / len(x), sum(y) / len(y)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="Root directory containing runs/ and evaluations/.")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    gold_base = args.root / "evaluations/baseline_exact_58_oof_20260831_0550_r1"
    gp = gold_base / "gold58_oof.csv"
    bp = gold_base / "bootstrap_indices.npy"
    with gp.open(encoding="utf-8", newline="") as f:
        g = list(csv.DictReader(f))
    uids = [r["StudyInstanceUID"] for r in g]
    y = np.asarray([[float(r[c]) for c in GOLD] for r in g])
    folds = np.asarray([int(r["fold"]) for r in g])
    idx = np.load(bp, allow_pickle=False)

    # Candidate run registry: (seed_label, seed_int, arm_name, relative_run_dir)
    registry = [
        # Seed 1 (20260828)
        ("seed1", 20260828, "base_v1", "runs/run_20260902_v4_base_v1_seed1_r3"),
        ("seed1", 20260828, "qwen_add", "runs/run_20260902_v4_qwen_add_seed1_r1"),
        ("seed1", 20260828, "actual_replace_sol", "runs/run_20260902_v4_actual_replace_sol_seed1_r1"),
        ("seed1", 20260828, "combined", "runs/run_20260902_v4_combined_seed1_r1"),
        ("seed1", 20260828, "base_temp_matched", "runs/run_20261125_v4_base_temp_matched_seed1_r1"),
        ("seed1", 20260828, "base_redundant_4th", "runs/run_20261125_v4_base_redundant_4th_seed1_r2"),
        ("seed1", 20260828, "base_label_smooth_005", "runs/run_20261125_v4_base_label_smooth_005_seed1_r2"),
        # Seed 2 (20260829)
        ("seed2", 20260829, "base_v1", "runs/run_20260903_v4_base_v1_seed2_r1"),
        ("seed2", 20260829, "qwen_add", "runs/run_20260903_v4_qwen_add_seed2_r1"),
        ("seed2", 20260829, "actual_replace_sol", "runs/run_20260903_v4_actual_replace_sol_seed2_r1"),
        ("seed2", 20260829, "combined", "runs/run_20260903_v4_combined_seed2_r1"),
        ("seed2", 20260829, "base_temp_matched", "runs/run_20261125_v4_base_temp_matched_seed2_r2"),
        ("seed2", 20260829, "base_redundant_4th", "runs/run_20261125_v4_base_redundant_4th_seed2_r2"),
        ("seed2", 20260829, "base_label_smooth_005", "runs/run_20261125_v4_base_label_smooth_005_seed2_r2"),
        # Seed 3 (20260830)
        ("seed3", 20260830, "base_v1", "runs/run_20261125_v4_base_v1_seed3_r2"),
        ("seed3", 20260830, "qwen_add", "runs/run_20261125_v4_qwen_add_seed3_r2"),
        ("seed3", 20260830, "actual_replace_sol", "runs/run_20261125_v4_actual_replace_sol_seed3_r2"),
        ("seed3", 20260830, "combined", "runs/run_20261125_v4_combined_seed3_r2"),
        ("seed3", 20260830, "base_temp_matched", "runs/run_20261125_v4_base_temp_matched_seed3_r2"),
        ("seed3", 20260830, "base_redundant_4th", "runs/run_20261125_v4_base_redundant_4th_seed3_r2"),
        ("seed3", 20260830, "base_label_smooth_005", "runs/run_20261125_v4_base_label_smooth_005_seed3_r2"),
    ]

    by_seed: dict[str, dict[str, dict]] = {}
    preds_by_seed: dict[str, dict[str, np.ndarray]] = {}
    for seed_lbl, seed_int, arm, rel in registry:
        rdir = args.root / rel
        if not (rdir / "ALL_DONE.json").exists():
            continue
        pooled, sel, fails = load_run(rdir, arm, seed_int)
        for i, u in enumerate(uids):
            assert pooled[u][0] == folds[i]
        arr = np.asarray([pooled[u][1] for u in uids])
        per = {t: auc(y[:, j], arr[:, j]) for j, t in enumerate(TARGETS)}
        macro = float(np.mean(list(per.values())))
        by_seed.setdefault(seed_lbl, {})[arm] = {
            "macro_auc": macro,
            "per_label_auc": per,
            "dicom_failures": fails,
            "selected_epochs": {k: v["epoch"] for k, v in sel.items()},
        }
        preds_by_seed.setdefault(seed_lbl, {})[arm] = arr

    # Paired comparisons vs base_v1 within each seed + combined vs controls
    comparisons: dict[str, dict] = {}
    for seed_lbl, arm_map in by_seed.items():
        if "base_v1" not in arm_map:
            continue
        base_arr = preds_by_seed[seed_lbl]["base_v1"]
        base_per = arm_map["base_v1"]["per_label_auc"]
        base_macro = arm_map["base_v1"]["macro_auc"]
        comparisons[seed_lbl] = {}
        for arm, info in arm_map.items():
            if arm == "base_v1":
                continue
            cand_arr = preds_by_seed[seed_lbl][arm]
            d = {t: info["per_label_auc"][t] - base_per[t] for t in TARGETS}
            boot = []
            for draw in idx:
                q = []
                for j in range(12):
                    x0 = auc(y[draw, j], base_arr[draw, j])
                    x1 = auc(y[draw, j], cand_arr[draw, j])
                    if math.isfinite(x0) and math.isfinite(x1):
                        q.append(x1 - x0)
                boot.append(float(np.mean(q)))
            boot_arr = np.asarray(boot)
            comparisons[seed_lbl][arm] = {
                "macro_delta_vs_base": info["macro_auc"] - base_macro,
                "labels_non_worse": sum(v >= -1e-12 for v in d.values()),
                "worst_label_delta": min(d.values()),
                "bootstrap_ci95": [float(x) for x in np.percentile(boot_arr, [2.5, 97.5])],
                "p_delta_gt_0": float(np.mean(boot_arr > 0)),
            }

        # Direct head-to-head: combined minus controls (if present)
        if "combined" in arm_map:
            comb_arr = preds_by_seed[seed_lbl]["combined"]
            comb_macro = arm_map["combined"]["macro_auc"]
            for ctrl in ("base_temp_matched", "base_redundant_4th", "base_label_smooth_005"):
                if ctrl not in arm_map:
                    continue
                ctrl_arr = preds_by_seed[seed_lbl][ctrl]
                boot = []
                for draw in idx:
                    q = []
                    for j in range(12):
                        x0 = auc(y[draw, j], ctrl_arr[draw, j])
                        x1 = auc(y[draw, j], comb_arr[draw, j])
                        if math.isfinite(x0) and math.isfinite(x1):
                            q.append(x1 - x0)
                    boot.append(float(np.mean(q)))
                boot_arr = np.asarray(boot)
                comparisons[seed_lbl][f"combined_minus_{ctrl}"] = {
                    "macro_delta": comb_macro - arm_map[ctrl]["macro_auc"],
                    "bootstrap_ci95": [float(x) for x in np.percentile(boot_arr, [2.5, 97.5])],
                    "p_delta_gt_0": float(np.mean(boot_arr > 0)),
                }

    # Multi-seed summary per arm
    all_arms = sorted({arm for m in by_seed.values() for arm in m})
    multi_seed = {}
    for arm in all_arms:
        seeds_present = [s for s in ("seed1", "seed2", "seed3") if s in by_seed and arm in by_seed[s]]
        aucs = [by_seed[s][arm]["macro_auc"] for s in seeds_present]
        deltas = [0.0 if arm == "base_v1" else comparisons[s][arm]["macro_delta_vs_base"] for s in seeds_present]
        multi_seed[arm] = {
            "seeds": seeds_present,
            "n_seeds": len(seeds_present),
            "macro_auc_mean": float(np.mean(aucs)),
            "macro_auc_sd": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None,
            "delta_vs_base_per_seed": dict(zip(seeds_present, deltas)),
            "delta_vs_base_mean": float(np.mean(deltas)),
            "delta_vs_base_sd": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
        }

    # Multi-seed head-to-head summary: combined minus controls across shared seeds
    multi_seed_h2h: dict[str, dict] = {}
    for ctrl in ("base_temp_matched", "base_redundant_4th", "base_label_smooth_005"):
        key = f"combined_minus_{ctrl}"
        seeds_present = [s for s in ("seed1", "seed2", "seed3") if s in comparisons and key in comparisons[s]]
        if not seeds_present:
            continue
        vals = [comparisons[s][key]["macro_delta"] for s in seeds_present]
        multi_seed_h2h[key] = {
            "seeds": seeds_present,
            "n_seeds": len(seeds_present),
            "per_seed": dict(zip(seeds_present, vals)),
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
        }

    # Teacher-AUC vs mean student delta correlation (both 2-seed and 3-seed)
    teacher_aucs = {
        "base_v1": 0.8918727754877356,
        "qwen_add": 0.890560900250942,
        "actual_replace_sol": 0.8892051106061215,
        "combined": 0.888266493450775,
        "base_temp_matched": 0.8918727754877356,
        "base_redundant_4th": 0.891968094901562,
        "base_label_smooth_005": 0.8918727754877356,
    }

    def compute_corr(seed_subset: tuple[str, ...]) -> dict:
        arms_ok = [
            a for a in all_arms
            if a in teacher_aucs and all(s in by_seed and a in by_seed[s] for s in seed_subset)
        ]
        if len(arms_ok) < 4:
            return {}
        tx = [teacher_aucs[a] for a in arms_ok]
        dy = [
            float(np.mean([
                0.0 if a == "base_v1" else comparisons[s][a]["macro_delta_vs_base"]
                for s in seed_subset
            ]))
            for a in arms_ok
        ]
        rho, p_rho = spearman_exact(tx, dy)
        return {
            "seeds": list(seed_subset),
            "arms": arms_ok,
            "n": len(arms_ok),
            "pearson_r": pearson(tx, dy),
            "spearman_rho": rho,
            "spearman_exact_two_sided_p": p_rho,
        }

    corr_s12 = compute_corr(("seed1", "seed2"))
    corr_s123 = compute_corr(("seed1", "seed2", "seed3"))

    out = {
        "scope": "Extended V4 DINOv2 control & multi-seed evaluation on GT58 OOF (aggregate-only, zero UIDs).",
        "gold_sha256": sha256_file(gp),
        "bootstrap_sha256": sha256_file(bp),
        "per_seed_arms": {
            s: {a: {k: v for k, v in info.items() if k != "per_label_auc"} for a, info in m.items()}
            for s, m in by_seed.items()
        },
        "comparisons": comparisons,
        "multi_seed_summary": multi_seed,
        "multi_seed_head_to_head": multi_seed_h2h,
        "teacher_gt58_soft_auc": teacher_aucs,
        "teacher_vs_student_corr_s12": corr_s12,
        "teacher_vs_student_corr_s123": corr_s123,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "multi_seed_summary": multi_seed,
        "multi_seed_head_to_head": multi_seed_h2h,
        "teacher_gt58_soft_auc": teacher_aucs,
        "teacher_vs_student_corr_s12": corr_s12,
        "teacher_vs_student_corr_s123": corr_s123,
    }, indent=2))


if __name__ == "__main__":
    main()
