#!/usr/bin/env python3
"""Build entropy-matched and redundant-4th-source teacher controls for V4/CoAtNet.

Extends `build_teachers_v4.py` to decouple source diversity from ensemble size (K=3 vs K=4)
and target label softening / entropy:
  - base_v1:               mean(report, claude, sol)                        [K=3]
  - actual_replace_sol:    mean(report, claude, actual)                     [K=3]
  - qwen_add:              mean(report, claude, sol, qwen)                  [K=4, diverse]
  - combined:              mean(report, claude, actual, qwen)               [K=4, diverse]
  - base_redundant_4th:    mean(report, claude, sol, actual)                [K=4, redundant 4th]
  - base_entropy_matched:  (1 - eps) * base_v1 + 0.5 * eps                  [K=3, label-smoothed to match combined mean binary entropy on non-GT58]
  - base_temp_matched:     sigmoid(logit(clip(base_v1)) / T)                [K=3, temperature-scaled to match combined mean binary entropy on non-GT58]

All arms apply the identical GT58 override policy (optional --exclude-gt58 for CoAtNet-style runs).
No StudyInstanceUID or report text is printed in the summary manifest.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

TARGETS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_uid(row: dict[str, str]) -> str:
    for key in ("StudyInstanceUID", "study_id", "StudyUID"):
        if row.get(key):
            return row[key].strip()
    raise ValueError("missing UID column")


def parse_float(x: str | None) -> float | None:
    try:
        v = float(x) if x is not None and x != "" else None
    except ValueError:
        return None
    return v if (v is not None and math.isfinite(v)) else None


def load_table(path: Path) -> dict[str, dict[str, float | None]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {get_uid(r): {t: parse_float(r.get(t, "")) for t in TARGETS} for r in rows}
    if len(out) != len(rows):
        raise ValueError(f"duplicate UIDs in {path}")
    return out


def binary_entropy(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def mean_binary_entropy(vals: list[float]) -> float:
    return sum(binary_entropy(v) for v in vals) / len(vals)


def solve_label_smoothing_eps(base_vals: list[float], target_entropy: float) -> float:
    """Bisection for eps in [0, 1] so mean H((1-eps)*p + 0.5*eps) matches target_entropy."""
    lo, hi = 0.0, 1.0
    if mean_binary_entropy(base_vals) >= target_entropy:
        return 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ent = mean_binary_entropy([(1.0 - mid) * p + 0.5 * mid for p in base_vals])
        if ent < target_entropy:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def temp_scale(p: float, temperature: float, clip_eps: float = 1e-4) -> float:
    p_c = min(max(p, clip_eps), 1.0 - clip_eps)
    logit = math.log(p_c / (1.0 - p_c))
    return 1.0 / (1.0 + math.exp(-logit / temperature))


def solve_temperature(base_vals: list[float], target_entropy: float) -> float:
    """Two-sided bisection for temperature T in [0.02, 50.0] matching target_entropy.

    Handles both sharpening (T < 1 when base is softer than combined) and
    softening (T > 1 when base is sharper than combined).
    """
    lo, hi = 0.02, 50.0
    if mean_binary_entropy([temp_scale(p, lo) for p in base_vals]) >= target_entropy:
        return lo
    if mean_binary_entropy([temp_scale(p, hi) for p in base_vals]) <= target_entropy:
        return hi
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        ent = mean_binary_entropy([temp_scale(p, mid) for p in base_vals])
        if ent < target_entropy:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("train", "report", "claude", "sol", "qwen", "actual"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--exclude-gt58", action="store_true",
                    help="Omit GT58 rows instead of overriding them (for CoAtNet 4,349-study pipeline).")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    src = {k: load_table(getattr(args, k)) for k in ("train", "report", "claude", "sol", "qwen", "actual")}
    train = src["train"]
    gold = {u for u, r in train.items() if all(r[t] in (0.0, 1.0) for t in TARGETS)}
    nongold = sorted(set(train) - gold)

    mean_arms = {
        "base_v1": ["report", "claude", "sol"],
        "actual_replace_sol": ["report", "claude", "actual"],
        "qwen_add": ["report", "claude", "sol", "qwen"],
        "combined": ["report", "claude", "actual", "qwen"],
        "base_redundant_4th": ["report", "claude", "sol", "actual"],
    }

    arm_tables: dict[str, dict[str, dict[str, float]]] = {}
    for arm, members in mean_arms.items():
        table: dict[str, dict[str, float]] = {}
        for u in nongold:
            row = {}
            for t in TARGETS:
                xs = [src[m][u][t] for m in members if u in src[m] and src[m][u][t] is not None]
                if len(xs) < 2:
                    raise ValueError(f"fewer than 2 sources for arm={arm} target={t}")
                row[t] = sum(xs) / len(xs)
            table[u] = row
        arm_tables[arm] = table

    # Calibrate per-target label smoothing and two-sided temperature scaling on base_v1 to match combined entropy,
    # plus a fixed label-smoothing control (eps=0.05) testing uniform softening directly.
    eps_by_target: dict[str, float] = {}
    temp_by_target: dict[str, float] = {}
    arm_tables["base_entropy_matched"] = {u: {} for u in nongold}
    arm_tables["base_temp_matched"] = {u: {} for u in nongold}
    arm_tables["base_label_smooth_005"] = {u: {} for u in nongold}

    for t in TARGETS:
        base_vals = [arm_tables["base_v1"][u][t] for u in nongold]
        comb_vals = [arm_tables["combined"][u][t] for u in nongold]
        target_ent = mean_binary_entropy(comb_vals)
        eps = solve_label_smoothing_eps(base_vals, target_ent)
        temp = solve_temperature(base_vals, target_ent)
        eps_by_target[t] = eps
        temp_by_target[t] = temp
        for u in nongold:
            p = arm_tables["base_v1"][u][t]
            arm_tables["base_entropy_matched"][u][t] = (1.0 - eps) * p + 0.5 * eps
            arm_tables["base_temp_matched"][u][t] = temp_scale(p, temp)
            arm_tables["base_label_smooth_005"][u][t] = 0.95 * p + 0.025

    uids_to_write = nongold if args.exclude_gt58 else sorted(train)
    outputs: dict[str, str] = {}
    entropies: dict[str, float] = {}
    for arm, table in arm_tables.items():
        out_csv = args.output / f"teacher_{arm}.csv"
        all_vals = [table[u][t] for u in nongold for t in TARGETS]
        entropies[arm] = mean_binary_entropy(all_vals)
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["StudyInstanceUID"] + TARGETS, lineterminator="\n")
            w.writeheader()
            for u in uids_to_write:
                row = {"StudyInstanceUID": u}
                for t in TARGETS:
                    y = train[u][t] if (u in gold and not args.exclude_gt58) else table[u][t]
                    row[t] = format(y, ".17g")
                w.writerow(row)
        outputs[out_csv.name] = sha256_file(out_csv)

    manifest = {
        "schema_version": 2,
        "exclude_gt58": args.exclude_gt58,
        "non_gold_rows": len(nongold),
        "gold_rows": len(gold),
        "arms": list(arm_tables),
        "non_gold_mean_binary_entropy": entropies,
        "base_entropy_matched_eps_by_target": eps_by_target,
        "base_temp_matched_T_by_target": temp_by_target,
        "output_sha256": outputs,
    }
    (args.output / "teacher_controls_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
