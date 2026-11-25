# Confirmatory Experiment Plan (Status & Remaining External Validation)

Updated 2026-11-25 after executing the GT-blind prompt ablation (Track A) and the 7-arm x 3-seed V4 DINOv2-S/14 control matrix (Track B).

## Completed Follow-Up Studies (Included in Manuscript & Repository)

1. **GT-blind Effusion & Graded-Severity Prompt Ablation (`analysis/prompt_ablation_summary.json`):**
   - Executed on local `DeepSeek-V4.1-Flash-1017` (temperature 0, zero report text stored) across 3 arms (`baseline_qwen`, `strict_effusion`, `graded_3level`).
   - Confirmed Effusion's all-FP direction was prompt-driven (16 FP -> 1 FP under `strict_effusion`, with FN rising 0 -> 12, exact McNemar p = 0.70), exposed 37/58 intermediate level-1 studies (22 GT+ vs. 15 GT-), lifted threshold-free ordinal macro ROC-AUC from 0.812 to 0.843 (Effusion 0.652 -> 0.760; MCL 0.929 -> 0.969), and left Synovitis flat (0.676 -> 0.680).
2. **7-Arm x 3-Seed V4 DINOv2-S/14 Control Expansion (`analysis/v4_controls_20261125_final.json`):**
   - Executed 21 five-fold runs on `gpu10` (0 DICOM failures) adding `base_temp_matched` (two-sided per-target logit temperature matching `combined`'s exact non-GT58 entropy 0.303202 nats), `base_label_smooth_005` (`0.95*base + 0.025`, entropy 0.3869), and `base_redundant_4th` (`mean(report, claude, sol, actual)`, entropy 0.2934, no Qwen).
   - Confirmed that adding forced-binary fourth sources lowered entropy, pure 3-source temperature matching captured 54% of `combined`'s 3-seed gain, `base_redundant_4th` captured 90% (+0.0131 +/- 0.0059 vs. +0.0146 +/- 0.0087; head-to-head +0.0015 +/- 0.0051, 95% CIs crossing zero in all 3 seeds), `combined` failed its +0.01 gate on seed 3 (+0.0070), and $n=7$ teacher-vs-student rank correlation weakened to Spearman rho = -0.41 (exact p = 0.39).

## Remaining External Validation (Requires MSK Radiologist Adjudication / Unified CoAtNet Rerun)

### 1. Independent Specialist Image Holdout (Item 3)
- **Target size:** 150 studies (range 100 to 200) sampled from the 4,349 non-GT58 studies, stratified by weak-label prevalence so rare findings (especially MCL and Fracture) have >= 25 positive cases each.
- **Leakage exclusion:** Strictly exclude all 58 GT58 studies and any study sharing a normalized report hash with GT58 or training folds. Lock the holdout UID list and SHA-256 hash *before* any prompt tuning, label-rule edit, or model training.
- **Adjudication:** Independent image-only review by two MSK radiologists (blind to reports and model outputs) with a third adjudicator for disagreements; record inter-reader Cohen's kappa per finding to separate image-reference inter-reader variance from report-image divergence inside the level-1 Effusion band.

### 2. Unified Single-Pipeline Confirmation (Items 5 & 6)
- **Single pipeline:** Team 3-fold CoAtNet dense-bag architecture on the non-holdout studies (excluding GT58 from training via `rules/build_entropy_matched_controls.py --exclude-gt58`), fixed epoch 24, identical initialization hashes within each fold-by-seed cell, **>= 5 independent training seeds**.
- **Teacher arms:** All 7 arms from `build_entropy_matched_controls.py` plus ordinal-derived soft teachers from the graded `{0, 1, 2}` prompt schema.
- **Evaluation & registration:** Within-fold macro AUC (never pooled across folds) against the locked specialist holdout (primary) and weak references R/P (secondary), deposited in an external public registry (e.g., OSF) before training.
