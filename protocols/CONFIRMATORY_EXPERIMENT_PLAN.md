# Confirmatory Experiment Plan (Status & Remaining External Validation)

Updated 2026-11-25 after executing the GT-blind prompt ablation (Track A) and the 7-arm x 3-seed V4 DINOv2-S/14 control matrix (Track B).

## Completed Follow-Up Studies (Included in Manuscript & Repository)

1. **GT-blind Effusion & Graded-Severity Prompt Ablation (`analysis/prompt_ablation_summary.json`):**
   - Executed on local `DeepSeek-V4.1-Flash-1017` (temperature 0, zero report text stored) across 3 arms (`baseline_qwen`, `strict_effusion`, `graded_3level`).
   - Confirmed Effusion's all-FP direction was prompt-driven (16 FP -> 1 FP under `strict_effusion`, with FN rising 0 -> 12, exact McNemar p = 0.70), exposed 37/58 intermediate level-1 studies (22 GT+ vs. 15 GT-), lifted threshold-free ordinal macro ROC-AUC from 0.812 to 0.843 (Effusion 0.652 -> 0.760; MCL 0.929 -> 0.969), and left Synovitis flat (0.676 -> 0.680).
2. **7-Arm x 3-Seed V4 DINOv2-S/14 Control Expansion (`analysis/v4_controls_20261125_final.json`):**
   - Executed 21 five-fold runs on NVIDIA TITAN RTX hardware (original 8 seed-1 and seed-2 runs on `gpu11` in September 2026; 13 added control and seed-3 runs on `gpu10` in November 2026; 0 DICOM failures across all logged events) adding `base_temp_matched` (two-sided per-target logit temperature matching `combined`'s exact non-GT58 entropy 0.303202 nats), `base_label_smooth_005` (`0.95*base + 0.025`, entropy 0.3869), and `base_redundant_4th` (`mean(report, claude, sol, actual)`, entropy 0.2934, no Qwen). Note that official GT58 labels overrode the teacher CSV on all 58 GT58 rows, so GT58 accounted for 58 of 4,407 validation studies overall (1.32%, ranging from 7 to 18 studies or 0.81% to 1.91% per validation fold) and contributed to minimum-validation-masked-BCE epoch selection.
   - Observed that adding forced-binary fourth sources lowered non-GT58 entropy from 0.344 (`base`) to between 0.293 and 0.306 nats (three `K=4` arms); pure 3-source temperature matching reached 54% of `combined`'s 3-seed point gain (`+0.0079` vs. `+0.0146`), `base_redundant_4th` reached 90% (`+0.0131 +/- 0.0059`; difference `+0.0015 +/- 0.0051`, study-bootstrap 95% CIs crossing zero in all 3 seeds, though the wide 3-seed t-interval `[-0.0111, +0.0141]` precludes an equivalence claim), `combined` missed the three performance thresholds of the four-part screening gate on seed 3 (`+0.0070`, 7/12 non-worse, worst `-0.0319`, while meeting `<1%` DICOM failures and retaining positive direction), and $n=7$ teacher-vs-student rank correlation weakened to Spearman rho = -0.41 (exact p = 0.39).

## Remaining External Validation (Requires MSK Radiologist Adjudication / Unified CoAtNet Rerun)

### 1. Independent Specialist Image Holdout (Item 3)
- **Target size:** 150 studies (range 100 to 200) sampled from the 4,349 non-GT58 studies, stratified by weak-label prevalence so rare findings (especially MCL and Fracture) have >= 25 positive cases each.
- **Leakage exclusion:** Strictly exclude all 58 GT58 studies and any study sharing a normalized report hash with GT58 or training folds. Lock the holdout UID list and SHA-256 hash *before* any prompt tuning, label-rule edit, or model training.
- **Adjudication:** Independent image-only review by two MSK radiologists (blind to reports and model outputs) with a third adjudicator for disagreements; record inter-reader Cohen's kappa per finding to separate image-reference inter-reader variance from report-image divergence inside the level-1 Effusion band.

### 2. Unified Single-Pipeline Confirmation (Items 5 & 6)
- **Single pipeline:** Team 3-fold CoAtNet dense-bag architecture on the non-holdout studies (excluding GT58 from training via `rules/build_entropy_matched_controls.py --exclude-gt58`), fixed epoch 24, identical initialization hashes within each fold-by-seed cell, **>= 5 independent training seeds**.
- **Teacher arms:** All 7 arms from `build_entropy_matched_controls.py` plus ordinal-derived soft teachers from the graded `{0, 1, 2}` prompt schema.
- **Evaluation & registration:** Within-fold macro AUC (never pooled across folds) against the locked specialist holdout (primary) and weak references R/P (secondary), deposited in an external public registry (e.g., OSF) before training.
