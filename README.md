# LLM Report Pseudo-Labeling for Multi-Label Knee MRI Classification

Public code, verbatim prompts, deterministic label rules, and aggregate-only analysis artifacts accompanying the manuscript:

> *LLM Report Pseudo-Labeling for Multi-Label Knee MRI Classification: Shared Errors, Bounded Student Gains, and Evaluation Pitfalls*

## Contents

- `prompts/`
  - `qwen38_prompt.txt`: Verbatim system and user prompt used for local Qwen3.8-27B (NVFP4 low, low repeat, and medium effort).
  - `luna_and_sol_verify_prompt.txt`: Verbatim classification contract and topology wrappers used for GPT-5.6 Luna alone and Luna + Sol verification.
  - `sol_orchestrated_harness_prompt.txt`: Verbatim orchestrator and child contract used for the Sol-to-Luna agent harness.
  - `effusion_ablation_prompts.md`: Verbatim strict-threshold and graded 3-level severity prompt templates executed in the GT-blind DeepSeek-V4.1-Flash-1017 ablation.
- `rules/`
  - `weak_labels.py`: Conservative sentence-local regex, negation, and uncertainty fail-closed baseline extractor.
  - `build_teachers_v4.py`: Exact V4 four-arm teacher builder (`base_v1`, `qwen_add`, `actual_replace_sol`, `combined`) with GT58 override.
  - `build_entropy_matched_controls.py`: Extended V4/CoAtNet teacher builder adding two-sided per-target temperature matching (`base_temp_matched`), fixed label smoothing (`base_label_smooth_005`), one-sided label smoothing (`base_entropy_matched`), and the redundant 4-source control (`base_redundant_4th = mean(report, claude, sol, actual)`).
- `analysis/`
  - `shared_error_analysis.py`, `shared_error_summary.json`: Six-labeler shared-error analysis on GT58 (aggregate only).
  - `harness_comparison.py`, `harness_comparison.json`: Within-model exact McNemar wrapper comparisons (aggregate only).
  - `reviewer_response_diagnostics.py`, `reviewer_response_diagnostics.json`: Binary macro AUC, vote-fraction macro AUC, semantic-status forced-binary audit, probability-polarity check, and initial $n=4$ V4 diagnostics (aggregate only).
  - `run_dgx_prompt_ablation.py`, `eval_dgx_prompt_ablation.py`, `prompt_ablation_summary.json`: GT-blind three-arm prompt ablation (`baseline_qwen`, `strict_effusion`, `graded_3level`) on local `DeepSeek-V4.1-Flash-1017` and aggregate GT58 evaluation.
  - `eval_v4_controls_and_multiseed.py`, `v4_controls_20261125_final.json`, `teacher_controls_manifest.json`: Full 7-arm x 3-seed (21 five-fold runs) V4 DINOv2-S/14 teacher-control evaluation, paired study bootstrap intervals, head-to-head control comparisons, non-GT58 entropy manifest, and exact $n=7$ teacher-vs-student correlations (aggregate only).
- `figures/`
  - `make_figures.py`: Reproduces Figure 1 and Figure 2 directly from the aggregate JSON summaries.
- `protocols/`
  - `CONFIRMATORY_EXPERIMENT_PLAN.md`: Remaining external confirmatory protocol (locked 100 to 200 study MSK specialist holdout and unified single-pipeline 3-fold CoAtNet 5-seed confirmation).
- `PRIVACY_AUDIT.json`: Automated regex audit receipt checking released files for DICOM UID patterns (`1.*`/`2.*` OIDs and `2.25.<int>` UUID-derived UIDs) and secret/key patterns, plus LF-normalized SHA-256 digests for every released file. No study-level CSVs or report text files are included in this release.

## Data availability

The RSNA 2026 Knee Abnormality Detection dataset is governed by the Kaggle competition rules and the RSNA MIRA research-use agreement. Accordingly, this repository contains **no** MRI images, free-text radiology reports, study identifiers, derived study-level labels, or per-study predictions. Student model training scripts and raw study-level teacher-AUC scripts depend on restricted competition file schemas and are not included in this aggregate release. Researchers may obtain the competition data directly from RSNA/Kaggle under the MIRA terms; non-restricted aggregate records are available from the authors on request.

## Reproducing figures from aggregate summaries

```bash
python figures/make_figures.py
```

To re-run the aggregate scripts from sealed cell-level comparison CSVs or training outputs (available only to authorized RSNA dataset holders):

```bash
python analysis/shared_error_analysis.py <reports_root> analysis/shared_error_summary.json
python analysis/harness_comparison.py <reports_root> analysis/harness_comparison.json
python analysis/reviewer_response_diagnostics.py <reports_root> analysis/reviewer_response_diagnostics.json
python analysis/eval_dgx_prompt_ablation.py --train-csv <train_UTF8.csv> --pred-dir <ablation_dir> --output analysis/prompt_ablation_summary.json
python analysis/eval_v4_controls_and_multiseed.py --root <runs_root> --output analysis/v4_controls_20261125_final.json
```
