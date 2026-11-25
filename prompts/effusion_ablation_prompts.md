# Effusion and Forced-Binary Prompt Ablation Templates

Designed to separate true report-to-image divergence from prompt severity definitions and forced-binary discretization (addressing the 15/58 shared Effusion false positives and 92/696 shared errors observed on GT58).

## Variant A: Strict Pathological Effusion Prompt (Binary)

Replace only the `Effusion` definition line in `qwen38_prompt.txt` (keeping all other 11 definitions, schema, model, temperature=0, and blind inputs identical):

- **Original Qwen wording:**
  `Effusion: current intra-articular effusion, including definite small effusion. Exclude physiologic/no significant fluid, bursitis, extra-articular collections, or Baker cyst alone.`
- **Ablation A (exclude trace/small/mild fluid):**
  `Effusion: current moderate or large pathologic intra-articular joint effusion. Exclude physiologic, trace, minimal, tiny, small, or mild joint fluid, bursitis, extra-articular collections, or Baker cyst alone.`

## Variant B: Graded Three-Level Severity Schema (Non-Binary)

Replace forced-binary `{0, 1}` with an explicit three-level ordinal code `{0, 1, 2}` per finding:
- `0`: explicitly absent or not mentioned (or purely physiological/trace fluid for Effusion).
- `1`: trace, small, mild, possible, or equivocal finding in the report.
- `2`: definite moderate-to-large or unambiguous current pathological finding.

Evaluation plan on blinded reports (before joining GT58 or a new 100 to 200 study specialist holdout):
1. Compute continuous macro ROC-AUC directly on `{0, 1, 2}` (threshold-free).
2. Compare operating points `>= 1` vs. `>= 2` on Effusion, MCL, Synovitis, and all 12 findings using exact McNemar tests and specificity/sensitivity trade-offs.
3. Measure how many of the 15 shared Effusion false positives shift from `2` to `1` or `0`, quantifying the prompt-induced fraction versus irreducible report-to-image disagreement.
