"""Assemble and privacy-audit the public GitHub release folder (zero UIDs, zero report text)."""
from __future__ import annotations

import hashlib
import json
import py_compile
import re
import shutil
from pathlib import Path


def main() -> None:
    rel = Path(__file__).resolve().parent
    paper = rel.parent
    proj = paper.parent

    for d in ("prompts", "rules", "analysis", "figures", "protocols"):
        (rel / d).mkdir(parents=True, exist_ok=True)

    # 1. Extract verbatim prompts (pure instruction strings, zero report text)
    qwen_py = (
        proj
        / "artifacts/reports/2026-08-28_58cases_3model_comparison/11_qwen_low_repeat_rsna58_addendum/qwen_rsna_label_repeat.py"
    ).read_text(encoding="utf-8")
    m = re.search(r"DEFS=r'''(.*?)'''", qwen_py, re.S)
    if not m:
        raise SystemExit("DEFS block not found in qwen_rsna_label_repeat.py")
    (rel / "prompts/qwen38_prompt.txt").write_text(
        "SYSTEM PROMPT:\n"
        'You are a careful research annotator. Return only compact JSON as {"labels":[12 binary integers]} '
        "without explanation or chain-of-thought.\n\n"
        "USER PROMPT (appended before REPORT):\n"
        + m.group(1).strip()
        + "\n",
        encoding="utf-8",
    )

    make_q = (
        proj
        / "artifacts/reports/2026-08-28_58cases_3model_comparison/06_hermes_sol_luna_addendum/make_query.py"
    ).read_text(encoding="utf-8")
    ms = re.search(r"SYSTEM='''(.*?)'''", make_q, re.S)
    mt1 = re.search(r"topology='''(.*?)'''", make_q, re.S)
    mt2 = re.search(r"if arm=='sol_luna':\s*topology='''(.*?)'''", make_q, re.S)
    if not (ms and mt1 and mt2):
        raise SystemExit("Prompt blocks not found in make_query.py")
    (rel / "prompts/luna_and_sol_verify_prompt.txt").write_text(
        "SHARED CLASSIFICATION CONTRACT:\n"
        + ms.group(1).strip()
        + "\n\nLUNA-ONLY TOPOLOGY:\n"
        + mt1.group(1).strip()
        + "\n\nSOL VERIFICATION TOPOLOGY:\n"
        + mt2.group(1).strip()
        + "\n",
        encoding="utf-8",
    )

    shutil.copy2(
        proj
        / "artifacts/reports/2026-08-28_58cases_3model_comparison/07_hermes_actual_harness_addendum/harness_prompt.txt",
        rel / "prompts/sol_orchestrated_harness_prompt.txt",
    )

    # 2. Copy deterministic label rules, analysis code, aggregate JSONs, figure script
    shutil.copy2(proj / "src/weak_labels.py", rel / "rules/weak_labels.py")
    shutil.copy2(
        proj / "artifacts/submission_versions/V4_v1_teacher_factorial/build_teachers.py",
        rel / "rules/build_teachers_v4.py",
    )
    for rel_file in (
        "analysis/shared_error_analysis.py",
        "analysis/shared_error_summary.json",
        "analysis/harness_comparison.py",
        "analysis/harness_comparison.json",
        "analysis/reviewer_response_diagnostics.py",
        "analysis/reviewer_response_diagnostics.json",
        "analysis/run_dgx_prompt_ablation.py",
        "analysis/eval_dgx_prompt_ablation.py",
        "analysis/prompt_ablation_summary.json",
        "analysis/eval_v4_controls_and_multiseed.py",
        "analysis/v4_controls_20261125_final.json",
        "analysis/teacher_controls_manifest.json",
        "figures/make_figures.py",
    ):
        shutil.copy2(paper / rel_file, rel / rel_file)

    # 3. Normalize all text files to LF so working-tree SHA-256 matches Git LF blobs exactly
    for p in sorted(rel.rglob("*")):
        if p.is_dir() or p.name == "PRIVACY_AUDIT.json" or "__pycache__" in p.parts or ".git" in p.parts:
            continue
        raw = p.read_bytes()
        if b"\r\n" in raw:
            p.write_bytes(raw.replace(b"\r\n", b"\n"))

    # 4. Syntax-check every Python file in the release package
    py_files = sorted(rel.rglob("*.py"))
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)

    # 5. Automated privacy & leakage audit across all release files:
    #    catches multi-component OIDs (1.* / 2.*) and UUID-derived DICOM UIDs (2.25.<int>)
    dicom_uid_re = re.compile(r"\b(?:2\.25\.\d{10,}|[12](?:\.\d+){3,})\b")
    secret_re = re.compile(
        r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|BEGIN (?:RSA|OPENSSH) PRIVATE KEY)"
    )
    files_audit: dict[str, dict] = {}
    violations: list[dict] = []
    for p in sorted(rel.rglob("*")):
        if p.is_dir() or p.name == "PRIVACY_AUDIT.json" or "__pycache__" in p.parts or ".git" in p.parts:
            continue
        rel_name = p.relative_to(rel).as_posix()
        data = p.read_bytes()
        text = data.decode("utf-8", errors="replace")
        uids = dicom_uid_re.findall(text)
        secrets = secret_re.findall(text)
        if uids:
            violations.append({"file": rel_name, "kind": "dicom_uid", "count": len(uids)})
        if secrets:
            violations.append({"file": rel_name, "kind": "secret_pattern", "count": len(secrets)})
        files_audit[rel_name] = {
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    audit = {
        "passed": len(violations) == 0,
        "file_count": len(files_audit),
        "py_compile_checked": len(py_files),
        "violations": violations,
        "files": files_audit,
    }
    (rel / "PRIVACY_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    abs_len = len((paper / "ARXIV_ABSTRACT.txt").read_text(encoding="utf-8").strip())
    print(
        json.dumps(
            {
                "privacy_audit_passed": audit["passed"],
                "release_files": audit["file_count"],
                "py_checked": audit["py_compile_checked"],
                "violations": violations,
                "arxiv_abstract_chars": abs_len,
            },
            indent=2,
        )
    )
    if not audit["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
