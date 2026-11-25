#!/usr/bin/env python3
"""Blind 3-arm prompt ablation on RSNA GT58 using live local DGX DeepSeek-V4.1-Flash-1017.

Reads blinded JSONL records ({StudyInstanceUID, Report}) from stdin (zero report text persisted or logged).
Runs three prompt conditions on the exact same 58 blinded reports:
  1. baseline_qwen:   exact verbatim Qwen3.8 prompt (includes 'definite small effusion')
  2. strict_effusion: identical except Effusion excludes trace/minimal/tiny/small/mild fluid
  3. graded_3level:   ordinal {0=absent/physiologic, 1=trace/small/mild/uncertain, 2=definite moderate/large/pathologic}

Supports incremental per-study resume via {arm}_audit.jsonl and never prints report text.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import hashlib
import json
import re
import sys
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

LABELS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]

BASELINE_QWEN = r"""Read the complete knee imaging Report independently. Output exactly 12 binary labels in this fixed order:
[ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture].
A bit is 1 only when that named CURRENT finding is more likely present than absent; otherwise 0. Resolve grammatical negation, uncertainty, anatomy, temporality, postoperative state, findings versus impression, and contradictions. Never infer from UID or prevalence.
ACL/MCL: current tear, partial tear, sprain, or traumatic disruption. Exclude intact ligament, degeneration/history/reconstruction alone; graft is positive only if currently injured/failed/re-torn.
Menisci: current tear, including stated recurrent/residual tear. Exclude degeneration not reaching surface, fraying/extrusion/postoperative morphology/history alone.
Medial/Lateral OA: compartment-specific tibiofemoral OA/DJD. Exclude isolated meniscal disease or focal cartilage/chondromalacia alone and do not transfer across compartments.
PF OA: patellofemoral arthrosis. Isolated focal cartilage defect/fissure or chondromalacia alone is not automatically OA.
Effusion: current intra-articular effusion, including definite small effusion. Exclude physiologic/no significant fluid, bursitis, extra-articular collections, or Baker cyst alone.
Synovitis: current synovial inflammation/hypertrophy/proliferation. Effusion or debris alone is insufficient.
Baker's: current Baker/popliteal cyst including rupture/leak. Exclude other posterior masses/bursae, history alone, or explicit absence.
Contusion: current traumatic bone contusion/bruise. Exclude nonspecific/reactive/degenerative/stress/tumor/infection marrow edema and fracture-only edema.
Fracture: current acute/active fracture including osteochondral fracture. Exclude absent, healed/old/history/deformity/osteotomy/hardware, stress reaction, or contusion alone.
Possible/equivocal findings remain 1 only if more likely present than absent. Not mentioned is 0."""

STRICT_EFFUSION = BASELINE_QWEN.replace(
    "Effusion: current intra-articular effusion, including definite small effusion. Exclude physiologic/no significant fluid, bursitis, extra-articular collections, or Baker cyst alone.",
    "Effusion: current moderate or large pathologic intra-articular joint effusion. Exclude physiologic, trace, minimal, tiny, small, or mild joint fluid, bursitis, extra-articular collections, or Baker cyst alone.",
)
assert STRICT_EFFUSION != BASELINE_QWEN

GRADED_3LEVEL = r"""Read the complete knee imaging Report independently. Output exactly 12 ordinal severity integers in {0, 1, 2} in this fixed order:
[ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture].
Use this 3-level scale for every finding:
- 0 = explicitly absent, not mentioned, historical/healed only, or purely physiologic/normal fluid.
- 1 = trace, minimal, tiny, small, mild, borderline, possible, or equivocal current finding.
- 2 = definite moderate-to-large or unambiguous current pathological finding.
Resolve grammatical negation, uncertainty, anatomy, temporality, postoperative state, findings versus impression, and contradictions. Never infer from UID or prevalence.
ACL/MCL: current tear, partial tear, sprain, or traumatic disruption (1=mild/low-grade sprain or possible; 2=definite partial/complete tear or high-grade injury).
Menisci: current meniscal tear (1=possible/equivocal/subtle tear; 2=definite tear). Exclude isolated degeneration/fraying/extrusion alone (0).
Medial/Lateral OA: compartment-specific tibiofemoral OA/DJD (1=mild/early or possible OA; 2=definite moderate/severe OA).
PF OA: patellofemoral OA/arthrosis (1=mild/early or possible; 2=definite moderate/severe).
Effusion: intra-articular joint effusion (0=none/physiologic; 1=trace, minimal, tiny, small, or mild effusion; 2=moderate or large pathologic effusion). Exclude bursitis or Baker cyst alone.
Synovitis: synovial inflammation/hypertrophy/proliferation (1=mild/possible; 2=definite). Effusion alone is 0.
Baker's: Baker/popliteal cyst (1=small/tiny/possible; 2=definite moderate/large or ruptured).
Contusion: traumatic bone contusion/bruise (1=mild/possible/subtle; 2=definite bone contusion). Exclude degenerative/non-traumatic edema (0).
Fracture: acute/active fracture including osteochondral fracture (1=possible/subtle/nondisplaced/equivocal; 2=definite acute fracture). Exclude healed/old fracture (0)."""

ARMS = {
    "baseline_qwen": (BASELINE_QWEN, (0, 1), 'Return only compact JSON as {"labels":[12 binary integers]} without explanation.'),
    "strict_effusion": (STRICT_EFFUSION, (0, 1), 'Return only compact JSON as {"labels":[12 binary integers]} without explanation.'),
    "graded_3level": (GRADED_3LEVEL, (0, 1, 2), 'Return only compact JSON as {"labels":[12 integers each in 0, 1, or 2]} without explanation.'),
}


def extract_labels(text: str, allowed: tuple[int, ...]) -> list[int]:
    matches = list(re.finditer(r'\{\s*"labels"\s*:\s*\[[^\]]+\]\s*\}', text.strip(), re.S))
    if not matches:
        raise ValueError("labels JSON not found")
    obj = json.loads(matches[-1].group(0))
    arr = obj.get("labels")
    if not isinstance(arr, list) or len(arr) != 12 or any(v not in allowed for v in arr):
        raise ValueError(f"invalid labels len={len(arr) if isinstance(arr, list) else -1}")
    return [int(v) for v in arr]


def call_one(case: dict, arm: str, url: str, model: str, timeout: int) -> tuple[str, list[int], dict]:
    prompt_body, allowed, sys_tail = ARMS[arm]
    budgets = [8192, 16384, 24576, 24576]
    last_err = ""
    for attempt, max_tok in enumerate(budgets, 1):
        t0 = time.time()
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": f"You are a careful research annotator. Keep reasoning concise. {sys_tail}"},
                {"role": "user", "content": prompt_body + "\n\nREPORT:\n" + case["Report"]},
            ],
            "temperature": 0,
            "max_tokens": max_tok,
        }
        try:
            req = Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choice = body["choices"][0]
            finish = choice.get("finish_reason")
            msg = choice["message"]
            content = msg.get("content") or ""
            if not content and msg.get("reasoning_content"):
                content = msg["reasoning_content"]
            labels = extract_labels(content, allowed)
            meta = {
                "StudyInstanceUID": case["StudyInstanceUID"],
                "report_sha256": hashlib.sha256(case["Report"].encode("utf-8")).hexdigest(),
                "attempt": attempt,
                "max_tokens": max_tok,
                "finish_reason": finish,
                "wall_s": round(time.time() - t0, 3),
                "usage": body.get("usage", {}),
                "labels": labels,
            }
            return case["StudyInstanceUID"], labels, meta
        except Exception as exc:
            last_err = f"{type(exc).__name__}(attempt={attempt},max_tok={max_tok}): {exc}"
            time.sleep(min(4, attempt))
    raise RuntimeError(f"arm={arm} failed after retries: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8893/v1/chat/completions")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--arms", nargs="+", default=["baseline_qwen", "strict_effusion", "graded_3level"])
    args = ap.parse_args()

    raw_lines = [line for line in sys.stdin if line.strip()]
    raw_bytes = ("\n".join(x.rstrip("\r\n") for x in raw_lines) + "\n").encode("utf-8")
    input_sha = hashlib.sha256(raw_bytes).hexdigest()
    cases = [json.loads(x) for x in raw_lines]
    if len(cases) != 58 or len({c["StudyInstanceUID"] for c in cases}) != 58:
        raise SystemExit(f"expected 58 unique cases, got {len(cases)}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": args.model,
        "endpoint": args.url,
        "temperature": 0,
        "rows": len(cases),
        "blind_input_sha256": input_sha,
        "raw_reports_persisted": False,
        "arms": {},
    }

    for arm in args.arms:
        t_arm = time.time()
        audit_jsonl = args.outdir / f"{arm}_audit.jsonl"
        results: dict[str, list[int]] = {}
        metas_by_uid: dict[str, dict] = {}
        if audit_jsonl.exists():
            for line in audit_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                results[rec["StudyInstanceUID"]] = rec["labels"]
                metas_by_uid[rec["StudyInstanceUID"]] = rec

        todo = [c for c in cases if c["StudyInstanceUID"] not in results]
        print(f"[{arm}] starting: {len(results)} cached, {len(todo)} remaining", file=sys.stderr, flush=True)
        errors: list[str] = []
        lock = threading.Lock()
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(call_one, c, arm, args.url, args.model, args.timeout): c["StudyInstanceUID"] for c in todo}
            for fut in cf.as_completed(futs):
                try:
                    uid, labels, meta = fut.result()
                    with lock:
                        results[uid] = labels
                        metas_by_uid[uid] = meta
                        with audit_jsonl.open("a", encoding="utf-8") as af:
                            af.write(json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n")
                            af.flush()
                        done_n = len(results)
                    if done_n % 15 == 0 or done_n == len(cases):
                        print(f"[{arm}] {done_n}/{len(cases)} done ({round(time.time() - t_arm, 1)}s)", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append(str(exc))
                    print(f"[{arm}] ERROR: {exc}", file=sys.stderr, flush=True)
        if errors or len(results) != len(cases):
            raise SystemExit(f"arm {arm} incomplete: {len(results)}/{len(cases)} errors={len(errors)}")

        pred_csv = args.outdir / f"{arm}_predictions.csv"
        with pred_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["StudyInstanceUID"] + LABELS)
            for c in cases:
                w.writerow([c["StudyInstanceUID"]] + results[c["StudyInstanceUID"]])
        metas = [metas_by_uid[c["StudyInstanceUID"]] for c in cases]
        manifest["arms"][arm] = {
            "prompt_sha256": hashlib.sha256(ARMS[arm][0].encode("utf-8")).hexdigest(),
            "predictions_csv": pred_csv.name,
            "predictions_sha256": hashlib.sha256(pred_csv.read_bytes()).hexdigest(),
            "audit_sha256": hashlib.sha256(audit_jsonl.read_bytes()).hexdigest(),
            "wall_s": round(time.time() - t_arm, 2),
            "mean_req_s": round(sum(m["wall_s"] for m in metas) / len(metas), 2),
            "prompt_tokens_sum": sum(m.get("usage", {}).get("prompt_tokens", 0) for m in metas),
            "completion_tokens_sum": sum(m.get("usage", {}).get("completion_tokens", 0) for m in metas),
        }

    (args.outdir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
