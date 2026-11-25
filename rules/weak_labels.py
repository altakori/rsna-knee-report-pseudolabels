"""Conservative report-derived weak labels for the RSNA Knee 12 targets.

This module is intentionally selective: a target is labelled only when an
explicit target-specific phrase occurs in a local sentence context.  Missing,
ambiguous, uncertain, conflicting, or unsupported text remains unlabelled.
Gold values (0/1) take precedence over report-derived values.

The patterns are an auditable English baseline.  Reports in other languages
are not inferred from anatomy or translated heuristics; add reviewed aliases
through ``rules`` rather than broadening matching implicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
try:  # Keep single-report extraction usable in lightweight inference images.
    import pandas as pd
except ImportError:  # pragma: no cover - exercised by dependency-free installs
    pd = None  # type: ignore[assignment]

TARGETS: tuple[str, ...] = (
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA",
    "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's",
    "Contusion", "Fracture",
)

# Each expression is deliberately a finding phrase, not a bare anatomy word.
# Alternatives within a target are equivalent explicit positive findings.
_POSITIVE: dict[str, tuple[str, ...]] = {
    "ACL": (r"\b(?:acl|anterior cruciate ligament)\b.{0,35}\b(?:tear|rupture|sprain|injur(?:y|ies))\b",),
    "MCL": (r"\b(?:mcl|medial collateral ligament)\b.{0,35}\b(?:tear|rupture|sprain|injur(?:y|ies))\b",),
    "Medial Meniscus": (r"\bmedial meniscus\b.{0,35}\b(?:tear|root tear|extrusion|injur(?:y|ies))\b",),
    "Lateral Meniscus": (r"\blateral meniscus\b.{0,35}\b(?:tear|root tear|extrusion|injur(?:y|ies))\b",),
    "Medial OA": (r"\b(?:medial compartment|medial tibiofemoral)\b.{0,35}\b(?:osteoarthritis|degenerative|cartilage loss|chondrosis)\b",),
    "Lateral OA": (r"\b(?:lateral compartment|lateral tibiofemoral)\b.{0,35}\b(?:osteoarthritis|degenerative|cartilage loss|chondrosis)\b",),
    "PF OA": (r"\b(?:patellofemoral|patello[- ]femoral)\b.{0,35}\b(?:osteoarthritis|degenerative|cartilage loss|chondrosis)\b",),
    "Effusion": (r"\b(?:joint )?effusion\b", r"\b(?:moderate|large|small) joint fluid\b"),
    "Synovitis": (r"\bsynovitis\b",),
    "Baker's": (r"\b(?:baker(?:'s|s)? cyst|popliteal cyst)\b",),
    "Contusion": (r"\b(?:bone )?contusion\b",),
    "Fracture": (r"\bfracture\b",),
}

# Keep these conservative and local: "no evidence of ACL tear" is negative,
# while "cannot exclude" and "suspicious for" are not labels.
_NEGATION = re.compile(r"\b(?:no|not|without|negative for|absence of|absent|free of)\b", re.I)
_UNCERTAINTY = re.compile(r"\b(?:possible|possibly|may represent|cannot exclude|could represent|疑|疑似|考虑)\b", re.I)
_SENTENCE = re.compile(r"[^.!?;\n]+")

@dataclass(frozen=True)
class WeakLabelResult:
    labels: dict[str, float]
    mask: dict[str, bool]
    evidence: dict[str, tuple[str, ...]]


def _normalise_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def _local_status(sentence: str, match: re.Match[str]) -> int | None:
    """Return 1/0 for explicit positive/negative, None for uncertain."""
    start = match.start()
    # A short preceding window prevents negation in a distant sentence from
    # leaking into the finding, while covering common radiology phrasing.
    prefix = sentence[max(0, start - 90):start]
    if _UNCERTAINTY.search(prefix) or _UNCERTAINTY.search(sentence[match.end():match.end() + 45]):
        return None
    words = list(re.finditer(r"\b[\w'-]+\b", prefix.lower()))
    recent = " ".join(w.group(0) for w in words[-7:])
    return 0 if _NEGATION.search(recent) else 1


def extract_report_labels(report: Any, *, rules: Mapping[str, Sequence[str]] | None = None) -> WeakLabelResult:
    """Extract one selective label vector from a report.

    ``labels`` uses NaN for unmasked targets; ``mask`` is true only for an
    explicit, unambiguous positive or negative statement.  Conflicting
    statements for one target are masked out entirely (fail closed).
    """
    text = _normalise_text(report)
    active = dict(_POSITIVE if rules is None else rules)
    labels = {target: float("nan") for target in TARGETS}
    mask = {target: False for target in TARGETS}
    evidence: dict[str, tuple[str, ...]] = {target: () for target in TARGETS}
    if not text:
        return WeakLabelResult(labels, mask, evidence)

    for target in TARGETS:
        statuses: list[int] = []
        snippets: list[str] = []
        for sentence_match in _SENTENCE.finditer(text):
            sentence = sentence_match.group(0).strip()
            for expression in active.get(target, ()):
                for found in re.finditer(expression, sentence, re.I):
                    status = _local_status(sentence, found)
                    if status is not None:
                        statuses.append(status)
                        snippets.append(sentence[:240])
        if statuses and len(set(statuses)) == 1:
            labels[target] = float(statuses[0])
            mask[target] = True
            evidence[target] = tuple(dict.fromkeys(snippets))
    return WeakLabelResult(labels, mask, evidence)


def _gold_value(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number in (0.0, 1.0):
        return int(number)
    return None


def extract_weak_labels(
    frame: "pd.DataFrame",
    report_col: str = "Report",
    gold_columns: Iterable[str] | None = None,
) -> WeakLabelResult:
    """Extract a DataFrame batch; gold target columns override report labels.

    Returns DataFrames indexed like ``frame``: ``labels`` contains float 0/1/NaN
    and ``mask`` identifies trainable cells. Invalid gold values are ignored,
    never guessed. ``evidence`` is keyed by target and row index.
    """
    if pd is None:
        raise ImportError("extract_weak_labels requires pandas; use extract_report_labels for one report")
    if report_col not in frame.columns:
        raise KeyError(f"missing report column: {report_col}")
    gold = set(gold_columns or ())
    labels = pd.DataFrame(np.nan, index=frame.index, columns=TARGETS, dtype=float)
    mask = pd.DataFrame(False, index=frame.index, columns=TARGETS, dtype=bool)
    evidence: dict[str, dict[Any, tuple[str, ...]]] = {target: {} for target in TARGETS}
    for index, row in frame.iterrows():
        result = extract_report_labels(row[report_col])
        for target in TARGETS:
            value = _gold_value(row[target]) if target in gold and target in frame.columns else None
            if value is not None:
                result_value, result_mask = value, True
                result_evidence = ("gold",)
            else:
                result_value, result_mask = result.labels[target], result.mask[target]
                result_evidence = result.evidence[target]
            labels.at[index, target] = result_value
            mask.at[index, target] = result_mask
            if result_evidence:
                evidence[target][index] = result_evidence
    return WeakLabelResult(labels, mask, evidence)
