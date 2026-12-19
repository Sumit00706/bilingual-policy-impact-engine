"""Per-domain metrics for independently annotated policy corpora."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

_REQUIRED_COLUMNS = {"domain", "label", "predicted"}


def evaluate_by_domain(labeled: pd.DataFrame) -> dict[str, Any]:
    """Report macro metrics per domain; never combine unlike label taxonomies."""
    if not isinstance(labeled, pd.DataFrame):
        return {"status": "unavailable", "reason": "input must be a pandas DataFrame", "domains": {}}

    missing = sorted(_REQUIRED_COLUMNS - set(labeled.columns))
    if missing:
        return {
            "status": "unavailable",
            "reason": f"required columns missing: {', '.join(missing)}",
            "domains": {},
        }

    frame = labeled[list(_REQUIRED_COLUMNS)].copy()
    for column in _REQUIRED_COLUMNS:
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    frame = frame[
        frame["domain"].ne("") & frame["label"].ne("") & frame["predicted"].ne("")
    ]
    if frame.empty:
        return {"status": "unavailable", "reason": "no complete labeled rows", "domains": {}}

    reports = {}
    for domain, group in frame.groupby("domain", sort=True):
        labels = sorted(set(group["label"]) | set(group["predicted"]))
        gold = group["label"].tolist()
        predicted = group["predicted"].tolist()
        reports[domain] = {
            "samples": len(group),
            "labels": labels,
            "class_support": group["label"].value_counts().sort_index().to_dict(),
            "macro_precision": round(
                precision_score(gold, predicted, labels=labels, average="macro", zero_division=0), 4
            ),
            "macro_recall": round(
                recall_score(gold, predicted, labels=labels, average="macro", zero_division=0), 4
            ),
            "macro_f1": round(
                f1_score(gold, predicted, labels=labels, average="macro", zero_division=0), 4
            ),
        }

    return {
        "status": "complete",
        "domains": reports,
        "warning": "Metrics apply only to the supplied labeled rows; they are not evidence of production readiness.",
    }
