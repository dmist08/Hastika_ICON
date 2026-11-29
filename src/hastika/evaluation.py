"""ID-aligned competition metrics computed over an explicit, fixed label universe."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .validation import inputs


def evaluate(
    gold: pd.DataFrame,
    predicted: pd.DataFrame,
    gold_label: str,
    classes: Sequence[str],
) -> dict[str, object]:
    """Compute Macro-F1, accuracy, confusion matrix, and per-class report aligned by `id`."""
    inputs(gold, text=False)
    inputs(predicted, text=False)
    if gold_label not in gold or "label" not in predicted:
        raise ValueError("Missing gold or prediction label column")
    if set(gold["id"]) != set(predicted["id"]):
        raise ValueError("Gold and predicted ID sets differ")
    if gold[gold_label].isna().any() or predicted["label"].isna().any():
        raise ValueError("Missing evaluation labels")

    allowed = set(classes)
    if not set(gold[gold_label]).issubset(allowed) or not set(predicted["label"]).issubset(allowed):
        raise ValueError("Invalid evaluation label outside allowed class set")

    aligned = predicted.set_index("id").loc[gold["id"], "label"].to_numpy()
    true = gold[gold_label].to_numpy()
    labels_list = list(classes)

    return {
        "n": int(len(gold)),
        "classes": labels_list,
        "macro_f1": float(
            f1_score(true, aligned, labels=labels_list, average="macro", zero_division=0)
        ),
        "accuracy": float(accuracy_score(true, aligned)),
        "confusion_matrix": confusion_matrix(true, aligned, labels=labels_list).tolist(),
        "classification_report": classification_report(
            true, aligned, labels=labels_list, output_dict=True, zero_division=0
        ),
    }
