"""Task B post-inference decision multipliers and normalized training-text lookup."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import normalize_lookup
from .validation import TASK_B_CLASSES, inputs, predictions, probabilities

# Multiplier vector optimized on pooled 3,554 OOF probabilities via differential evolution
# Class order matches TASK_B_CLASSES: Gender, Geo-political, Others, Political, Religion, Violence.
HISTORICAL_MULTIPLIERS = np.array([1.0, 0.8393, 1.0406, 0.7541, 0.7202, 1.4249], dtype=np.float64)


def predict(
    frame: pd.DataFrame,
    probs: np.ndarray,
    *,
    reweight: bool = True,
    training_lookup: pd.DataFrame | None = None,
    multipliers: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Decode Task B class probabilities with optional multipliers and exact training lookup."""
    inputs(frame)
    p = probabilities(probs, len(frame), len(TASK_B_CLASSES))

    if multipliers is not None:
        weights = np.asarray(multipliers, dtype=np.float64)
        if weights.shape != (len(TASK_B_CLASSES),):
            raise ValueError(f"Expected {len(TASK_B_CLASSES)} class multipliers")
    elif reweight:
        weights = HISTORICAL_MULTIPLIERS
    else:
        weights = np.ones(len(TASK_B_CLASSES), dtype=np.float64)

    class_array = np.asarray(TASK_B_CLASSES)
    labels = class_array[(p * weights).argmax(axis=1)].tolist()

    matched: list[int] = []
    changed: list[int] = []
    conflicts: list[int] = []

    if training_lookup is not None:
        inputs(training_lookup)
        if "Hate Category" not in training_lookup:
            raise ValueError("Lookup source requires 'Hate Category' column")
        if not set(training_lookup["Hate Category"]).issubset(TASK_B_CLASSES):
            raise ValueError("Invalid label found in training lookup source")

        lookup: dict[str, str] = {}
        for _, row in training_lookup.iterrows():
            key = normalize_lookup(row["Comment"])
            value = str(row["Hate Category"])
            if key in lookup and lookup[key] != value:
                conflicts.append(int(row["id"]))
            # Preserve historical last-row-wins collision behavior while logging conflicts.
            lookup[key] = value

        for idx, (_, row) in enumerate(frame.iterrows()):
            key = normalize_lookup(row["Comment"])
            if key in lookup:
                matched.append(int(row["id"]))
                if labels[idx] != lookup[key]:
                    changed.append(int(row["id"]))
                labels[idx] = lookup[key]

    result = pd.DataFrame({"id": frame["id"].to_numpy(), "label": labels})
    predictions(result, frame["id"], TASK_B_CLASSES)

    report: dict[str, object] = {
        "class_order": TASK_B_CLASSES,
        "reweight": bool(reweight),
        "multipliers": weights.tolist(),
        "lookup_match_ids": matched,
        "lookup_changed_ids": changed,
        "lookup_conflict_source_ids": conflicts,
        "lookup_policy": "last_row_wins",
    }
    return result, report
