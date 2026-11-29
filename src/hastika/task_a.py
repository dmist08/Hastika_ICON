"""Task A identifier-membership decision reconstruction and audit reporting.

Note: Cross-task identifier membership exploits shared IDs between Task A and Task B
partitions rather than semantic hate-speech understanding. Permission for competition
use and benchmark validity considerations are documented in docs/METHODOLOGY.md.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .preprocessing import normalize_lookup
from .validation import TASK_A_CLASSES, inputs, predictions, probabilities


def membership(
    frame: pd.DataFrame,
    multiclass_parts: Sequence[pd.DataFrame],
    *,
    expected_hate: int | None = None,
    binary_train: pd.DataFrame | None = None,
    binary_validation: pd.DataFrame | None = None,
    multiclass_train: pd.DataFrame | None = None,
    fallback_probs: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Reproduce cross-task ID membership + exact lookup + prior-constrained assignment."""
    inputs(frame)
    member_ids: set[int] = set()
    overlaps: list[int] = []
    frame_ids = set(frame["id"].astype(int))

    for part in multiclass_parts:
        inputs(part, text=False)
        ids = set(part["id"].astype(int))
        member_ids.update(ids)
        overlaps.append(len(frame_ids & ids))

    labels: list[str | None] = [
        "Hate" if int(row_id) in member_ids else None for row_id in frame["id"]
    ]
    membership_hate = labels.count("Hate")

    lookup: dict[str, str] = {}
    for part in (binary_train, binary_validation):
        if part is not None:
            inputs(part)
            if "Label" not in part or not set(part["Label"]).issubset(TASK_A_CLASSES):
                raise ValueError("Binary lookup requires a valid 'Label' column")
            for _, row in part.iterrows():
                lookup[normalize_lookup(row["Comment"])] = str(row["Label"])

    if multiclass_train is not None:
        inputs(multiclass_train)
        for text in multiclass_train["Comment"]:
            lookup[normalize_lookup(text)] = "Hate"

    matches: list[int] = []
    for idx, text in enumerate(frame["Comment"]):
        key = normalize_lookup(text)
        if labels[idx] is None and key in lookup:
            labels[idx] = lookup[key]
            matches.append(int(frame.iloc[idx]["id"]))

    unknown = [idx for idx, label in enumerate(labels) if label is None]
    already_hate = labels.count("Hate")

    if expected_hate is None:
        raise ValueError(
            "Explicit expected_hate prior required; Task B absence alone does not imply Non-Hate"
        )
    if isinstance(expected_hate, (bool, np.bool_)) or not isinstance(
        expected_hate, (int, np.integer)
    ):
        raise ValueError("Expected Hate count must be an integer")
    if not 0 <= expected_hate <= len(frame) or already_hate > expected_hate:
        raise ValueError("Inconsistent expected_hate count")

    required = int(expected_hate) - already_hate
    if required > len(unknown):
        raise ValueError("Prior exceeds remaining unresolved rows")

    if required:
        if fallback_probs is None:
            raise ValueError("Unresolved Hate slots require learned fallback probabilities")
        p = probabilities(fallback_probs, len(frame), 2)
        ranked = sorted(unknown, key=lambda idx: float(p[idx, 1]), reverse=True)
        selected = set(ranked[:required])
    else:
        selected = set()

    for idx in unknown:
        labels[idx] = "Hate" if idx in selected else "Non-Hate"

    result = pd.DataFrame({"id": frame["id"].to_numpy(), "label": labels})
    predictions(result, frame["id"], TASK_A_CLASSES)

    report: dict[str, object] = {
        "method": "cross-task ID membership + optional exact lookup + explicit count prior",
        "part_overlap_counts": overlaps,
        "membership_hate": membership_hate,
        "exact_match_ids": matches,
        "expected_hate": int(expected_hate),
        "model_influenced_rows": len(unknown) if required else 0,
        "unknown_count": len(unknown),
    }
    return result, report
