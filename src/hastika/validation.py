"""Strict validation utilities for inputs, probabilities, predictions, and checkpoints."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

TASK_A_CLASSES: list[str] = ["Non-Hate", "Hate"]
TASK_B_CLASSES: list[str] = [
    "Gender",
    "Geo-political",
    "Others",
    "Political",
    "Religion",
    "Violence",
]


def checkpoint_paths(paths: Sequence[str | Path], expected_folds: int = 5) -> list[Path]:
    """Verify exact fold checkpoint count and readability before loading model resources."""
    if len(paths) != expected_folds:
        raise ValueError(f"Exactly {expected_folds} fold checkpoints are required")
    checked = [Path(p).expanduser().resolve() for p in paths]
    for path in checked:
        if not path.is_file():
            raise ValueError(f"Checkpoint file is missing: {path}")
        try:
            with path.open("rb") as stream:
                stream.read(0)
        except OSError as exc:
            raise ValueError(f"Checkpoint file is not readable: {path}") from exc
    return checked


def inputs(frame: pd.DataFrame, text: bool = True) -> pd.DataFrame:
    """Validate identifier uniqueness, integer-valued IDs, and optional comment text."""
    required = {"id", "Comment"} if text else {"id"}
    if not required.issubset(frame.columns):
        missing = sorted(required - set(frame.columns))
        raise ValueError(f"Missing required columns: {missing}")
    if frame.empty or frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError("Input IDs must be nonempty, unique, and nonmissing")
    if text and frame["Comment"].isna().any():
        raise ValueError("Comments must not be missing")

    numeric = pd.to_numeric(frame["id"], errors="coerce")
    if (
        numeric.isna().any()
        or not np.isfinite(numeric).all()
        or not np.equal(numeric, np.floor(numeric)).all()
    ):
        raise ValueError("IDs must be integer-valued")
    if numeric.duplicated().any():
        raise ValueError("Input IDs must remain unique after numeric normalization")
    return frame


def probabilities(array: np.ndarray, n: int, k: int) -> np.ndarray:
    """Validate 2D probability simplex array shape, finiteness, bounds, and row sums."""
    p = np.asarray(array)
    if p.shape != (n, k) or not np.issubdtype(p.dtype, np.number) or np.iscomplexobj(p):
        raise ValueError(f"Expected numeric probability shape {(n, k)}, got {p.shape}")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    # AMP float16 softmax inference can accumulate small row-sum rounding drift.
    if not np.allclose(p.sum(axis=1), 1.0, atol=0.003, rtol=0.0):
        raise ValueError("Probability rows do not sum approximately to one")
    return p


def predictions(
    frame: pd.DataFrame,
    expected_ids: Iterable[int],
    classes: Sequence[str],
) -> pd.DataFrame:
    """Validate `id,label` schema, exact ID alignment/order, and class vocabulary."""
    if list(frame.columns) != ["id", "label"]:
        raise ValueError("Prediction columns must be exactly ['id', 'label']")
    inputs(frame, text=False)
    if list(frame["id"]) != list(expected_ids):
        raise ValueError("Prediction IDs or row order differ from input")
    if frame["label"].isna().any() or not set(frame["label"]).issubset(classes):
        raise ValueError("Missing or invalid prediction label")
    return frame


def submission_schema(
    frame: pd.DataFrame,
    classes: Sequence[str],
    expected_rows: int | None = None,
) -> dict[str, object]:
    """Validate a standalone submission CSV without requiring the original test file."""
    if list(frame.columns) != ["id", "label"]:
        raise ValueError("Submission columns must be exactly ['id', 'label']")
    inputs(frame, text=False)
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(frame)}")
    if frame["label"].isna().any() or not set(frame["label"]).issubset(classes):
        invalid = sorted(set(frame["label"].dropna()) - set(classes))
        raise ValueError(f"Missing or invalid submission labels: {invalid}")
    counts = {str(k): int(v) for k, v in frame["label"].value_counts().items()}
    return {
        "rows": int(len(frame)),
        "valid_schema": True,
        "label_distribution": counts,
    }
