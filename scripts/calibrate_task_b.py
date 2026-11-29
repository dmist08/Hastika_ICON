"""Post-hoc calibration and conditional 5-fold cross-fit audit on Task B OOF predictions.

This diagnostic evaluates differential-evolution class multipliers on frozen out-of-fold
probabilities. Because checkpoint selection already depended on fold validation labels,
conditional cross-fit does not constitute nested end-to-end model validation. Final test
labels or test probabilities are never read by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from hastika.task_b import HISTORICAL_MULTIPLIERS
from hastika.validation import TASK_B_CLASSES, inputs, probabilities


def macro_f1_fast(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fast 6-class Macro-F1 calculation used inside the DE optimizer loop."""
    n_classes = len(TASK_B_CLASSES)
    cm = np.bincount(n_classes * y_true + y_pred, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes
    )
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    per_class = np.divide(2.0 * cm.diagonal(), denom, out=np.zeros(n_classes), where=denom > 0)
    return float(per_class.mean())


def compute_summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Compute standard Macro-F1, accuracy, confusion matrix, and per-class report."""
    labels = list(range(len(TASK_B_CLASSES)))
    macro = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "macro_f1": float(macro),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=TASK_B_CLASSES,
            output_dict=True,
            zero_division=0,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Task B OOF multiplier optimization and 5-fold cross-fit diagnostic."
    )
    parser.add_argument("--train", required=True, help="Path to multiclass_train.csv (3,159 rows)")
    parser.add_argument(
        "--development", required=True, help="Path to hastika_multiclass_validation.csv (395 rows)"
    )
    parser.add_argument("--oof", required=True, help="Path to frozen (3554, 6) OOF probs .npy")
    parser.add_argument("--output", required=True, help="Destination JSON report path")
    args = parser.parse_args()

    out = Path(args.output)
    if out.exists():
        parser.error("Output already exists; specify a new path")

    train_df = inputs(pd.read_csv(args.train))
    dev_df = inputs(pd.read_csv(args.development))
    combined = pd.concat([train_df, dev_df], ignore_index=True)

    if (len(train_df), len(dev_df)) != (3159, 395):
        parser.error("Expected historical Task B pool sizes (3159, 395), not test labels")
    if not set(combined["Hate Category"]).issubset(TASK_B_CLASSES):
        parser.error("Invalid Hate Category values found")

    class_to_idx = {label: idx for idx, label in enumerate(TASK_B_CLASSES)}
    y = combined["Hate Category"].map(class_to_idx).to_numpy()
    oof_probs = probabilities(
        np.load(args.oof, allow_pickle=False), len(y), len(TASK_B_CLASSES)
    )

    bounds = [(0.1, 5.0)] * len(TASK_B_CLASSES)
    crossfit_preds = np.empty(len(y), dtype=int)
    folds_report: list[dict[str, object]] = []

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    for fold_idx, (fit_idx, eval_idx) in enumerate(skf.split(oof_probs, y)):
        fit_y = y[fit_idx]
        fit_p = oof_probs[fit_idx]
        result = differential_evolution(
            lambda w, target=fit_y, probs=fit_p: -macro_f1_fast(target, (probs * w).argmax(axis=1)),
            bounds,
            seed=42,
            maxiter=50,
            popsize=15,
            workers=1,
        )
        crossfit_preds[eval_idx] = (oof_probs[eval_idx] * result.x).argmax(axis=1)
        folds_report.append(
            {
                "fold": fold_idx,
                "n_fit": int(len(fit_idx)),
                "n_evaluate": int(len(eval_idx)),
                "weights": result.x.tolist(),
                "fit_objective": float(-result.fun),
                "evaluate": compute_summary_metrics(y[eval_idx], crossfit_preds[eval_idx]),
            }
        )

    full_de = differential_evolution(
        lambda w: -f1_score(y, (oof_probs * w).argmax(axis=1), average="macro"),
        bounds,
        seed=42,
        maxiter=50,
        popsize=15,
    )

    report = {
        "protocol": (
            "Conditional calibration-only diagnostic on frozen OOF predictions; "
            "not unbiased end-to-end validation"
        ),
        "classes": TASK_B_CLASSES,
        "raw": compute_summary_metrics(y, oof_probs.argmax(axis=1)),
        "historical_resubstitution": compute_summary_metrics(
            y, (oof_probs * HISTORICAL_MULTIPLIERS).argmax(axis=1)
        ),
        "new_crossfit": compute_summary_metrics(y, crossfit_preds),
        "full_de_objective": float(-full_de.fun),
        "full_de_weights": full_de.x.tolist(),
        "folds": folds_report,
        "source_sha256": {
            key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for key, path in (
                ("train", args.train),
                ("development", args.development),
                ("oof", args.oof),
            )
        },
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {
        key: report[key]["macro_f1"]
        for key in ("raw", "historical_resubstitution", "new_crossfit")
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
