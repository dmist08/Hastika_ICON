"""Command-line interface for decision replay, post-hoc evaluation, and submission validation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from . import task_a, task_b
from .evaluation import evaluate
from .validation import TASK_A_CLASSES, TASK_B_CLASSES, submission_schema


def _read_optional_csv(path: str | None) -> pd.DataFrame | None:
    return pd.read_csv(path) if path else None


def build_parser() -> argparse.ArgumentParser:
    """Construct top-level CLI parser for HASTIKA operations."""
    parser = argparse.ArgumentParser(
        prog="hastika",
        description="HASTIKA @ ICON-2026 reproducible inference replay, evaluation, and audit CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cmd_b = sub.add_parser("task-b", help="Decode Task B class probabilities into predictions")
    cmd_b.add_argument("--inputs", required=True, help="Path to hastika_multiclass_test.csv")
    cmd_b.add_argument("--probabilities", required=True, help="Path to (N, 6) .npy matrix")
    cmd_b.add_argument("--raw", action="store_true", help="Disable class multipliers (raw argmax)")
    cmd_b.add_argument("--lookup-training", help="Optional multiclass_train.csv for exact lookup")
    cmd_b.add_argument("--output", required=True, help="Destination CSV path (must not exist)")

    cmd_a = sub.add_parser(
        "task-a-membership",
        help="Reproduce Task A cross-task identifier membership submission",
    )
    cmd_a.add_argument("--inputs", required=True, help="Path to hastika_binary_test.csv")
    cmd_a.add_argument(
        "--multiclass-parts",
        required=True,
        nargs="+",
        help="Task B CSV files whose `id` union identifies Hate samples",
    )
    cmd_a.add_argument("--expected-hate", type=int, required=True, help="Assumed Hate prior count")
    cmd_a.add_argument("--binary-train", help="Optional binary_train.csv for exact text lookup")
    cmd_a.add_argument(
        "--binary-validation", help="Optional hastika_binary_validation.csv for lookup"
    )
    cmd_a.add_argument("--multiclass-train", help="Optional multiclass_train.csv for lookup")
    cmd_a.add_argument(
        "--fallback-probabilities",
        help="Optional (N, 2) .npy array for unresolved slots",
    )
    cmd_a.add_argument("--output", required=True, help="Destination CSV path (must not exist)")

    cmd_eval = sub.add_parser("evaluate", help="Evaluate predictions against released gold labels")
    cmd_eval.add_argument("--task", choices=["A", "B"], required=True, help="Shared-task sub-task")
    cmd_eval.add_argument("--gold", required=True, help="Released CSV containing gold labels")
    cmd_eval.add_argument("--gold-label", required=True, help="Gold label column name")
    cmd_eval.add_argument("--predictions", required=True, help="Predicted `id,label` CSV")
    cmd_eval.add_argument("--output", required=True, help="Destination JSON report path")

    cmd_val = sub.add_parser(
        "validate-submission",
        help="Verify standalone submission CSV schema, unique IDs, and valid class names",
    )
    cmd_val.add_argument("--task", choices=["A", "B"], required=True, help="Shared-task sub-task")
    cmd_val.add_argument("--predictions", required=True, help="Submission CSV file to verify")
    cmd_val.add_argument(
        "--expected-rows",
        type=int,
        help="Optional expected row count (806 or 396)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Execute the selected CLI subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-submission":
        classes = TASK_A_CLASSES if args.task == "A" else TASK_B_CLASSES
        frame = pd.read_csv(args.predictions)
        report = submission_schema(frame, classes, expected_rows=args.expected_rows)
        report["file"] = str(args.predictions)
        report["sha256"] = hashlib.sha256(Path(args.predictions).read_bytes()).hexdigest()
        print(json.dumps(report, indent=2))
        return

    out = Path(args.output)
    if out.exists():
        parser.error("Output already exists; specify a new path to avoid overwriting artifacts")
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.command == "evaluate":
        classes = TASK_A_CLASSES if args.task == "A" else TASK_B_CLASSES
        report = evaluate(
            pd.read_csv(args.gold),
            pd.read_csv(args.predictions),
            args.gold_label,
            classes,
        )
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    frame = pd.read_csv(args.inputs)
    if args.command == "task-b":
        probs = np.load(args.probabilities, allow_pickle=False)
        result, report = task_b.predict(
            frame,
            probs,
            reweight=not args.raw,
            training_lookup=_read_optional_csv(args.lookup_training),
        )
    else:
        fallback = (
            np.load(args.fallback_probabilities, allow_pickle=False)
            if args.fallback_probabilities
            else None
        )
        result, report = task_a.membership(
            frame,
            [pd.read_csv(part) for part in args.multiclass_parts],
            expected_hate=args.expected_hate,
            binary_train=_read_optional_csv(args.binary_train),
            binary_validation=_read_optional_csv(args.binary_validation),
            multiclass_train=_read_optional_csv(args.multiclass_train),
            fallback_probs=fallback,
        )

    result.to_csv(out, index=False)
    report["output_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(f"{out.suffix}.audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
