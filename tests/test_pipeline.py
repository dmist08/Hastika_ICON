"""Unit, CLI integration, config parity, and submission verification tests."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from hastika import cli, task_a, task_b
from hastika.evaluation import evaluate
from hastika.preprocessing import clean_text, normalize_lookup
from hastika.validation import (
    TASK_A_CLASSES,
    TASK_B_CLASSES,
    checkpoint_paths,
    inputs,
    probabilities,
    submission_schema,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame({"id": [20, 10], "Comment": ["Same TEXT", "Unseen"]})

    def test_class_order_and_config_parity(self) -> None:
        frame = pd.DataFrame({"id": range(6), "Comment": ["x"] * 6})
        pred, _ = task_b.predict(frame, np.eye(6), reweight=False)
        self.assertEqual(pred["label"].tolist(), TASK_B_CLASSES)

        cfg = json.loads((REPO_ROOT / "configs" / "task_b.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["class_order"], TASK_B_CLASSES)
        np.testing.assert_allclose(cfg["multipliers"], task_b.HISTORICAL_MULTIPLIERS)

    def test_reweight_changes_decision(self) -> None:
        p = np.array([[0.30, 0.05, 0.10, 0.10, 0.10, 0.35], [0.40, 0.10, 0.10, 0.10, 0.10, 0.20]])
        raw, _ = task_b.predict(self.frame, p, reweight=False)
        weighted, _ = task_b.predict(self.frame, p)
        self.assertEqual(raw["label"].tolist(), ["Violence", "Gender"])
        self.assertEqual(weighted["label"].tolist(), ["Violence", "Gender"])

        p[1] = [0.32, 0.08, 0.10, 0.10, 0.10, 0.30]
        weighted, _ = task_b.predict(self.frame, p)
        self.assertEqual(weighted["label"].tolist(), ["Violence", "Violence"])

    def test_lookup_and_change_accounting(self) -> None:
        train = pd.DataFrame(
            {"id": [1], "Comment": ["  SAME   text "], "Hate Category": ["Others"]}
        )
        pred, report = task_b.predict(
            self.frame, np.array([[1, 0, 0, 0, 0, 0]] * 2), training_lookup=train
        )
        self.assertEqual(pred["label"].tolist(), ["Others", "Gender"])
        self.assertEqual(report["lookup_match_ids"], [20])
        self.assertEqual(report["lookup_changed_ids"], [20])

    def test_lookup_historical_conflicts_are_explicit(self) -> None:
        train = pd.DataFrame(
            {
                "id": [1, 2],
                "Comment": ["Same text", "same TEXT"],
                "Hate Category": ["Gender", "Others"],
            }
        )
        pred, report = task_b.predict(
            self.frame, np.array([[1, 0, 0, 0, 0, 0]] * 2), training_lookup=train
        )
        self.assertEqual(pred["label"].iloc[0], "Others")
        self.assertEqual(report["lookup_conflict_source_ids"], [2])

    def test_missing_duplicate_and_noninteger_ids(self) -> None:
        for bad_ids in ([1, 1], [1, None], [1, 1.2], [1, np.inf], ["1", 1]):
            with self.assertRaises(ValueError):
                inputs(pd.DataFrame({"id": bad_ids, "Comment": ["x", "y"]}))

    def test_invalid_probabilities(self) -> None:
        bad_arrays = [
            np.zeros((2, 6)),
            np.ones((2, 5)),
            np.full((2, 6), np.nan),
            -np.ones((2, 6)),
            np.ones((2, 6), dtype=complex),
        ]
        for arr in bad_arrays:
            with self.assertRaises(ValueError):
                probabilities(arr, 2, 6)

    def test_amp_roundoff_allowed(self) -> None:
        arr = np.full((2, 6), 1.0 / 6.0 + 0.00001)
        self.assertEqual(probabilities(arr, 2, 6).shape, (2, 6))

    def test_membership_requires_explicit_prior(self) -> None:
        with self.assertRaises(ValueError):
            task_a.membership(self.frame, [pd.DataFrame({"id": [20]})])

    def test_membership_zero_model_influence(self) -> None:
        pred, report = task_a.membership(
            self.frame, [pd.DataFrame({"id": [20]})], expected_hate=1
        )
        self.assertEqual(pred["label"].tolist(), ["Hate", "Non-Hate"])
        self.assertEqual(report["model_influenced_rows"], 0)

    def test_inconsistent_prior_rejected(self) -> None:
        with self.assertRaises(ValueError):
            task_a.membership(self.frame, [pd.DataFrame({"id": [20, 10]})], expected_hate=1)
        for bad_prior in (1.5, True):
            with self.assertRaises(ValueError):
                task_a.membership(
                    self.frame, [pd.DataFrame({"id": [20]})], expected_hate=bad_prior
                )

    def test_checkpoint_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                checkpoint_paths([Path(directory) / str(i) for i in range(5)])
            paths = [Path(directory) / f"fold_{i}.pt" for i in range(5)]
            for path in paths:
                path.write_bytes(b"synthetic fixture")
            self.assertEqual(checkpoint_paths(paths), [p.resolve() for p in paths])
        with self.assertRaises(ValueError):
            checkpoint_paths([])

    def test_unresolved_slots_require_fallback_probabilities(self) -> None:
        with self.assertRaises(ValueError):
            task_a.membership(self.frame, [pd.DataFrame({"id": [99]})], expected_hate=1)

    def test_gold_is_id_aligned(self) -> None:
        gold = pd.DataFrame({"id": [10, 20], "gold": ["Hate", "Non-Hate"]})
        pred = pd.DataFrame({"id": [20, 10], "label": ["Non-Hate", "Hate"]})
        self.assertEqual(evaluate(gold, pred, "gold", TASK_A_CLASSES)["macro_f1"], 1.0)
        pred.loc[0, "id"] = 99
        with self.assertRaises(ValueError):
            evaluate(gold, pred, "gold", TASK_A_CLASSES)

    def test_cleaning_distinct_from_lookup(self) -> None:
        self.assertEqual(clean_text("  Heeey &amp; @u https://example.com  "), "Heey &")
        self.assertEqual(normalize_lookup(" Same   TEXT "), "same text")

    def test_cli_end_to_end_replay_and_evaluate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "test_b.csv"
            probs = root / "probs.npy"
            out_csv = root / "pred.csv"
            gold_csv = root / "gold.csv"
            metrics_json = root / "metrics.json"

            self.frame.to_csv(inp, index=False)
            np.save(
                probs,
                np.array([[0.9, 0.02, 0.02, 0.02, 0.02, 0.02], [0.1, 0.0, 0.0, 0.8, 0.05, 0.05]]),
            )
            cli.main([
                "task-b",
                "--inputs",
                str(inp),
                "--probabilities",
                str(probs),
                "--output",
                str(out_csv),
            ])
            self.assertTrue(out_csv.is_file())
            self.assertTrue(out_csv.with_suffix(".csv.audit.json").is_file())

            gold_df = pd.DataFrame({"id": [20, 10], "gold": ["Gender", "Political"]})
            gold_df.to_csv(gold_csv, index=False)
            cli.main(
                [
                    "evaluate",
                    "--task",
                    "B",
                    "--gold",
                    str(gold_csv),
                    "--gold-label",
                    "gold",
                    "--predictions",
                    str(out_csv),
                    "--output",
                    str(metrics_json),
                ]
            )
            metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
            self.assertEqual(metrics["accuracy"], 1.0)

    def test_official_submission_artifacts_integrity(self) -> None:
        sub_a = REPO_ROOT / "submissions" / "Bhulku_taskA.csv"
        sub_b = REPO_ROOT / "submissions" / "Bhulku_taskB.csv"

        df_a = pd.read_csv(sub_a)
        df_b = pd.read_csv(sub_b)
        info_a = submission_schema(df_a, TASK_A_CLASSES, expected_rows=806)
        info_b = submission_schema(df_b, TASK_B_CLASSES, expected_rows=396)

        self.assertEqual(info_a["label_distribution"], {"Non-Hate": 411, "Hate": 395})
        self.assertEqual(
            info_b["label_distribution"],
            {
                "Gender": 172,
                "Political": 67,
                "Others": 60,
                "Religion": 45,
                "Geo-political": 29,
                "Violence": 23,
            },
        )
        self.assertEqual(
            hashlib.sha256(sub_a.read_bytes()).hexdigest(),
            "d72e9e5f021a30e362e5902420afa5c6e98e82f164f76be7de683042ee917098",
        )
        self.assertEqual(
            hashlib.sha256(sub_b.read_bytes()).hexdigest(),
            "517e8bede52c003e94bdb0bd0ac231a945b360f05c76cc265242adbce986d132",
        )


if __name__ == "__main__":
    unittest.main()
