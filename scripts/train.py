"""Train 5-fold dual-script MuRIL on combined train+development data for Task A or Task B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train 5-fold dual-script google/muril-base-cased on local HASTIKA data."
    )
    parser.add_argument("--task", choices=["A", "B"], required=True, help="Task to train (A or B)")
    parser.add_argument(
        "--data-dir", required=True, help="Directory containing official organizer CSV files"
    )
    parser.add_argument("--output-dir", required=True, help="New directory for checkpoints & probs")
    parser.add_argument("--model-revision", help="Optional pinned Hugging Face revision hash")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--max-epochs", type=int, default=8, help="Epochs per fold (default: 8)")
    parser.add_argument("--seed", type=int, default=42, help="Stratified K-fold seed (default: 42)")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load MuRIL tokenizer and model weights strictly from local cache",
    )
    args = parser.parse_args()

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from hastika.training import train_kfold_muril

    try:
        train_kfold_muril(
            task=args.task,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            model_revision=args.model_revision,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            seed=args.seed,
            local_files_only=args.local_files_only,
        )
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
