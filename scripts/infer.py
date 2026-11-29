"""Run 5-fold dual-script forward/reverse TTA inference from saved MuRIL checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Infer Task A or Task B probabilities from five local fold checkpoints."
    )
    parser.add_argument("--task", choices=["A", "B"], default="B", help="Task (default: B)")
    parser.add_argument("--inputs", required=True, help="Path to unlabeled test input CSV")
    parser.add_argument(
        "--checkpoints",
        required=True,
        nargs=5,
        help="Five fold checkpoint .pt files in fold 0..4 order",
    )
    parser.add_argument("--output", required=True, help="Destination .npy file path")
    parser.add_argument("--revision", help="Optional pinned Hugging Face revision hash")
    parser.add_argument("--batch-size", type=int, default=2, help="Inference batch size")
    parser.add_argument("--device", default="auto", help="Compute device ('auto'/'cuda'/'cpu')")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load MuRIL config/tokenizer strictly from local Hugging Face cache",
    )
    args = parser.parse_args()

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from hastika.training import infer_checkpoints_muril

    try:
        infer_checkpoints_muril(
            task=args.task,
            inputs_path=args.inputs,
            checkpoint_list=args.checkpoints,
            output_path=args.output,
            model_revision=args.revision,
            batch_size=args.batch_size,
            device_name=args.device,
            local_files_only=args.local_files_only,
        )
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
