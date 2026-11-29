"""Generate editable vector PDF/PNG result figures from aggregate metrics JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "figure_data.json"


def _draw_box(ax, x: float, y: float, w: float, h: float, text: str, color: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=.04,rounding_size=.08",
            linewidth=1,
            edgecolor=color,
            facecolor=f"{color}0D",
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def _draw_arrow(ax, start: tuple[float, float], end: tuple[float, float], color: str) -> None:
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, linewidth=1, color=color)
    )


def generate_figures(output_dir: Path) -> None:
    """Create pipeline, Task B class F1, confusion matrix, and cross-task overlap figures."""
    plt.switch_backend("Agg")
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    blue, orange, gray = "#24688F", "#BA6025", "#52616B"

    # 1. Pipeline Diagram
    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    ax.set(xlim=(0, 10), ylim=(0, 3.65))
    ax.axis("off")
    ax.text(0, 3.38, "A  Submitted Task A: cross-task membership", weight="bold", color=orange)
    _draw_box(ax, 0.08, 2.3, 2.15, 0.7, "Task A test IDs\n806 comments", orange)
    _draw_box(
        ax, 3.05, 2.3, 3.5, 0.7, "Union of Task B partition IDs\n3,950 hate-associated IDs", orange
    )
    _draw_box(ax, 7.35, 2.3, 2.5, 0.7, "Member: Hate (395)\nOther: Non-Hate (411)", orange)
    _draw_arrow(ax, (2.27, 2.65), (3.0, 2.65), gray)
    _draw_arrow(ax, (6.6, 2.65), (7.3, 2.65), gray)

    ax.text(0, 1.92, "B  Submitted Task B: learned category prediction", weight="bold", color=blue)
    _draw_box(ax, 0.08, 0.65, 1.62, 0.95, "Normalize\nITRANS\nConcatenate", blue)
    _draw_box(
        ax, 2.08, 0.65, 2.5, 0.95, "MuRIL + standard\nclassification head\n5 fold checkpoints", blue
    )
    _draw_box(
        ax, 4.98, 0.65, 2.18, 0.95, "Two input orders\n0.6 / 0.4 mix\nMean over folds", blue
    )
    _draw_box(
        ax, 7.57, 0.65, 2.28, 0.95, "Class multipliers\nTrain-text lookup\n6 target categories",
        blue,
    )
    _draw_arrow(ax, (1.75, 1.12), (2.03, 1.12), gray)
    _draw_arrow(ax, (4.63, 1.12), (4.93, 1.12), gray)
    _draw_arrow(ax, (7.21, 1.12), (7.52, 1.12), gray)
    ax.text(
        5,
        0.15,
        "Task A final labels do not require encoder scores. "
        "Task B OOF selection/calibration is audited separately.",
        ha="center",
        fontsize=8,
        color=gray,
    )
    fig.savefig(output_dir / "pipeline.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(output_dir / "pipeline.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2. Task B Per-Class F1
    variants = data["final_test_decision_variants"]
    short_labels = ["Gender", "Geo-pol.", "Others", "Political", "Religion", "Violence"]
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    x = np.arange(len(short_labels))
    width = 0.36
    for key, offset, color, title in (
        ("raw_argmax", -width / 2, gray, "Raw argmax"),
        ("historical_multipliers_duplicate_lookup", width / 2, blue, "Submitted decisions"),
    ):
        vals = [
            variants[key]["per_class"][cls]["f1-score"] for cls in variants[key]["label_order"]
        ]
        ax.bar(x + offset, vals, width, color=color, label=title)
    ax.set_xticks(x, short_labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Final-test class F1")
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout(pad=0.4)
    fig.savefig(output_dir / "task_b_class_f1.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "task_b_class_f1.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion Matrix
    cm = np.array(variants["historical_multipliers_duplicate_lookup"]["confusion"])
    row_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.35, 3.13))
    ax.imshow(row_norm, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(6), short_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(6), short_labels, fontsize=8)
    ax.set(xlabel="Predicted category", ylabel="Released gold category")
    for row in range(6):
        for col in range(6):
            ax.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                color="white" if row_norm[row, col] > 0.55 else "#182A38",
                fontsize=8,
            )
    fig.tight_layout(pad=0.3)
    fig.savefig(output_dir / "task_b_confusion.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "task_b_confusion.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 4. Cross-Task Overlap
    fig, ax = plt.subplots(figsize=(3.35, 2.0))
    cats = ["B train", "B validation", "B test", "Outside B"]
    values = [data["overlap"]["by_partition"][s] for s in ("train", "validation", "test")] + [
        data["overlap"]["remaining"]
    ]
    ax.barh(cats, values, color=[orange, orange, orange, gray], height=0.6)
    for idx, val in enumerate(values):
        ax.text(val + 5, idx, str(val), va="center", fontsize=9)
    ax.set_xlim(0, 470)
    ax.invert_yaxis()
    ax.set_xlabel("Task A test instances")
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    fig.savefig(output_dir / "cross_task_overlap.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "cross_task_overlap.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate vector figures from aggregate JSON.")
    parser.add_argument("--output-dir", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    generate_figures(args.output_dir)
    print(f"Generated figures in {args.output_dir}")


if __name__ == "__main__":
    main()
