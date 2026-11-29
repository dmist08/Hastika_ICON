"""Shared 5-fold dual-script MuRIL training and checkpoint inference utilities.

Dependencies (`torch`, `transformers`, `accelerate`, `indic-transliteration`) are
imported lazily inside entry functions so CPU evaluation and decision-replay commands
run without PyTorch installed.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as package_metadata
import json
import random
import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

from .preprocessing import dual_script
from .validation import TASK_A_CLASSES, TASK_B_CLASSES, checkpoint_paths, inputs

MODEL_NAME = "google/muril-base-cased"


def set_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for deterministic fold splitting."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _prepare_dual_script_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach forward (`cleaned [SEP] kannada`) and reverse dual-script views."""
    df = frame.copy()
    pairs = [dual_script(comment) for comment in df["Comment"]]
    df["dual_script"] = [pair[0] for pair in pairs]
    df["rev_dual_script"] = [pair[1] for pair in pairs]
    return df


def _make_dataset_class():
    from torch.utils.data import Dataset

    class DualScriptDataset(Dataset):
        """Tokenized sequence dataset backed by precomputed dual-script strings."""

        def __init__(
            self,
            texts: Sequence[str],
            labels: Sequence[int] | None,
            tokenizer,
            max_len: int = 256,
        ):
            self.texts = list(texts)
            self.labels = list(labels) if labels is not None else None
            self.tokenizer = tokenizer
            self.max_len = max_len

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> dict[str, object]:
            import torch

            enc = self.tokenizer(
                self.texts[idx],
                max_length=self.max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            item: dict[str, object] = {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
            }
            if self.labels is not None:
                item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    return DualScriptDataset


def _evaluate_loader(model, loader, device) -> tuple[float, float, np.ndarray]:
    import torch
    import torch.nn.functional as F

    model.eval()
    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with amp_ctx:
                out = model(ids, attention_mask=mask)
            probs_list.append(F.softmax(out.logits, dim=-1).float().cpu().numpy())
            targets_list.append(batch["label"].numpy())

    probs = np.vstack(probs_list)
    targets = np.concatenate(targets_list)
    preds = np.argmax(probs, axis=1)
    return (
        float(f1_score(targets, preds, average="macro")),
        float(accuracy_score(targets, preds)),
        probs,
    )


def _predict_dual_tta(
    model,
    loader_fwd,
    loader_rev,
    device,
    *,
    forward_weight: float = 0.60,
    reverse_weight: float = 0.40,
) -> np.ndarray:
    """Compute weighted forward + reversed script-order TTA probabilities."""
    import torch
    import torch.nn.functional as F

    model.eval()
    use_amp = device.type == "cuda"

    def _pass(loader) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for batch in loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
                with amp_ctx:
                    out = model(ids, attention_mask=mask)
                chunks.append(F.softmax(out.logits, dim=-1).float().cpu().numpy())
        return np.vstack(chunks)

    return forward_weight * _pass(loader_fwd) + reverse_weight * _pass(loader_rev)


def _load_task_frames(
    data_dir: Path,
    task: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], str, dict[str, str]]:
    """Load and validate authorized local train/validation/test CSV partitions."""
    if task == "A":
        files = (
            "binary_train.csv",
            "hastika_binary_validation.csv",
            "hastika_binary_test.csv",
        )
        expected_sizes = (6446, 806, 806)
        classes = list(TASK_A_CLASSES)
        target_candidates = ("Label",)
    elif task == "B":
        files = (
            "multiclass_train.csv",
            "hastika_multiclass_validation.csv",
            "hastika_multiclass_test.csv",
        )
        expected_sizes = (3159, 395, 396)
        classes = list(TASK_B_CLASSES)
        target_candidates = ("Hate Category", "Label")
    else:
        raise ValueError(f"Unsupported task: {task}")

    train_orig = inputs(pd.read_csv(data_dir / files[0]))
    val_orig = inputs(pd.read_csv(data_dir / files[1]))
    test_df = inputs(pd.read_csv(data_dir / files[2]))

    if any(col in test_df.columns for col in ("Hate Category", "Label", "label")):
        raise ValueError("Training requires label-free test inputs; remove labels before running")
    if (len(train_orig), len(val_orig), len(test_df)) != expected_sizes:
        raise ValueError(
            f"Task {task} expects partition sizes {expected_sizes}, "
            f"got {(len(train_orig), len(val_orig), len(test_df))}"
        )

    target_col = next((c for c in target_candidates if c in train_orig.columns), None)
    if target_col is None or target_col not in val_orig.columns:
        raise ValueError(f"Missing target label column from {target_candidates}")

    combined = pd.concat([train_orig, val_orig], ignore_index=True)
    if not set(combined[target_col]).issubset(classes):
        raise ValueError(f"Invalid target labels found outside {classes}")

    hashes = {fname: hashlib.sha256((data_dir / fname).read_bytes()).hexdigest() for fname in files}
    return combined, test_df, classes, target_col, hashes


def train_kfold_muril(
    *,
    task: str,
    data_dir: str | Path,
    output_dir: str | Path,
    model_revision: str | None = None,
    n_splits: int = 5,
    max_epochs: int = 8,
    patience: int = 3,
    batch_size: int = 32,
    lr_backbone: float = 1.5e-5,
    lr_head: float = 5.0e-5,
    max_len: int = 256,
    seed: int = 42,
    local_files_only: bool = False,
) -> dict[str, object]:
    """Train 5-fold dual-script MuRIL for Task A or Task B and save OOF/test probabilities."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )
    from transformers import logging as hf_logging

    hf_logging.set_verbosity_error()
    data_path = Path(data_dir).expanduser().resolve()
    run_path = Path(output_dir).expanduser().resolve()
    if run_path.exists():
        raise FileExistsError("Output directory already exists; specify a fresh run directory")

    task_upper = task.upper()
    train_df, test_df, classes, target_col, data_hashes = _load_task_frames(data_path, task_upper)

    run_path.mkdir(parents=True)
    ckpt_dir = run_path / f"models_task_{task_upper.lower()}"
    ckpt_dir.mkdir()

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    provenance = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "task": task_upper,
        "data_sha256": data_hashes,
        "model": MODEL_NAME,
        "model_revision": model_revision,
        "seed": seed,
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": package_metadata.version("transformers"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }
    (run_path / "run_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    label2id = {label: idx for idx, label in enumerate(classes)}
    id2label = {idx: label for idx, label in enumerate(classes)}
    train_df = _prepare_dual_script_columns(train_df)
    test_df = _prepare_dual_script_columns(test_df)
    train_df["target"] = train_df[target_col].map(label2id).astype(int)

    load_kwargs: dict[str, object] = {"local_files_only": local_files_only}
    if model_revision:
        load_kwargs["revision"] = model_revision

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **load_kwargs)
    DatasetCls = _make_dataset_class()

    if task_upper == "B":
        class_weights = compute_class_weight(
            "balanced", classes=np.arange(len(classes)), y=train_df["target"].to_numpy()
        )
        weight_tensor = torch.tensor(class_weights, dtype=torch.float, device=device)
    else:
        weight_tensor = None

    test_loader_fwd = DataLoader(
        DatasetCls(test_df["dual_script"].to_numpy(), None, tokenizer, max_len=max_len),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader_rev = DataLoader(
        DatasetCls(test_df["rev_dual_script"].to_numpy(), None, tokenizer, max_len=max_len),
        batch_size=batch_size,
        shuffle=False,
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros((len(train_df), len(classes)), dtype=np.float32)
    test_probs = np.zeros((len(test_df), len(classes)), dtype=np.float32)
    fold_best_f1: list[float] = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_df["dual_script"], train_df["target"])):
        tr_ds = DatasetCls(
            train_df["dual_script"].iloc[tr_idx].to_numpy(),
            train_df["target"].iloc[tr_idx].to_numpy(),
            tokenizer,
            max_len=max_len,
        )
        va_ds = DatasetCls(
            train_df["dual_script"].iloc[va_idx].to_numpy(),
            train_df["target"].iloc[va_idx].to_numpy(),
            tokenizer,
            max_len=max_len,
        )
        tr_loader = DataLoader(
            tr_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=len(tr_ds) >= batch_size,
        )
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=len(classes), **load_kwargs
        ).to(device)

        grouped_params = [
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if "classifier" not in n and "pooler" not in n
                ],
                "lr": lr_backbone,
                "weight_decay": 0.01,
            },
            {
                "params": [
                    p for n, p in model.named_parameters() if "classifier" in n or "pooler" in n
                ],
                "lr": lr_head,
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(grouped_params)
        total_steps = max(1, len(tr_loader) * max_epochs)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * 0.10),
            num_training_steps=total_steps,
        )
        criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.02)
        scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

        best_f1 = -1.0
        best_probs: np.ndarray | None = None
        best_weights: dict[str, torch.Tensor] | None = None
        patience_cnt = 0

        for epoch in range(1, max_epochs + 1):
            t_start = time.time()
            model.train()
            train_loss = 0.0
            for batch in tr_loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                targets = batch["label"].to(device)

                optimizer.zero_grad()
                amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
                with amp_ctx:
                    out = model(ids, attention_mask=mask)
                    loss = criterion(out.logits, targets)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                scheduler.step()
                train_loss += float(loss.item())

            val_f1, val_acc, val_probs = _evaluate_loader(model, va_loader, device)
            elapsed = time.time() - t_start
            avg_loss = train_loss / max(1, len(tr_loader))
            print(
                f"[Task {task_upper} Fold {fold + 1}/{n_splits}] Epoch {epoch}/{max_epochs} "
                f"({elapsed:.1f}s) | Loss: {avg_loss:.4f} | "
                f"Val F1: {val_f1:.4f} | Acc: {val_acc:.4f}"
            )

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_probs = val_probs
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= patience:
                    print(f"[Task {task_upper} Fold {fold + 1}] Early stopping at epoch {epoch}")
                    break

        assert best_weights is not None and best_probs is not None
        fold_best_f1.append(best_f1)
        oof_probs[va_idx] = best_probs
        torch.save(best_weights, ckpt_dir / f"fold_{fold}.pt")

        model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
        test_probs += _predict_dual_tta(model, test_loader_fwd, test_loader_rev, device) / n_splits

        del model, optimizer, scheduler, tr_loader, va_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    y_true = train_df["target"].to_numpy()
    oof_preds = np.argmax(oof_probs, axis=1)
    oof_macro_f1 = float(f1_score(y_true, oof_preds, average="macro"))
    oof_acc = float(accuracy_score(y_true, oof_preds))
    print(f"\n[Task {task_upper}] Pooled OOF Macro-F1: {oof_macro_f1:.6f} | Acc: {oof_acc:.6f}")
    print(classification_report(y_true, oof_preds, target_names=classes, digits=4))

    prefix = f"task_{task_upper.lower()}"
    np.save(run_path / f"{prefix}_oof_probs.npy", oof_probs)
    np.save(run_path / f"{prefix}_test_probs.npy", test_probs)

    raw_preds = pd.DataFrame(
        {
            "id": test_df["id"].to_numpy(),
            "label": [id2label[int(idx)] for idx in np.argmax(test_probs, axis=1)],
        }
    )
    raw_preds.to_csv(run_path / f"{prefix}_raw_predictions.csv", index=False)

    summary = {
        "task": task_upper,
        "oof_macro_f1": oof_macro_f1,
        "oof_accuracy": oof_acc,
        "fold_best_f1": fold_best_f1,
        "output_dir": str(run_path),
    }
    (run_path / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def infer_checkpoints_muril(
    *,
    task: str,
    inputs_path: str | Path,
    checkpoint_list: Sequence[str | Path],
    output_path: str | Path,
    model_revision: str | None = None,
    batch_size: int = 2,
    device_name: str = "auto",
    local_files_only: bool = False,
) -> Path:
    """Run 5-fold forward/reverse TTA inference from local state-dict checkpoints."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    task_upper = task.upper()
    if task_upper not in ("A", "B"):
        raise ValueError(f"Unsupported task: {task}")
    num_labels = len(TASK_A_CLASSES) if task_upper == "A" else len(TASK_B_CLASSES)

    out_path = Path(output_path)
    actual_npy = (
        out_path if out_path.suffix == ".npy" else out_path.with_suffix(f"{out_path.suffix}.npy")
    )
    if out_path.exists() or actual_npy.exists():
        raise FileExistsError("Output probability path already exists; choose a new path")
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    checked_paths = checkpoint_paths(checkpoint_list)
    frame = inputs(pd.read_csv(inputs_path))

    resolved_device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name
    )
    use_amp = resolved_device.startswith("cuda")

    load_kwargs: dict[str, object] = {"local_files_only": local_files_only}
    if model_revision:
        load_kwargs["revision"] = model_revision

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **load_kwargs)
    config = AutoConfig.from_pretrained(MODEL_NAME, **load_kwargs)
    config.num_labels = num_labels

    views = list(zip(*(dual_script(text) for text in frame["Comment"]), strict=True))
    result = np.zeros((len(frame), num_labels), dtype=np.float32)

    for ckpt in checked_paths:
        model = AutoModelForSequenceClassification.from_config(config)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.to(resolved_device).eval()

        for texts, weight in zip(views, (0.6, 0.4), strict=True):
            for start in range(0, len(texts), batch_size):
                batch_texts = list(texts[start : start + batch_size])
                enc = tokenizer(
                    batch_texts,
                    max_length=256,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
                with torch.inference_mode(), amp_ctx:
                    out = model(
                        input_ids=enc["input_ids"].to(resolved_device),
                        attention_mask=enc["attention_mask"].to(resolved_device),
                    )
                    probs = F.softmax(out.logits, dim=-1).float().cpu().numpy()
                result[start : start + len(probs)] += probs * (weight / len(checked_paths))

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    actual_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(actual_npy, result)

    report = {
        "task": task_upper,
        "model": MODEL_NAME,
        "revision": model_revision,
        "device": resolved_device,
        "torch": torch.__version__,
        "input_sha256": hashlib.sha256(Path(inputs_path).read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(actual_npy.read_bytes()).hexdigest(),
        "ids": frame["id"].tolist(),
    }
    actual_npy.with_suffix(".audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return actual_npy
