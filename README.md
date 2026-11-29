# HASTIKA @ ICON-2026: Kannada–English Hate Speech & Target Identification

[![CI](https://github.com/dmist08/Hastika_ICON/actions/workflows/ci.yml/badge.svg)](https://github.com/dmist08/Hastika_ICON/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code repository for **ICON-2026 Accepted Paper #475** (*Hate Speech and Target Identification in Kannada–English Code-Mixed Text: Systems and Evaluation Audit*).

---

## 1. Overview & Official Standings

This repository provides a reproducible Python package (`hastika`), CLI (`hastika`), training/inference pipelines, calibration diagnostics, figure generation scripts, and verified final submission CSVs for the **HASTIKA @ ICON-2026** shared task on code-mixed Kannada–English (*Kanglish*) YouTube comments:

- **Task A — Binary Hate Speech Detection:** Classify comments into `Hate` or `Non-Hate` (`N = 806` test samples).
- **Task B — Target Category Identification:** Classify hateful comments across six categories: `Gender`, `Geo-political`, `Others`, `Political`, `Religion`, `Violence` (`N = 396` test samples).

### Official Results Summary

| Task | Protocol | System / Path | Macro-$F_1$ | Accuracy | Official Rank |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Task A** | Final Evaluation | Cross-task identifier membership (`395/395` Hate overlap) | **1.000000** | **1.000000** | **1 (Tied)** |
| **Task A** | *Learned Diagnostic* | 5-fold `google/muril-base-cased` (dual-script, argmax) | 0.795172 | 0.795285 | — |
| **Task B** | Final Evaluation | 5-fold MuRIL + DE multipliers + train text lookup | **0.570424** | **0.659091** | **25** |
| **Task A** | Phase 1 Dev (`806`) | Development ensemble | 0.826264 | 0.826303 | — |
| **Task B** | Phase 1 Dev (`395`) | Development ensemble | 0.584886 | 0.645570 | — |

> **Important Methodological Note:** In Task A, cross-task identifier overlap across Task B partitions (`320` train + `44` dev + `31` test = `395` Hate IDs) resolved all positive cases independently of comment text; this reflects released partition structure rather than semantic hate generalization. See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) and [`docs/VALIDATION.md`](docs/VALIDATION.md) for the complete technical breakdown, post-submission ablations, and limitations.

---

## 2. System Architecture

```text
Task A (Submitted Path)
  Test IDs (806) ──▶ Membership in Task B Union (3,950 IDs) ──▶ Hate (395) / Non-Hate (411)

Task B (Learned Pipeline)
  Raw Comment ─▶ Text Normalization ─▶ Deterministic ITRANS→Kannada
       │
       ├─ Forward:  cleaned [SEP] kannada  (weight 0.6) ─┐
       └─ Reverse:  kannada [SEP] cleaned  (weight 0.4) ─┴─▶ 5-Fold MuRIL Mean Probs
                                                                  │
                                                                  ▼
                                               DE Class Multipliers (alpha * p)
                                                                  │
                                                                  ▼
                                         Normalized Training-Text Lookup (4 matches)
                                                                  │
                                                                  ▼
                                                  Final 6-Class Prediction CSV
```

---

## 3. Repository Structure

```text
Hastika_ICON/
├── .github/workflows/ci.yml    # Automated lint, unit tests, and submission schema CI
├── configs/
│   ├── task_a.json             # Task A hyperparameters & audit note
│   └── task_b.json             # Task B hyperparameters, class order, & multipliers
├── docs/
│   ├── METHODOLOGY.md          # Complete architectural specs & methodological caveats
│   ├── MODEL_ATTRIBUTION.md    # MuRIL & HASTIKA dataset attribution and licenses
│   └── VALIDATION.md           # Verified scores, ablations, & deliverable SHA-256 hashes
├── figures/
│   ├── figure_data.json        # Aggregate confusion & score metrics (zero text/IDs)
│   └── make_figures.py         # Editable vector PDF/PNG chart generator
├── scripts/
│   ├── train.py                # Stratified 5-fold Dual-Script MuRIL trainer (Task A / B)
│   ├── infer.py                # 5-fold checkpoint TTA probability inference
│   └── calibrate_task_b.py     # DE multiplier calibration & 5-fold cross-fit diagnostic
├── src/hastika/
│   ├── __init__.py
│   ├── cli.py                  # `hastika` CLI (`task-a-membership`, `task-b`, `evaluate`, `validate-submission`)
│   ├── evaluation.py           # Strict ID-aligned Macro-F1, accuracy, confusion matrix
│   ├── preprocessing.py        # Text cleaning & ITRANS-to-Kannada conversion
│   ├── task_a.py               # Cross-task membership decision logic & audit report
│   ├── task_b.py               # Class multiplier decoding & training-text lookup
│   ├── training.py             # Shared PyTorch/Transformers training & TTA inference engine
│   └── validation.py           # ID/schema/simplex/checkpoint preflight checks
├── submissions/
│   ├── Bhulku_taskA.csv        # Final Task A submission (`id,label`, 806 rows)
│   └── Bhulku_taskB.csv        # Final Task B submission (`id,label`, 396 rows)
├── tests/
│   └── test_pipeline.py        # Unit, CLI integration, & submission verification tests
├── CITATION.cff                # Citation metadata (matches Paper #475)
├── LICENSE                     # MIT License (code only; dataset/model disclaimers)
├── pyproject.toml              # Package metadata, CLI script, Ruff & Pytest config
├── requirements.txt            # Minimal CPU dependencies (reproduction/evaluation/audit)
└── requirements-train.txt      # Optional GPU training & Hugging Face stack
```

---

## 4. Installation

Requires **Python 3.10+**.

### CPU Setup (Decision Replay, Calibration Audit, Evaluation, & Tests)
```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install --no-deps -e .
```

### Full Training / Inference Setup (GPU Recommended)
Install a PyTorch wheel compatible with your CUDA toolkit, then install training dependencies:
```bash
pip install -e ".[train,figures,dev]"
# or: pip install -r requirements-train.txt
```

Verify the installation by running the test suite:
```bash
python -m unittest discover -s tests -v
```

---

## 5. Dataset Prerequisites

Per the HASTIKA @ ICON-2026 terms of use, organizer datasets are **not redistributed** in this repository. Obtain the official CSV files directly from the competition repository ([`shankarb14/Hastika-ICON2026`](https://github.com/shankarb14/Hastika-ICON2026)) and place them in a local directory (e.g., `./private_data/`) containing:
- `binary_train.csv`, `hastika_binary_validation.csv`, `hastika_binary_test.csv`
- `multiclass_train.csv`, `hastika_multiclass_validation.csv`, `hastika_multiclass_test.csv`

---

## 6. Usage

Set environment variables or shell paths to your local authorized dataset directory (`DATA_DIR`) and saved probability/checkpoint directory (`ARTIFACTS_DIR`):

```bash
export DATA_DIR="/path/to/authorized_hastika_data"
export ARTIFACTS_DIR="/path/to/saved_artifacts"
```

### Validate Included Submissions (Standalone)
```bash
hastika validate-submission --task A --predictions submissions/Bhulku_taskA.csv --expected-rows 806
hastika validate-submission --task B --predictions submissions/Bhulku_taskB.csv --expected-rows 396
```

### Reproduce Final Task B Decisions from Probabilities
*(Class order in `.npy` must match `configs/task_b.json`: `Gender, Geo-political, Others, Political, Religion, Violence`)*
```bash
hastika task-b \
  --inputs "$DATA_DIR/hastika_multiclass_test.csv" \
  --probabilities "$ARTIFACTS_DIR/task_b_test_probs.npy" \
  --lookup-training "$DATA_DIR/multiclass_train.csv" \
  --output runs/task_b_reproduced.csv
```

### Reproduce Final Task A Membership Decisions
```bash
hastika task-a-membership \
  --inputs "$DATA_DIR/hastika_binary_test.csv" \
  --multiclass-parts "$DATA_DIR/multiclass_train.csv" "$DATA_DIR/hastika_multiclass_validation.csv" "$DATA_DIR/hastika_multiclass_test.csv" \
  --expected-hate 395 \
  --binary-train "$DATA_DIR/binary_train.csv" \
  --binary-validation "$DATA_DIR/hastika_binary_validation.csv" \
  --multiclass-train "$DATA_DIR/multiclass_train.csv" \
  --output runs/task_a_reproduced.csv
```

### Evaluate Against Released Gold Labels
```bash
hastika evaluate \
  --task B \
  --gold "$DATA_DIR/released_multiclass_test_with_labels.csv" \
  --gold-label "Hate Category" \
  --predictions submissions/Bhulku_taskB.csv \
  --output runs/task_b_metrics.json
```

### Train 5-Fold Dual-Script MuRIL Models (Task A or Task B)
```bash
python scripts/train.py --task B --data-dir "$DATA_DIR" --output-dir runs/train_task_b
python scripts/train.py --task A --data-dir "$DATA_DIR" --output-dir runs/train_task_a
```

### Infer Probabilities from Five Fold Checkpoints
```bash
python scripts/infer.py --task B \
  --inputs "$DATA_DIR/hastika_multiclass_test.csv" \
  --checkpoints "$ARTIFACTS_DIR"/fold_{0..4}.pt \
  --batch-size 4 \
  --output runs/task_b_reinferred.npy
```

### Run Task B Calibration & 5-Fold Cross-Fit Audit
```bash
python scripts/calibrate_task_b.py \
  --train "$DATA_DIR/multiclass_train.csv" \
  --development "$DATA_DIR/hastika_multiclass_validation.csv" \
  --oof "$ARTIFACTS_DIR/task_b_oof_probs.npy" \
  --output runs/calibration_audit.json
```

### Regenerate Publication Figures
```bash
python figures/make_figures.py --output-dir figures/generated
```

---

## 7. Authors & Acknowledgments

- **Dharmikkumar Mistry** — Dhirubhai Ambani University, Gandhinagar, India
- **Swayam Patel** — Dhirubhai Ambani University, Gandhinagar, India
- **Dhairya Patel** — Dhirubhai Ambani University, Gandhinagar, India
- **Nirav Kachhiya** — Dhirubhai Ambani University, Gandhinagar, India
- **Shyam Viththalani** — Sardar Patel College of Engineering and Technology, Bakrol, Vallabh Vidyanagar, India *(Research Guide & Supervisor)*

## 8. License

Original code, scripts, and documentation are released under the [MIT License](LICENSE). Organizer datasets and third-party pretrained weights (`google/muril-base-cased`) remain subject to their respective licenses and usage agreements (see [`docs/MODEL_ATTRIBUTION.md`](docs/MODEL_ATTRIBUTION.md)).
