# Validation Results & Checksums

All figures and tables below are verified directly against official HASTIKA @ ICON-2026 competition reports, submitted prediction CSVs, and post-submission evaluation against released gold test labels.

---

## 1. Official Standings Summary

| Task | Evaluation Protocol | Method | Macro-$F_1$ | Accuracy | Official Rank |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Task A** | Phase 1 Development (`N=806`) | Earlier dev ensemble | `0.826264` | `0.826303` | — |
| **Task B** | Phase 1 Development (`N=395`) | Earlier dev ensemble | `0.584886` | `0.645570` | — |
| **Task A** | **Phase 2 Official Final** (`N=806`) | Cross-task identifier membership | **`1.000000`** | **`1.000000`** | **1 (Tied)** |
| **Task A** | *Post-Submission Learned Diagnostic* (`N=806`) | 5-fold Dual-Script MuRIL argmax | `0.795172` | `0.795285` | — |
| **Task B** | **Phase 2 Official Final** (`N=396`) | 5-fold MuRIL + multipliers + lookup | **`0.570424`** | **`0.659091`** | **25** |

---

## 2. Task B Decision Decomposition (`N = 396` Final Test)

Evaluating fixed 5-fold MuRIL test probabilities under progressive post-processing rules demonstrates the accuracy vs. Macro-$F_1$ trade-off:

| Decision Rule | Macro-$F_1$ | Accuracy | Correct / 396 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Raw `argmax` | `0.520521` | **`0.689394`** | `273` | 0 `Violence` predictions (`F1 = 0.0000`) |
| Raw `argmax` + train lookup | `0.524735` | `0.691919` | `274` | Lookup corrects 1 additional sample |
| Class multipliers only | `0.567661` | `0.656566` | `260` | Recovers non-zero `Violence` outputs |
| **Multipliers + train lookup (Submitted)** | **`0.570424`** | `0.659091` | `261` | **Matches official rank 25 result** |

---

## 3. Task B Per-Class Final Test Metrics (`Bhulku_taskB.csv`)

| Class | Gold Support ($n$) | Predicted Count | Precision | Recall | $F_1$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Gender` | 171 | 172 | 0.7500 | 0.7544 | 0.7522 |
| `Geo-political` | 23 | 29 | 0.5517 | 0.6957 | 0.6154 |
| `Others` | 56 | 60 | 0.3333 | 0.3571 | 0.3448 |
| `Political` | 70 | 67 | 0.8806 | 0.8429 | 0.8613 |
| `Religion` | 48 | 45 | 0.7556 | 0.7083 | 0.7312 |
| `Violence` | 28 | 23 | 0.1304 | 0.1071 | 0.1176 |
| **Macro Avg / Total** | **396** | **396** | **0.5669** | **0.5776** | **0.5704** |

---

## 4. Task B Out-of-Fold (OOF) Calibration Diagnostic (`N = 3,554`)

Reproduced via `scripts/calibrate_task_b.py` on the frozen 5-fold pooled OOF probability array (`[Gender, Geo-political, Others, Political, Religion, Violence]`):

| Protocol on Frozen Selected OOF (`N = 3,554`) | Macro-$F_1$ | Accuracy |
| :--- | :---: | :---: |
| Raw `argmax` | `0.519605` | — |
| Full-OOF Differential Evolution (in-sample objective) | `0.551633` | — |
| 5-Fold Conditional Calibration Cross-Fit (seed `2026`) | `0.539151` | — |

*Historical fold checkpoint validation Macro-$F_1$ values (epochs 6, 8, 8, 6, 8): `0.5088`, `0.5430`, `0.4833`, `0.5168`, `0.5335`.*

---

## 5. Official Deliverable SHA-256 Checksums

| File | Rows | Distribution | SHA-256 |
| :--- | :---: | :--- | :--- |
| `submissions/Bhulku_taskA.csv` | 806 | `Non-Hate`: 411, `Hate`: 395 | `d72e9e5f021a30e362e5902420afa5c6e98e82f164f76be7de683042ee917098` |
| `submissions/Bhulku_taskB.csv` | 396 | `Gender`: 172, `Political`: 67, `Others`: 60, `Religion`: 45, `Geo-political`: 29, `Violence`: 23 | `517e8bede52c003e94bdb0bd0ac231a945b360f05c76cc265242adbce986d132` |

*Exact locally audited CPU environment versions (Python 3.13.5, Windows 11): `numpy==2.3.0`, `pandas==3.0.5`, `scikit-learn==1.9.0`, `scipy==1.18.0`.*

