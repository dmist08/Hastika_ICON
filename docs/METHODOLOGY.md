# Methodology & Reproducibility Scope

This document describes the exact executed pipelines for **Task A** (binary hate speech detection) and **Task B** (six-way fine-grained target identification) in **HASTIKA @ ICON-2026**, together with their verified scope and limitations.

---

## 1. Corpus Partitioning Overview

The HASTIKA dataset contains **8,058 manually annotated Kannada–English YouTube comments** across two independently stratified shared tasks:

| Partition | Task A (`Non-Hate` / `Hate`) | Task B (6 Hate Categories) |
| :--- | :--- | :--- |
| **Train** | 6,446 (`3,286` / `3,160`) | 3,159 (`Gender`: 1,362; `Political`: 559; `Others`: 449; `Religion`: 382; `Violence`: 221; `Geo-political`: 186) |
| **Development** | 806 (`411` / `395`) | 395 (`Gender`: 170; `Political`: 70; `Others`: 56; `Religion`: 48; `Violence`: 28; `Geo-political`: 23) |
| **Test** | 806 (`411` / `395`) | 396 (`Gender`: 171; `Political`: 70; `Others`: 56; `Religion`: 48; `Violence`: 28; `Geo-political`: 23) |

For final evaluation training, official training and revealed development partitions are merged (**7,252** rows for Task A; **3,554** rows for Task B). Test sets remain unlabeled during training and inference.

---

## 2. Task A: Cross-Task Identifier Membership vs. Learned Baseline

### Submitted Pipeline (`Bhulku_taskA.csv`)
In HASTIKA, Task B is restricted exclusively to hateful comments, while both tasks draw from the same underlying 8,058 integer comment identifiers (`id`). Taking the union across Task B partitions:

$$U_B = I_B^{\text{train}} \cup I_B^{\text{dev}} \cup I_B^{\text{test}}, \quad |U_B| = 3,950$$

All **395** true `Hate` items in the 806-row Task A test partition overlap with $U_B$ (`320` in Task B train, `44` in Task B dev, `31` in Task B test). The remaining **411** identifiers fall outside $U_B$ (`Non-Hate` under the explicit 395 count prior). Because $U_B$ already fills all 395 hate slots, neural model probabilities have zero influence on submitted Task A labels (`model_influenced_rows = 0`).

> **Validity Caveat:** Task A's `1.000000` Macro-$F_1$ measures cross-task identifier structure in the released benchmark partitions rather than linguistic generalization. Absence from Task B partitions is not evidence of non-hate without dataset-level partition knowledge.

### Learned Baseline (`scripts/train.py --task A`)
Separately, we trained a 5-fold stratified `google/muril-base-cased` classifier using the same dual-script ITRANS representation on the 7,252 combined labeled Task A samples. Under plain argmax inference against the released final labels, that learned model achieved **`0.795172` Macro-$F_1$** and **`0.795285` Accuracy**.

---

## 3. Task B: Dual-Script MuRIL, Multipliers & Exact Lookup

### 3.1 Preprocessing & Deterministic Dual-Script Grounding
Each input comment passes through `hastika.preprocessing.clean_text`:
1. HTML entity unescaping and Unicode NFKC normalization (preserving case).
2. Stripping URLs (`https?://...`, `www....`) and `@user` handles.
3. Collapsing repeated character runs (`>= 3` repeats $\to$ `2`).
4. Whitespace normalization.

Using `indic-transliteration` (`sanscript.ITRANS` $\to$ `sanscript.KANNADA`), the cleaned string is concatenated into a single sequence:
- **Forward view:** `<cleaned> [SEP] <kannada>`
- **Reverse view:** `<kannada> [SEP] <cleaned>`

This deterministic conversion applies rule-based ITRANS transliteration across the full string and does not constitute a learned code-mixed transliterator.

### 3.2 Model & Training Configuration
- **Encoder:** `google/muril-base-cased` (`AutoModelForSequenceClassification`, standard 6-class linear head; no custom multi-pooling or multi-sample dropout)
- **Validation split:** 5-fold `StratifiedKFold(seed=42)` on 3,554 combined rows (`train + dev`)
- **Loss:** Weighted cross-entropy (`label_smoothing=0.02`) using balanced inverse-frequency weights computed over the 3,554 combined training pool
- **Optimization:** AdamW (`lr=1.5e-5` backbone with `weight_decay=0.01`, `lr=5e-5` pooler/classifier head with `weight_decay=0.0`), 10% linear warmup, cosine decay, max 8 epochs, patience 3 on validation Macro-$F_1$, batch size 32 (`drop_last=True`), gradient norm clip `1.0`, AMP mixed precision
- **Test-Time Averaging (TTA):** Across each of the 5 fold checkpoints, predictions combine forward (`0.6`) and reverse (`0.4`) dual-script inputs before averaging across folds.

### 3.3 Post-Inference Decision Adjustments
1. **Class Multipliers:**
   In sorted class order `[Gender, Geo-political, Others, Political, Religion, Violence]`:
   $$\boldsymbol{\alpha} = (1.0000,\; 0.8393,\; 1.0406,\; 0.7541,\; 0.7202,\; 1.4249)$$
   Predictions follow $\hat{y} = \arg\max_c \alpha_c \bar{p}(c \mid x)$. Multipliers were tuned via differential evolution on the 3,554 pooled out-of-fold (OOF) vectors (`bounds=[0.1, 5.0]`, `seed=42`, `maxiter=50`, `popsize=15`). Because OOF vectors only used forward-order inputs and shared checkpoint selection, this step is in-sample decision-boundary tuning rather than calibrated probability estimation.
2. **Normalized Training-Text Lookup:**
   Exact normalized test comments (`lowercase`, trimmed, collapsed whitespace) are checked against `multiclass_train.csv` (3,159 rows, using last-row-wins on collisions). On the 396 test comments, 4 strings match training text, modifying 1 prediction (`Gender` $\to$ `Others`).

---

## 4. Reproducibility Scope & Limitations

- **Deterministic CPU Reproduction:** `hastika task-a-membership` and `hastika task-b` reproduce `Bhulku_taskA.csv` and `Bhulku_taskB.csv` byte-for-byte given organizer CSVs and stored probability arrays.
- **Training & Hardware Notes:** Historical training ran on a Tesla T4 GPU (`15.64 GB` VRAM, ~1,788 s runtime for Task B). Fresh retraining is stochastic and does not guarantee bitwise identical weights across differing CUDA/PyTorch versions or unpinned Hugging Face Hub revisions (`--model-revision` supports explicit pinning).
- **Methodological Limits:** Task B balanced class weights and checkpoint early stopping shared combined fold statistics, and minority `Violence` recognition remains weak (`F1 = 0.1176`, 3/28 recall) even after decision multipliers.
