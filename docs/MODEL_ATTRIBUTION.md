# Model & Dataset Attribution

## Pretrained Encoder

This repository fine-tunes Google's **MuRIL** (`google/muril-base-cased`) sequence classification model via Hugging Face Transformers:
- **Model Hub:** [https://huggingface.co/google/muril-base-cased](https://huggingface.co/google/muril-base-cased)
- **Authors:** Simran Khanuja, Diksha Bansal, Sarvesh Mehtani, Savya Khosla, Atreyee Dey, Balaji Gopalan, Dilip Kumar Margam, Pooja Aggarwal, Rajiv Teja Nagipogu, Shachi Dave, Shruti Gupta, Subhash Chandra Bose Gali, Vish Subramanian, and Partha Talukdar (2021), *MuRIL: Multilingual Representations for Indian Languages*, arXiv:2103.10730.
- **License:** Apache-2.0.

This repository does not redistribute trained fold checkpoints or base pretrained weights. Pass `--model-revision <git-sha>` to `scripts/train.py` or `scripts/infer.py` when pinning an immutable Hugging Face hub commit.

## Benchmark Corpus

All training, development, and test splits belong to the **HASTIKA** corpus:
- **Citation:** Sanjana Kavatagi and Rashmi Rachh (2025). *HASTIKA: hate speech and target identification in Kannada-English code-mixed text.* Language Resources & Evaluation, 59, 2811–2856. DOI: [`10.1007/s10579-025-09836-1`](https://doi.org/10.1007/s10579-025-09836-1).
- **Official Shared Task Repository:** [https://github.com/shankarb14/Hastika-ICON2026](https://github.com/shankarb14/Hastika-ICON2026).

Per the HASTIKA dataset usage agreement (research and non-commercial use only; no redistribution), organizer dataset files and comment text are intentionally excluded from this repository.
