# Model Card — Healthcare SLM (Qwen2.5-1.5B + LoRA for MeDAL)

## 1. Model Details
- **Model Name:** `qwen_1.5b_medal_lora`
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B-parameter decoder-only transformer)
- **Fine-Tuning Method:** Parameter-Efficient Fine-Tuning via LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) on attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
- **Task:** Context-dependent medical abbreviation expansion / disambiguation
- **License / Base Terms:** Follows upstream `Qwen/Qwen2.5-1.5B-Instruct` and `McGill-NLP/medal` terms

## 2. Intended Use & Out-of-Scope Uses
- **Intended Use:** Research, NLP benchmarking, and educational demonstration of Small Language Model specialization on biomedical text.
- **Out-of-Scope / Prohibited Use:** **Not a medical device.** Do not use outputs for clinical decision-making, patient triage, diagnosis, or electronic health record automation without qualified physician review.

## 3. Training Data & Preprocessing
- **Source:** `McGill-NLP/medal` (`refs/convert/parquet`, first `8,000` records streamed).
- **Windowing:** `±60`-word context slices centered on the target abbreviation (original casing preserved; max formatted sequence length `356 <= 512` tokens).
- **Deduplication & Splits:** Exact lowercased deduplication + TF-IDF cosine near-duplicate filtering (`threshold = 0.85`) yielding **6,997 train / 500 val / 500 test** rows (`0` shared `abstract_id`s, `0` cross-split pairs `>= 0.85`).
- **Training Objective:** Supervised Fine-Tuning (`trl.SFTTrainer`, `2` epochs, `lr=2e-4`, effective batch size `16`) with `completion_only_loss=True` (prompt tokens masked so loss is computed only on the target expansion).

## 4. Evaluation Results
- **MeDAL Test Split (`500` items; `280/500` ambiguous abbreviations, `310/500` unseen `(abbr, label)` pairs):**
  - `Qwen2.5-1.5B-Instruct` (Zero-Shot): **18.4%** strict exact match | **20.6%** normalized | **34.06%** Token F1 | **19.64%** ambiguous norm.
  - `Qwen2.5-7B-Instruct` 4-bit (Zero-Shot): **32.2%** strict exact match | **33.6%** normalized | **48.53%** Token F1 | **31.43%** ambiguous norm.
  - `Qwen2.5-1.5B + LoRA` (Fine-Tuned, `~70.5 MB` adapter): **32.6%** strict exact match | **32.8%** normalized | **45.42%** Token F1 | **36.43%** ambiguous norm. (`85/500` zero-shot `1.5B` failures corrected vs. `24` regressions)
- **Custom Curated Benchmark (`data/curated/custom_test_100.csv`, 100 items, 4-bit inference):** **80.0%** strict/normalized exact match | **87.97%** Token F1 (**77.55%** on `49` ambiguous items; **82.35%** on `51` single-sense items).

## 5. Limitations, Risks & Ethical Considerations
- **Label Style Bias:** MeDAL ground-truth labels are lowercased and occasionally drop hyphens/punctuation (e.g., `wistarkyoto rats`, `eventfree`), which penalizes strict string matching against valid hyphenated medical spelling.
- **Hallucination Risk:** For rare or unseen abbreviations lacking strong surrounding clues, the model may generate a plausible-sounding but incorrect medical phrase.
- **Compute Efficiency:** LoRA training ran in `float16` on a single Kaggle Tesla T4 (`14.6 GB` VRAM), and inference runs in `4-bit` NF4 quantization within `< 4 GB` VRAM on consumer laptop GPUs.
