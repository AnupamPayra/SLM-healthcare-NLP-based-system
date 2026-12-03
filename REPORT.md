# Healthcare SLM Technical Report: Context-Aware Medical Abbreviation Disambiguation

## 1. Problem Statement & Motivation
Clinical text and biomedical literature are dense with abbreviations whose meanings change completely depending on context (e.g., `PE` can mean *pulmonary embolism*, *physical examination*, *pleural effusion*, or *preeclampsia*; `CT` can mean *computed tomography*, *cardiac transplantation*, or *chest tube*). While large general-purpose LLMs have broad medical knowledge, they are expensive to serve locally. This project investigates whether a compact **1.5B-parameter Small Language Model (`Qwen/Qwen2.5-1.5B-Instruct`)** fine-tuned with **LoRA** can specialize in biomedical abbreviation disambiguation and compete with a **4.6× larger `7B` zero-shot baseline** while remaining deployable on consumer hardware (`<= 4–8 GB` VRAM).

---

## 2. Dataset Construction & Leakage Control

### 2.1 MeDAL Extraction & Context Windowing
Using `notebooks/data_preparation.ipynb`, we streamed the first `8,000` abstracts from `McGill-NLP/medal` (`refs/convert/parquet`):
1. **Whitespace Normalization (Casing Preserved):** Normalized irregular spacing (`\s+`) while intentionally keeping uppercase tokens intact (`TAC`, `CT`, `WK`) because capitalization distinguishes abbreviations from ordinary words.
2. **Annotation Explosion & Window Slicing:** Exploded list-valued `location` and `label` columns and extracted `±60`-word windows centered on each target abbreviation (`<= 121` words). Tokenizing with Qwen2.5's BPE tokenizer confirmed all samples fit comfortably below `MAX_SEQ_LEN = 512` (train max `356`, val max `293`, test max `307`; `0` truncated rows).
3. **Two-Stage Deduplication:** Removed exact case-insensitive duplicate contexts and near-duplicate contexts (`TfidfVectorizer` cosine similarity `>= 0.85`), leaving `7,997` unique samples split deterministically (`RANDOM_SEED = 42`) into **6,997 train / 500 val / 500 test**.

### 2.2 Cross-Split Contamination & Difficulty Audit
Running `src/check_contamination.py` across all splits verified clean separation and high task difficulty:

| Comparison / Metric | Validation (`500`) | Test (`500`) | Curated Custom (`100`) |
|---|---:|---:|---:|
| Shared `abstract_id` with `train` | 0 | 0 | N/A |
| Shared exact lowercased `context` with `train` | 0 | 0 | 0 |
| Max TF-IDF cosine similarity to `train` | 0.4822 | 0.5321 | 0.3999 |
| Near-duplicates `>= 0.85` | 0 | 0 | 0 |

On the `500`-item MeDAL test set, `280 / 500` rows test **ambiguous abbreviations** (having `> 1` distinct expansion in `train`, out of `1,058` polysemous abbreviations observed in `train`), and only `190 / 500` `(abbreviation, label)` pairs appear verbatim in `train` (`310 / 500` pairs are unseen). Thus, a static lookup table cannot solve this benchmark.

### 2.3 Custom 100-Item Clinical Test Set
To independently stress-test generalization beyond MeDAL abstracts, we authored `data/curated/custom_test_100.csv` (`100` items across `22` clinical/domain categories): `49` context-dependent ambiguous items spanning `21` polysemous abbreviations (`PE`, `MS`, `CT`, `MI`, `RA`, `DM`, `CP`, `PA`, `AF`, `HD`, `PD`, `AD`, `BP`, `PT`, `ER`, `PR`, `CR`, `OS`, `OD`, `BM`, `PC`) and `51` high-frequency clinical abbreviations (`COPD`, `ARDS`, `DVT`, `CABG`, `DKA`, `ABG`, `DIC`, etc.).

---

## 3. Methodology & Experimental Setup

### 3.1 Prompt Design & Loss Masking
Every model uses the identical Qwen2.5 ChatML format:
- **System:** *"You are a clinical NLP assistant. Given a medical context and a target abbreviation, reply with ONLY the full expanded medical term and nothing else."*
- **User:** `Context: <±60-word snippet>\nAbbreviation: <target>`
- **Assistant Target:** `<ground-truth label>`

During training with `trl.SFTTrainer` (`trl 1.19.0`), we supplied `(prompt, completion)` pairs with `completion_only_loss=True`, masking prompt tokens (`-100`) so gradients update solely on generating the medical expansion.

### 3.2 Training Configuration & Hardware Engineering
- **Hardware:** Kaggle `2 × Tesla T4` (`14.6 GB` VRAM each) for baselines and training; local `RTX 3050 Laptop GPU` (`4 GB` VRAM) for FastAPI deployment via 4-bit NF4 inference.
- **Training Hyperparameters (`config.py`):** `Qwen/Qwen2.5-1.5B-Instruct` in `float16` (`fp16=True, bf16=False`, matching T4 compute capability 7.5), LoRA (`r=16`, `alpha=32`, `dropout=0.05`) on all attention & MLP linear layers, `BATCH_SIZE=4`, `GRAD_ACCUM_STEPS=4` (effective batch `16`), `LEARNING_RATE=2e-4` with cosine schedule (`warmup_steps=0.05`), `NUM_EPOCHS=2`, `eval_strategy="epoch"`, `load_best_model_at_end=True`.
- **Environment Fixes Discovered:** Uninstalled incompatible pre-installed `torchao 0.10.0` (or upgraded `peft>=0.22.0`) to prevent PEFT's dispatch `ImportError`, and pinned single-GPU execution (`_n_gpu = 1`) to avoid `nn.DataParallel` conflicts in `SFTTrainer`.

---

## 4. Results & Error Analysis

### 4.1 Evaluation Metrics
Because MeDAL labels normalize away hyphens and capitalization (e.g., `wistarkyoto rats`, `eventfree`), we evaluate predictions using greedy decoding (`do_sample=False, max_new_tokens=32`) across three complementary metrics:
1. **Strict Exact Match:** Case-insensitive exact string equality.
2. **Normalized Exact Match:** Lowercased alphanumeric comparison after stripping punctuation and extra whitespace.
3. **Token F1:** Word-level overlap F1 between normalized prediction and ground truth.

### 4.2 Quantitative Comparison (`test.csv` — 500 MeDAL Items)

| Model | Strict Exact Match | Normalized Match | Token F1 | Ambiguous (`280`) | Seen Pairs (`190`) | Unseen Pairs (`310`) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B-Instruct` (Zero-Shot) | 18.4% | 20.6% | 34.06% | 19.64% | 18.95% | 21.61% |
| `Qwen2.5-7B-Instruct` 4-bit (Zero-Shot) | 32.2% | 33.6% | 48.53% | 31.43% | 35.26% | 32.58% |
| `Qwen2.5-1.5B-Instruct + LoRA` (Fine-Tuned) | **32.6%** | **32.8%** | **45.42%** | **36.43%** | **41.58%** | **27.42%** |

- **Key Takeaways:**
  - LoRA fine-tuning lifted `1.5B` Strict Exact Match from **`18.4%` → `32.6%` (`+14.2` points, `+77%` relative)**, edging out the `4.6×` larger `7B` zero-shot baseline (`32.2%`).
  - On **ambiguous abbreviations (`280` items)** — the hardest contextual disambiguation subset — fine-tuned `1.5B` reached **`36.43%`**, beating `7B` (`31.43%`) by **`+5.0` percentage points**.
  - On **unseen `(abbreviation, label)` pairs (`310` items)**, fine-tuned `1.5B` still improved over zero-shot `1.5B` (`27.42%` vs. `21.61%`), showing genuine contextual generalization rather than pure memorization, while `7B` retained an advantage on rare out-of-distribution terminology (`32.58%`).
- **100-Item Curated Test Set (`custom_test_100.csv`, 4-bit inference):**
  - **Overall (`100` items):** **`80.0%`** strict & normalized exact match (`80 / 100`) | **`87.97%`** Token F1
  - **Ambiguous subset (`49` items across `21` abbreviations):** **`77.55%`** exact/normalized match | **`84.35%`** Token F1
  - **Single-sense subset (`51` items):** **`82.35%`** exact/normalized match | **`91.45%`** Token F1
  - **Context Disambiguation Examples:** Correctly separated `PE` into *pulmonary embolism*, *pleural effusion*, and *preeclampsia*, and `MS` into *multiple sclerosis* and *mitral stenosis* based solely on surrounding clinical clues.

### 4.3 Qualitative Gains & Failure Modes
Comparing `all_test_predictions.csv` before and after fine-tuning showed **`85 / 500` test items** where the zero-shot `1.5B` model failed and the fine-tuned `1.5B + LoRA` model produced the exact target expansion (versus `24` regressions, net `+61` normalized matches):
- **`HP`:** Base `1.5B` predicted `"Human"`, Base `7B` predicted `"Healthy controls"`, while Fine-Tuned `1.5B` predicted **`"healthy persons"`** (exact match).
- **`SRP`:** Base `1.5B` predicted `"Subgingival Root Planing"`, Base `7B` predicted `"Supragingival Scaling and Root Planing"`, while Fine-Tuned `1.5B` predicted **`"scaling and root planing"`** (exact match).
- **`MT`:** Both Base `1.5B` and `7B` predicted `"myoblast therapy"`, while Fine-Tuned `1.5B` predicted **`"myoblast transplantation"`** (exact match).
- **`CCP` & `NF`:** Base `1.5B` confused `CCP` (*complement control protein* vs. *complement component 4b*) and `NF` (*normal fibroblasts* vs. *fibroblast growth factor*), both corrected after LoRA fine-tuning.

Observed remaining failure modes include closely related medical terms (e.g., `ISV`: *interstitial volume* predicted as *intravascular volume*), partial chemical prefix truncation (`TEGDMA`: *triethylene glycol dimethacrylate* predicted as *ethylene glycol dimethacrylate*), and rare unseen acronyms (`CS`: *clinical score* predicted as *cervical serology*).

---

## 5. Deployment & Conclusion
To demonstrate practical usability, `app.py` wraps `Qwen2.5-1.5B-Instruct` (loaded in 4-bit NF4 on CUDA) + the saved LoRA adapter in a FastAPI service (`GET /` interactive web UI, `GET /health`, `POST /predict`, `/docs`). Overall, targeted LoRA fine-tuning on curated, leak-free biomedical contexts turns a compact `1.5B` model into a specialized clinical abbreviation expander suitable for low-VRAM deployment.
