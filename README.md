# Healthcare SLM — Medical Abbreviation Disambiguation

A compact Small Language Model (**Qwen2.5-1.5B-Instruct + LoRA**) fine-tuned on the **MeDAL** biomedical dataset to expand context-dependent medical abbreviations accurately while fitting on consumer GPUs.

---

## Key Highlights

- **Problem:** Clinical notes and biomedical abstracts rely heavily on ambiguous abbreviations (e.g., `PE` = *pulmonary embolism* vs. *physical examination*; `CT` = *computed tomography* vs. *cardiac transplantation*).
- **Clean Data Pipeline ([notebooks/data_preparation.ipynb](notebooks/data_preparation.ipynb)):** Streams `8,000` records from `McGill-NLP/medal`, extracts `±60`-word windows (preserving uppercase abbreviation casing), removes exact and TF-IDF near-duplicates (`>= 0.85`), and splits into **6,997 train / 500 val / 500 test** samples with **0 cross-split leakage**.
- **Custom 100-Item Benchmark ([data/curated/custom_test_100.csv](data/curated/custom_test_100.csv)):** Independently authored 100-sample clinical test set covering `49` multi-sense ambiguous items across `21` abbreviations plus `51` specialty terms (`0` overlap with `train`).
- **LoRA Fine-Tuning on Kaggle T4 ([notebooks/kaggle_slm_pipeline.ipynb](notebooks/kaggle_slm_pipeline.ipynb)):** Uses `trl.SFTTrainer` with `completion_only_loss=True` (`r=16`, `alpha=32`, `lr=2e-4`, `2` epochs).
- **Interactive FastAPI Demo ([app.py](app.py)):** Serves a browser test UI (`/`), Swagger API docs (`/docs`), `/health`, and `/predict` (`4-bit` quantization on CUDA so it runs inside `4 GB` VRAM).

---

## Results Summary (`test.csv` — 500 MeDAL Samples)

| Model | Strict Exact Match | Normalized Match | Token F1 | Ambiguous (`280`) Norm. |
|---|---:|---:|---:|---:|
| `Qwen/Qwen2.5-1.5B-Instruct` (Zero-Shot) | 18.4% | 20.6% | 34.06% | 19.64% |
| `Qwen/Qwen2.5-7B-Instruct` 4-bit (Zero-Shot) | 32.2% | 33.6% | 48.53% | 31.43% |
| `Qwen/Qwen2.5-1.5B-Instruct + LoRA` (Fine-Tuned) | **32.6%** | **32.8%** | **45.42%** | **36.43%** |

- Fine-tuning improved `1.5B` Strict Exact Match from **`18.4%` → `32.6%` (`+14.2` points)**, surpassing the `4.6×` larger `7B` zero-shot baseline (`32.2%`), and outperformed `7B` on ambiguous abbreviations (**`36.43%` vs. `31.43%`**).
- Fine-tuning fixed **`85 / 500`** test rows where the zero-shot `1.5B` baseline failed (vs. `24` regressions), including domain terms like `HP` → *healthy persons*, `SRP` → *scaling and root planing*, and `MT` → *myoblast transplantation* where both `1.5B` and `7B` baselines missed.
- **Custom 100-Item Clinical Test Set (`data/curated/custom_test_100.csv`):** Fine-tuned `1.5B + LoRA` (4-bit inference) achieved **`80.0%` exact/normalized match (`80 / 100`)** and **`87.97%` Token F1** (`77.55%` on the `49` multi-sense ambiguous items; `82.35%` on the `51` single-sense specialty terms).

---

## Project Structure

```text
Health Care SLM/
├── app.py                              # FastAPI testing app + web UI
├── config.py                           # Hyperparameters and dataset settings
├── requirements.txt                    # Python dependencies
├── README.md                           # Project overview and usage
├── MODEL_CARD.md                       # One-page model card
├── REPORT.md                           # Technical report (up to 4 pages)
├── data/
│   ├── curated/custom_test_100.csv     # 100-item custom evaluation benchmark
│   └── processed/{train,val,test}.csv  # Cleaned MeDAL splits (6997 / 500 / 500)
├── models/                             # Unzipped LoRA adapter weights (~70.5 MB, git-ignored)
├── outputs/
│   └── all_test_predictions.csv        # Saved model predictions for comparison
├── notebooks/
│   ├── data_preparation.ipynb          # MeDAL extraction, dedup, splitting
│   └── kaggle_slm_pipeline.ipynb       # Audit, zero-shot baselines, LoRA training, eval
└── src/
    ├── check_contamination.py          # Cross-split leakage & ambiguity audit
    └── evaluate_curated.py             # Summarize Kaggle CSV + score custom_test_100
```

---

## Quickstart

### 1. Place Trained Adapter & Predictions
1. Unzip `qwen_1.5b_medal_lora.zip` into `models/` (or `models/qwen_1.5b_medal_lora/`).
2. Copy `all_test_predictions.csv` into `outputs/all_test_predictions.csv`.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify Data Contamination & Score Evaluation Sets
```bash
python src/check_contamination.py
python src/evaluate_curated.py
```

### 4. Run the FastAPI Testing App
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```
- Open **http://127.0.0.1:8000** for the interactive browser test page (with sample buttons).
- Open **http://127.0.0.1:8000/docs** for interactive Swagger API testing (`POST /predict`).

Example `curl` request:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"context\": \"CT pulmonary angiography confirmed bilateral PE with right ventricular strain.\", \"abbreviation\": \"PE\"}"
```

---

## Safety Disclaimer
This model is built strictly for **educational and research evaluation** on medical abbreviation disambiguation. It must **not** be used for clinical diagnosis, prescribing, or patient care decisions.
