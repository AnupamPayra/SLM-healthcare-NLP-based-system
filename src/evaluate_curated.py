"""Score saved Kaggle predictions and evaluate the LoRA adapter on the 100-item test set."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_NAME  # noqa: E402

CURATED_CSV = PROJECT_ROOT / "data" / "curated" / "custom_test_100.csv"
KAGGLE_PREDS_CSV = PROJECT_ROOT / "outputs" / "all_test_predictions.csv"


def resolve_adapter_dir() -> Path:
    """Locate the unzipped LoRA adapter in models/qwen_1.5b_medal_lora or models/."""
    sub_dir = PROJECT_ROOT / "models" / "qwen_1.5b_medal_lora"
    flat_dir = PROJECT_ROOT / "models"
    if (sub_dir / "adapter_config.json").exists():
        return sub_dir
    if (flat_dir / "adapter_config.json").exists():
        return flat_dir
    return sub_dir


ADAPTER_DIR = resolve_adapter_dir()
SYSTEM_PROMPT = (
    "You are a clinical NLP assistant. Given a medical context and a target "
    "abbreviation, reply with ONLY the full expanded medical term and nothing else."
)


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation/extra spaces for fair comparison."""
    s = str(text).lower().strip()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return re.sub(r"\s+", " ", s)


def score_predictions(y_true, y_pred) -> dict[str, float]:
    """Compute Strict Exact Match, Normalized Match, and Token F1 (%)."""
    strict_ok = [str(t).strip().lower() == str(p).strip().lower() for t, p in zip(y_true, y_pred)]
    norm_ok = [normalize_text(t) == normalize_text(p) for t, p in zip(y_true, y_pred)]

    f1_scores: list[float] = []
    for t, p in zip(y_true, y_pred):
        t_words = normalize_text(t).split()
        p_words = normalize_text(p).split()
        if not t_words or not p_words:
            f1_scores.append(0.0)
            continue
        common = sum(min(t_words.count(w), p_words.count(w)) for w in set(t_words))
        if common == 0:
            f1_scores.append(0.0)
        else:
            prec = common / len(p_words)
            rec = common / len(t_words)
            f1_scores.append(2 * prec * rec / (prec + rec))

    n = len(y_true)
    return {
        "strict_acc_%": round(100 * sum(strict_ok) / n, 2),
        "norm_acc_%": round(100 * sum(norm_ok) / n, 2),
        "token_f1_%": round(100 * sum(f1_scores) / n, 2),
    }


def summarize_kaggle_csv() -> None:
    """Print exact metrics from outputs/all_test_predictions.csv if present."""
    if not KAGGLE_PREDS_CSV.exists():
        print(f"Skipping 500-item Kaggle summary (not found: {KAGGLE_PREDS_CSV})")
        return

    df = pd.read_csv(KAGGLE_PREDS_CSV)
    rows = []
    for col, label in [
        ("pred_base_15b", "Qwen2.5-1.5B (Zero-Shot)"),
        ("pred_base_7b", "Qwen2.5-7B-4bit (Zero-Shot)"),
        ("pred_ft_15b", "Qwen2.5-1.5B + LoRA (Fine-Tuned)"),
    ]:
        if col in df.columns:
            rows.append({"model": label, **score_predictions(df["label"], df[col].fillna(""))})

    print("\n=== 500-Item MeDAL Test Set Results ===")
    print(pd.DataFrame(rows).to_string(index=False))


def evaluate_curated_100() -> None:
    """Evaluate the saved LoRA adapter on data/curated/custom_test_100.csv."""
    if not (ADAPTER_DIR / "adapter_config.json").exists():
        print(f"\nSkipping 100-item evaluation (adapter not found in: {ADAPTER_DIR})")
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    curated_df = pd.read_csv(CURATED_CSV)
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    tokenizer.padding_side = "left"

    if torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,
            device_map={"": 0},
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)

    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    prompts = []
    for ctx, abbr in zip(curated_df["context"], curated_df["abbreviation"]):
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context: {ctx}\nAbbreviation: {abbr}"},
        ]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    preds: list[str] = []
    batch_size = 8 if torch.cuda.is_available() else 4
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        in_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        decoded = tokenizer.batch_decode(outputs[:, in_len:], skip_special_tokens=True)
        preds.extend(text.strip() for text in decoded)

    curated_df["pred_ft_15b"] = preds
    out_path = PROJECT_ROOT / "outputs" / "curated_100_predictions.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    curated_df.to_csv(out_path, index=False, encoding="utf-8")

    print("\n=== 100-Item Curated Test Set Results (Fine-Tuned 1.5B + LoRA) ===")
    print(score_predictions(curated_df["label"], preds))
    amb = curated_df[curated_df["is_ambiguous"]]
    print("Ambiguous subset:", score_predictions(amb["label"], amb["pred_ft_15b"]))
    print("Saved:", out_path)


if __name__ == "__main__":
    summarize_kaggle_csv()
    evaluate_curated_100()
