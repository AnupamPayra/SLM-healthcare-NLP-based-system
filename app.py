"""FastAPI testing app for the fine-tuned Healthcare SLM (MeDAL LoRA)."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from config import MODEL_NAME

PROJECT_ROOT = Path(__file__).resolve().parent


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

STATE: dict = {
    "model": None,
    "tokenizer": None,
    "device": "unloaded",
    "adapter_loaded": False,
    "error": None,
}


def load_slm() -> None:
    """Load Qwen2.5-1.5B-Instruct (4-bit on CUDA) and attach the saved LoRA adapter."""
    if not (ADAPTER_DIR / "adapter_config.json").exists():
        STATE["error"] = (
            f"LoRA adapter files not found in '{ADAPTER_DIR}'. "
            "Unzip qwen_1.5b_medal_lora.zip into models/ or models/qwen_1.5b_medal_lora/."
        )
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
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
        STATE["device"] = torch.cuda.get_device_name(0)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float32,
        )
        STATE["device"] = "cpu"

    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    STATE["tokenizer"] = tokenizer
    STATE["model"] = model
    STATE["adapter_loaded"] = True
    STATE["error"] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.environ.get("SKIP_MODEL_LOAD") != "1":
        load_slm()
    yield
    STATE["model"] = None
    STATE["tokenizer"] = None


app = FastAPI(
    title="Healthcare SLM — Medical Abbreviation Disambiguation API",
    description="Fine-tuned Qwen2.5-1.5B-Instruct + LoRA on MeDAL.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    context: str = Field(..., min_length=3, description="Clinical context sentence.")
    abbreviation: str = Field(..., min_length=1, description="Target abbreviation to expand.")


class PredictResponse(BaseModel):
    abbreviation: str
    expansion: str
    latency_ms: float
    model: str


DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Healthcare SLM — Medical Abbreviation Expander</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 760px; margin: 40px auto; padding: 0 20px; color: #1f2937; }
    h1 { font-size: 1.5rem; margin-bottom: 4px; }
    p.sub { color: #4b5563; margin-top: 0; }
    label { display: block; font-weight: 600; margin: 14px 0 6px; }
    textarea, input { width: 100%; padding: 10px; border: 1px solid #d1d5db; border-radius: 6px; font-size: 0.95rem; box-sizing: border-box; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 12px; }
    button { background: #2563eb; color: #fff; border: 0; padding: 10px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; }
    button.preset { background: #e5e7eb; color: #111827; font-weight: 500; }
    #out { margin-top: 20px; padding: 14px; border-radius: 6px; background: #f3f4f6; display: none; }
    .warn { font-size: 0.85rem; color: #6b7280; margin-top: 24px; }
  </style>
</head>
<body>
  <h1>Healthcare SLM: Medical Abbreviation Disambiguation</h1>
  <p class="sub">Fine-tuned Qwen2.5-1.5B-Instruct (LoRA on MeDAL) &middot; <a href="/docs">Swagger API Docs</a></p>

  <div class="row">
    <button class="preset" onclick="fillSample('A 64-year-old postoperative patient developed acute pleuritic chest pain and hypoxia; CT pulmonary angiography confirmed bilateral PE with right ventricular strain.', 'PE')">Sample 1: PE (Pulmonary)</button>
    <button class="preset" onclick="fillSample('During outpatient cardiology follow-up, vitals were stable and the PE revealed clear lung fields and normal heart sounds without murmurs.', 'PE')">Sample 2: PE (Exam)</button>
    <button class="preset" onclick="fillSample('Recipients with end-stage ischemic cardiomyopathy underwent orthotopic CT and received tacrolimus to prevent acute allograft rejection.', 'CT')">Sample 3: CT (Transplant)</button>
  </div>

  <label for="ctx">Clinical Context</label>
  <textarea id="ctx" rows="4" placeholder="Paste medical text containing the abbreviation..."></textarea>

  <label for="abbr">Target Abbreviation</label>
  <input id="abbr" type="text" placeholder="e.g. PE, CT, MS" />

  <div class="row">
    <button onclick="runPredict()">Expand Abbreviation</button>
  </div>

  <div id="out"></div>
  <p class="warn">Research & educational demo only. Not intended for clinical diagnosis or patient care.</p>

  <script>
    function fillSample(c, a) {
      document.getElementById('ctx').value = c;
      document.getElementById('abbr').value = a;
    }
    async function runPredict() {
      const out = document.getElementById('out');
      out.style.display = 'block';
      out.textContent = 'Running inference...';
      const resp = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          context: document.getElementById('ctx').value,
          abbreviation: document.getElementById('abbr').value
        })
      });
      const data = await resp.json();
      if (!resp.ok) {
        out.textContent = 'Error: ' + (data.detail || resp.statusText);
        return;
      }
      out.innerHTML = '<strong>Expansion:</strong> ' + data.expansion +
        '<br><small>Latency: ' + data.latency_ms + ' ms | Model: ' + data.model + '</small>';
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    """Serve a lightweight HTML interface for live testing."""
    return DEMO_HTML


@app.get("/health")
def health() -> dict:
    """Report model loading status and device info."""
    return {
        "status": "ok" if STATE["adapter_loaded"] else "adapter_not_loaded",
        "base_model": MODEL_NAME,
        "adapter_path": str(ADAPTER_DIR),
        "adapter_loaded": STATE["adapter_loaded"],
        "device": STATE["device"],
        "error": STATE["error"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Expand a medical abbreviation conditioned on clinical context."""
    if not STATE["adapter_loaded"] or STATE["model"] is None or STATE["tokenizer"] is None:
        raise HTTPException(
            status_code=503,
            detail=STATE["error"] or "Model is not loaded.",
        )

    import torch

    tokenizer = STATE["tokenizer"]
    model = STATE["model"]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context: {req.context.strip()}\nAbbreviation: {req.abbreviation.strip()}",
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    expansion = tokenizer.decode(outputs[0, input_len:], skip_special_tokens=True).strip()
    return PredictResponse(
        abbreviation=req.abbreviation.strip(),
        expansion=expansion,
        latency_ms=latency_ms,
        model=f"{MODEL_NAME} + qwen_1.5b_medal_lora",
    )
