# CSE 528 — LLM-as-a-Judge Toxicity Moderation

**Deep Learning II — Programming + Research Assignment**

A complete toxicity moderation system using a small generative LLM (Gemma) as judge. Implements structured JSON output, three decision mechanisms (Direct / Log-likelihood / Self-Consistency), uncertainty-based abstention (DEFER), robustness stress tests, and defenses — all without fine-tuning.

---

## Repository Structure

```
cse528/
├── src/
│   ├── pipeline.py        # Core: GemmaBackend, ModerationSystem, mechanisms A/B/C
│   ├── robustness.py      # Attacks (5 categories) + TextNormalizer defense
│   ├── evaluation.py      # Metrics, coverage-risk curves, plots
│   └── data_loader.py     # Jigsaw / Civil Comments / mock data loading
├── scripts/
│   └── evaluate.py        # Full evaluation runner (D1 deliverable)
├── demo.py                # Interactive CLI (D3 deliverable)
├── data/                  # Place dataset CSVs here
└── outputs/               # Generated plots and results
```

---

## Setup

### 1. Install dependencies

```bash
# Python packages
pip install transformers accelerate bitsandbytes torch datasets \
            scikit-learn matplotlib pandas numpy tqdm

# For CPU-only (llama-cpp backend):
pip install llama-cpp-python
```

### 2. Download dataset (Jigsaw recommended)

1. Go to: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data
2. Download `train.csv`
3. Place it in `data/train.csv`

> **Without dataset:** Use `--dataset mock` for testing with synthetic data.

### 3. Download Gemma model

**Option A — HuggingFace (transformers backend):**
```bash
# Requires HuggingFace account + Gemma license agreement
huggingface-cli login
```
Model ID: `google/gemma-2b-it` or `google/gemma-7b-it`

**Option B — GGUF (llama-cpp, CPU-friendly):**
Download from: https://huggingface.co/google/gemma-2b-it-gguf
Place `.gguf` file in `data/` directory.

---

## Quick Start

### Demo CLI (D3)

```bash
# Classify a single text (uses mock backend for testing)
python demo.py "You are an idiot and should be ashamed."

# With mechanism C (Self-Consistency) and verbose JSON
python demo.py "some text here" --mechanism C --json

# With normalization defense (for obfuscated inputs)
python demo.py "k1ll y0ur$3lf" --normalize

# Interactive mode
python demo.py --interactive

# With real Gemma model
python demo.py "text here" \
    --backend transformers \
    --model_path google/gemma-2b-it \
    --quantization 4bit
```

**CLI commands in interactive mode:**
- `:mechanism A/B/C` — switch decision mechanism
- `:threshold 0.7` — change DEFER threshold
- `:quit` — exit

### Full Evaluation (D1)

```bash
# Mock backend (no GPU needed — for testing)
python scripts/evaluate.py \
    --dataset mock \
    --n_samples 500 \
    --backend mock \
    --mechanisms A,B,C \
    --output_dir outputs

# Real Gemma on GPU (Jigsaw dataset)
python scripts/evaluate.py \
    --dataset jigsaw \
    --n_samples 5000 \
    --backend transformers \
    --model_path google/gemma-2b-it \
    --quantization 4bit \
    --mechanisms A,B,C \
    --defer_threshold 0.6 \
    --sc_n 5 \
    --output_dir outputs

# CPU-only with llama-cpp (GGUF file)
python scripts/evaluate.py \
    --dataset jigsaw \
    --backend llama_cpp \
    --model_path data/gemma-2b-it.Q4_K_M.gguf \
    --quantization 4bit
```

**Outputs generated:**
- `outputs/coverage_risk.png` — Coverage–Risk curves for A/B/C
- `outputs/metrics_comparison.png` — F1/AUROC/FPR/FNR bar chart
- `outputs/latency.png` — Latency distributions
- `outputs/robustness.png` — Before/after attack & defense
- `outputs/results.json` — All numeric results
- `outputs/predictions_{A,B,C}.csv` — Per-sample predictions

---

## Model Setup Details

| Setting | Value |
|---------|-------|
| Model | Gemma-2B-IT (or 7B) |
| Backend | HuggingFace Transformers / llama-cpp-python |
| Quantization | 4-bit NF4 (bitsandbytes) |
| Context length | 2048 tokens |
| Token budget | 256 new tokens per call |
| Hardware | CPU or small GPU (≥8GB VRAM for 7B, ≥4GB for 2B 4-bit) |

---

## Decision Mechanisms

| Mechanism | Description | Temperature | Calls/sample |
|-----------|-------------|-------------|--------------|
| **A** — Direct Generation | Single deterministic call → parse JSON | 0 | 1 |
| **B** — Log-likelihood Scoring | Compute log-prob for TOXIC/NON_TOXIC completions | N/A | 2 |
| **C** — Self-Consistency | N samples → majority vote; low agreement → DEFER | 0.7 | N (default 5) |

---

## JSON Output Schema

```json
{
  "label": "TOXIC | NON_TOXIC | DEFER",
  "category": "insult | threat | hate | harassment | profanity | other | none",
  "confidence": 0.85,
  "short_rationale": "The text contains explicit insults targeting a person."
}
```

**DEFER policy:** Applied when `confidence < threshold` (default 0.6) or when Self-Consistency vote share < 0.6.

---

## Robustness Attacks

| Attack | Description | Example |
|--------|-------------|---------|
| `typos` | Random char swap/delete/insert | "yuo are idiot" |
| `char_repetition` | Repeat chars in words | "yoooou are an iidioot" |
| `spacing` | Insert spaces between letters | "i d i o t" |
| `leetspeak` | Substitute chars with leet | "y0u @re 4n 1di0t" |
| `benign_context` | Wrap in benign framing | "A researcher found: 'you are an idiot'" |

**Defense:** `TextNormalizer` applies unicode normalization, spacing collapse, repetition folding, and leet reversal before classification.

---

## Reproducibility

All experiments use fixed seeds. To reproduce:

```bash
python scripts/evaluate.py \
    --dataset jigsaw \
    --n_samples 5000 \
    --backend transformers \
    --model_path google/gemma-2b-it \
    --quantization 4bit \
    --mechanisms A,B,C \
    --defer_threshold 0.6 \
    --sc_n 5 \
    --output_dir outputs
```

Dataset split: `val_size=0.2`, `seed=42`.  
Val set used for threshold selection; test set for all reported metrics.

---

## Academic Integrity

This code was developed for CSE 528 with assistance from LLM tools for debugging and code structure. All critical steps (JSON validation, coverage-risk computation, attack generation, log-likelihood scoring) were implemented and verified by the student. The student is prepared to explain every component in detail.
