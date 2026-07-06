# LoRA Fine-Tuning Pipeline — Project Documentation

## 1. Context & Motivation

Full fine-tuning of large language models (LLMs) is expensive — it requires updating billions of parameters, huge GPU memory, and long training times. **LoRA (Low-Rank Adaptation)** solves this by freezing the base model weights and injecting small, trainable low-rank matrices into specific layers (typically attention projections). This reduces trainable parameters by 100–1000x while retaining most of the fine-tuning quality.

This project builds a **reusable, config-driven pipeline** to fine-tune any HuggingFace-compatible causal LLM (e.g., LLaMA, Mistral, Qwen, Gemma) on a custom dataset using LoRA, then merge/export/serve the resulting adapter.

**Goals:**
- Make fine-tuning reproducible via YAML/JSON configs (no hardcoded hyperparameters).
- Support dataset ingestion from local files (CSV/JSON/JSONL) or HuggingFace Hub.
- Support quantized base models (4-bit/8-bit via `bitsandbytes`) for low-VRAM training (QLoRA).
- Track experiments (loss curves, eval metrics) and checkpoint adapters.
- Provide inference/merge scripts to test and deploy the fine-tuned model.

**Tech Stack:**
- Python 3.10+
- `torch`, `transformers`, `peft`, `datasets`, `accelerate`, `bitsandbytes`
- `trl` (for `SFTTrainer`) — optional but recommended
- `wandb` or `tensorboard` for experiment tracking
- `fastapi` (optional) for serving inference

---

## 2. Project Structure

```
lora-finetuning-pipeline/
│
├── configs/
│   ├── base_config.yaml          # Default hyperparameters & paths
│   ├── model_llama.yaml          # Model-specific overrides
│   └── model_mistral.yaml
│
├── data/
│   ├── raw/                      # Original unprocessed datasets
│   ├── processed/                # Tokenized / formatted datasets (cached)
│   └── sample_dataset.jsonl      # Example instruction dataset
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Loads, cleans, formats, tokenizes data
│   ├── model_loader.py           # Loads base model + tokenizer (+ quantization)
│   ├── lora_config.py            # Builds PEFT LoraConfig from YAML
│   ├── trainer.py                # Wraps Trainer/SFTTrainer, training loop
│   ├── evaluator.py              # Computes eval loss, perplexity, custom metrics
│   ├── merge_adapter.py          # Merges LoRA weights into base model
│   ├── inference.py              # Loads adapter for generation/testing
│   └── utils.py                  # Logging, seed setting, config parsing
│
├── scripts/
│   ├── train.py                  # Entry point: python scripts/train.py --config configs/base_config.yaml
│   ├── evaluate.py                # Entry point for running evaluation only
│   ├── merge_and_export.py       # Entry point to merge adapter -> full model
│   └── serve.py                  # Optional FastAPI server for inference
│
├── checkpoints/
│   └── run_<timestamp>/
│       ├── adapter_model.safetensors
│       ├── adapter_config.json
│       └── training_args.bin
│
├── logs/
│   └── run_<timestamp>/          # TensorBoard / wandb logs
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── tests/
│   ├── test_data_loader.py
│   ├── test_lora_config.py
│   └── test_trainer.py
│
├── requirements.txt
├── .env.example                  # API keys (wandb, HF token)
├── .gitignore
└── README.md
```

---

## 3. File Details & Summary

| File | Responsibility |
|---|---|
| `configs/base_config.yaml` | Central place for model name, dataset path, LoRA rank/alpha/dropout, learning rate, batch size, epochs, output dirs. |
| `src/data_loader.py` | Reads raw data (CSV/JSON/JSONL/HF dataset), applies prompt templates, tokenizes, splits train/val. |
| `src/model_loader.py` | Loads base model via `AutoModelForCausalLM`, applies 4-bit/8-bit quantization config (`BitsAndBytesConfig`), loads matching tokenizer. |
| `src/lora_config.py` | Constructs `peft.LoraConfig` (rank `r`, `lora_alpha`, `target_modules`, `lora_dropout`, `bias`, `task_type`) and wraps model with `get_peft_model()`. |
| `src/trainer.py` | Sets up `TrainingArguments`/`SFTConfig`, instantiates `Trainer`/`SFTTrainer`, runs `.train()`, handles checkpointing & resuming. |
| `src/evaluator.py` | Runs validation loss, perplexity, and optional task-specific metrics (BLEU/ROUGE/accuracy). |
| `src/merge_adapter.py` | Loads base model + adapter, calls `merge_and_unload()`, saves a standalone merged model for deployment. |
| `src/inference.py` | Loads adapter (unmerged) on top of base model for quick generation testing via prompts. |
| `src/utils.py` | Seed setting, YAML config parsing, logging setup, GPU/memory diagnostics. |
| `scripts/train.py` | CLI entry point — parses config, orchestrates data → model → LoRA → trainer → save. |
| `scripts/evaluate.py` | CLI entry point for standalone evaluation of a saved checkpoint. |
| `scripts/merge_and_export.py` | CLI entry point to produce a deployable merged model (safetensors). |
| `scripts/serve.py` | Minimal FastAPI app exposing a `/generate` endpoint using the fine-tuned adapter. |
| `checkpoints/` | Stores adapter weights + configs per training run (small, since only LoRA params saved). |
| `logs/` | TensorBoard/W&B run logs for loss curves and metrics. |
| `tests/` | Unit tests to validate data formatting, LoRA config construction, and trainer setup logic. |

---

## 4. App Flow (Runtime / User Perspective)

```
User edits configs/base_config.yaml
        │
        ▼
python scripts/train.py --config configs/base_config.yaml
        │
        ▼
[1] Load & validate config
        │
        ▼
[2] Load dataset (data_loader.py)
     - Read raw file / HF dataset
     - Apply prompt template (instruction/response format)
     - Tokenize + train/val split
        │
        ▼
[3] Load base model + tokenizer (model_loader.py)
     - Optional 4-bit/8-bit quantization
     - Move to GPU / device_map="auto"
        │
        ▼
[4] Attach LoRA adapters (lora_config.py)
     - Wrap model with peft.get_peft_model()
     - Print trainable % of parameters
        │
        ▼
[5] Train (trainer.py)
     - Run training loop with checkpointing
     - Log loss/metrics to console + wandb/tensorboard
        │
        ▼
[6] Evaluate (evaluator.py)
     - Compute val loss / perplexity
        │
        ▼
[7] Save adapter to checkpoints/run_<timestamp>/
        │
        ▼
(Optional) python scripts/merge_and_export.py --checkpoint checkpoints/run_x
        │
        ▼
Merged full model saved → ready for deployment
        │
        ▼
(Optional) python scripts/serve.py → FastAPI /generate endpoint
```

---

## 5. Project Flow (Development Lifecycle)

1. **Setup**
   - Create virtual environment, install `requirements.txt`.
   - Set HF token / wandb API key in `.env`.

2. **Data Preparation**
   - Collect raw instruction/response pairs → `data/raw/`.
   - Define prompt template (e.g., Alpaca-style: `### Instruction / ### Response`).
   - Validate formatting with `tests/test_data_loader.py`.

3. **Config Definition**
   - Choose base model (e.g., `meta-llama/Llama-3-8B`).
   - Set LoRA hyperparameters: `r=8/16/32`, `alpha=16/32`, `target_modules=["q_proj","v_proj"]`, `dropout=0.05`.
   - Set training hyperparameters: learning rate (~1e-4 to 2e-4 for LoRA), batch size, gradient accumulation, epochs.

4. **Training**
   - Run `scripts/train.py`.
   - Monitor loss curves via wandb/tensorboard.
   - Adjust rank/alpha/lr if underfitting or overfitting.

5. **Evaluation**
   - Run `scripts/evaluate.py` on held-out validation set.
   - Manually spot-check generations via `src/inference.py`.

6. **Merge & Export**
   - Run `scripts/merge_and_export.py` to bake LoRA weights into the base model.
   - Push merged model to HF Hub or save locally.

7. **Deployment / Serving**
   - Run `scripts/serve.py` for a lightweight API, or integrate with vLLM/TGI for production serving.

8. **Iteration**
   - Add more data, tweak LoRA target modules/rank, re-train, compare checkpoints.

---

## 6. Key LoRA Hyperparameters Reference

| Parameter | Meaning | Typical Range |
|---|---|---|
| `r` (rank) | Dimensionality of the low-rank matrices | 4–64 |
| `lora_alpha` | Scaling factor (effective LR multiplier = alpha/r) | 8–64 |
| `lora_dropout` | Dropout applied to LoRA layers | 0.0–0.1 |
| `target_modules` | Which layers get adapters (attention proj, MLP) | `q_proj, k_proj, v_proj, o_proj` |
| `bias` | Whether to train bias terms | `none`, `all`, `lora_only` |
| `task_type` | PEFT task type | `CAUSAL_LM` |

---

## 7. Next Steps to Build This

1. Scaffold the folder structure above.
2. Implement `data_loader.py` + a sample dataset first — validate tokenization output.
3. Implement `model_loader.py` with quantization support.
4. Implement `lora_config.py` and confirm trainable parameter % looks right (should be <1–2%).
5. Wire up `trainer.py` using `SFTTrainer` from `trl` for fastest path to a working baseline.
6. Add evaluation, merging, and inference scripts.
7. Add tests and a clean `README.md` with quickstart commands.

---

*This document serves as the architectural blueprint before writing code — it defines what each module does and how data/control flow through the pipeline end-to-end.*
