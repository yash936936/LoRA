# LoRA Fine-Tuning Pipeline

A config-driven pipeline to fine-tune HuggingFace causal LLMs using LoRA (and QLoRA for 4-bit/8-bit quantized training). See `LoRA_FineTuning_Pipeline.md` for the full architecture/documentation.

---

## 1. Requirements

- Python 3.10+
- A CUDA-capable GPU is recommended for real models (LLaMA/Mistral/etc.) and required for 4-bit/8-bit quantization (`bitsandbytes`).
- CPU-only works fine for the default smoke-test config (`gpt2`), just slower.

---

## 2. Setup

```bash
# 1. Unzip and enter the project
unzip lora-finetuning-pipeline.zip
cd lora-finetuning-pipeline

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Configure environment variables (only needed for gated models / wandb)
cp .env.example .env
# edit .env and add your HF_TOKEN / WANDB_API_KEY if needed
```

---

## 3. Quick Start (CPU-friendly smoke test with GPT-2)

The default `configs/base_config.yaml` is preconfigured to fine-tune `gpt2` on the small bundled sample dataset (`data/raw/sample_dataset.jsonl`) — this runs on CPU in a few minutes and is meant to verify the whole pipeline works end-to-end before you point it at a large model.

```bash
python scripts/train.py --config configs/base_config.yaml
```

What happens:
1. Loads `gpt2` + tokenizer.
2. Wraps it with LoRA adapters (`target_modules: ["c_attn"]`).
3. Loads and tokenizes `data/raw/sample_dataset.jsonl`, auto-splitting 10% for validation.
4. Trains for 3 epochs, evaluating/saving checkpoints periodically.
5. Saves the final adapter to `checkpoints/run_<timestamp>/final_adapter/`.

---

## 4. Fine-Tuning a Real Model (e.g. LLaMA-3 or Mistral-7B with QLoRA)

```bash
python scripts/train.py \
  --config configs/base_config.yaml \
  --override configs/model_llama.yaml
```

Or for Mistral:

```bash
python scripts/train.py \
  --config configs/base_config.yaml \
  --override configs/model_mistral.yaml
```

Notes:
- These overrides enable `use_4bit: true` (QLoRA) and set LLaMA/Mistral-appropriate `target_modules`.
- Gated models (e.g. Meta LLaMA) require `huggingface-cli login` or `HF_TOKEN` set in `.env`.
- Adjust `data.train_file` in the config (or pass your own override) to point at your dataset.

### Using your own dataset
Put a JSONL file with `instruction` / `input` / `output` fields at `data/raw/your_dataset.jsonl`, then either edit `configs/base_config.yaml`'s `data.train_file`, or create a small override YAML:

```yaml
data:
  train_file: "data/raw/your_dataset.jsonl"
```

---

## 5. Evaluate a Saved Checkpoint

```bash
python scripts/evaluate.py \
  --config configs/base_config.yaml \
  --adapter_path checkpoints/run_20250101_120000/final_adapter
```

---

## 6. Merge the LoRA Adapter into the Base Model

Merging "bakes" the adapter into the base weights, producing a standalone model you can deploy without the `peft` library.

```bash
python scripts/merge_and_export.py \
  --config configs/base_config.yaml \
  --adapter_path checkpoints/run_20250101_120000/final_adapter \
  --output_dir checkpoints/run_20250101_120000/merged_model
```

---

## 7. Serve the Model for Inference

**Option A — serve base model + adapter directly (no merge needed):**
```bash
python scripts/serve.py \
  --config configs/base_config.yaml \
  --adapter_path checkpoints/run_20250101_120000/final_adapter
```

**Option B — serve the merged standalone model:**
```bash
python scripts/serve.py \
  --config configs/base_config.yaml \
  --merged_model_path checkpoints/run_20250101_120000/merged_model
```

Then query it:
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "### Instruction:\nWhat is LoRA?\n\n### Response:\n"}'
```

---

## 8. Running Tests

Tests are written as plain assert-based scripts (no pytest dependency required, though pytest works too).

```bash
# Run individually
python tests/test_data_loader.py
python tests/test_lora_config.py
python tests/test_trainer.py

# Or, if you have pytest installed:
pip install pytest
pytest tests/ -v
```

---

## 9. Project Structure

```
lora-finetuning-pipeline/
├── configs/                # YAML configs (base + model-specific overrides)
├── data/                    # Raw & processed datasets
├── src/                     # Core library code
├── scripts/                 # CLI entry points (train/evaluate/merge/serve)
├── checkpoints/             # Saved adapters & merged models (created at runtime)
├── logs/                    # Training logs (created at runtime)
├── notebooks/               # Exploratory analysis notebook
├── tests/                   # Unit tests
├── requirements.txt
├── .env.example
└── README.md
```

See `LoRA_FineTuning_Pipeline.md` for full file-by-file documentation, app flow, and project flow diagrams.

---

## 10. Common Issues & Troubleshooting

| Issue | Fix |
|---|---|
| `CUDA not available` warning | Expected on CPU-only machines; quantization (4-bit/8-bit) is skipped automatically. Training still works, just slower. |
| `OutOfMemoryError` | Lower `per_device_train_batch_size`, increase `gradient_accumulation_steps`, enable `use_4bit`, or reduce `max_seq_length`. |
| Gated model 403 error | Run `huggingface-cli login` or set `HF_TOKEN` in `.env`. |
| `bitsandbytes` import error on CPU-only / non-Linux systems | 4-bit/8-bit quantization requires a CUDA GPU + Linux; set `use_4bit: false` and `use_8bit: false` in the config to skip it. |
| Validation metrics missing | Ensure `data.val_split_ratio > 0` or provide `data.val_file` explicitly. |
