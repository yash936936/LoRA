#!/usr/bin/env python
"""
scripts/train.py
Main entry point for LoRA fine-tuning.

Usage:
    python scripts/train.py --config configs/base_config.yaml
    python scripts/train.py --config configs/base_config.yaml --override configs/model_llama.yaml
"""

import os
import sys
import argparse

# Allow running as `python scripts/train.py` from the project root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_config, set_seed, get_run_name, setup_logging, ensure_dir
from src.model_loader import load_model_and_tokenizer
from src.lora_config import apply_lora
from src.data_loader import load_and_prepare_dataset
from src.trainer import run_training
from src.evaluator import evaluate_model


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning training script")
    parser.add_argument("--config", type=str, required=True, help="Path to base YAML config")
    parser.add_argument("--override", type=str, default=None, help="Optional override YAML config")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.override)

    run_name = get_run_name(cfg["project"].get("run_name"))
    cfg["project"]["run_name"] = run_name

    logger = setup_logging(cfg["project"].get("log_dir", "logs"), run_name)
    logger.info(f"Loaded config from '{args.config}'" + (f" + override '{args.override}'" if args.override else ""))
    logger.info(f"Run name: {run_name}")

    set_seed(cfg["project"].get("seed", 42))

    run_output_dir = ensure_dir(os.path.join(cfg["project"].get("output_dir", "checkpoints"), run_name))

    # 1. Load model + tokenizer
    logger.info("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(cfg)

    # 2. Apply LoRA
    logger.info("Applying LoRA adapters...")
    model = apply_lora(model, cfg)

    # 3. Load & prepare dataset
    logger.info("Loading and preparing dataset...")
    train_dataset, val_dataset = load_and_prepare_dataset(cfg, tokenizer)
    logger.info(f"Train examples: {len(train_dataset)}, Val examples: {len(val_dataset) if val_dataset else 0}")

    # 4. Train
    trainer = run_training(model, tokenizer, train_dataset, val_dataset, cfg, run_output_dir)

    # 5. Evaluate (if val set available)
    if val_dataset is not None:
        evaluate_model(trainer)

    logger.info("Pipeline finished successfully.")
    logger.info(f"Adapter checkpoint saved under: {os.path.join(run_output_dir, 'final_adapter')}")


if __name__ == "__main__":
    main()
