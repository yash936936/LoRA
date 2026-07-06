#!/usr/bin/env python
"""
scripts/evaluate.py
Standalone evaluation entry point — loads a base model + saved LoRA adapter
checkpoint and reports eval loss / perplexity on a validation dataset.

Usage:
    python scripts/evaluate.py --config configs/base_config.yaml \\
        --adapter_path checkpoints/run_20250101_120000/final_adapter
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
from peft import PeftModel

from src.utils import load_config, set_seed, setup_logging
from src.model_loader import load_base_model, load_tokenizer
from src.data_loader import load_and_prepare_dataset
from src.evaluator import evaluate_model


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone LoRA adapter evaluation script")
    parser.add_argument("--config", type=str, required=True, help="Path to base YAML config")
    parser.add_argument("--override", type=str, default=None, help="Optional override YAML config")
    parser.add_argument("--adapter_path", type=str, required=True, help="Path to a saved LoRA adapter directory")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.override)

    logger = setup_logging(cfg["project"].get("log_dir", "logs"), "eval_run")
    set_seed(cfg["project"].get("seed", 42))

    logger.info(f"Loading base model '{cfg['model']['base_model_name']}'...")
    base_model = load_base_model(cfg["model"])
    tokenizer = load_tokenizer(cfg["model"])
    base_model.resize_token_embeddings(len(tokenizer))

    logger.info(f"Attaching adapter from '{args.adapter_path}'...")
    model = PeftModel.from_pretrained(base_model, args.adapter_path)

    logger.info("Loading and preparing dataset for evaluation...")
    _, val_dataset = load_and_prepare_dataset(cfg, tokenizer)
    if val_dataset is None:
        raise ValueError(
            "No validation dataset available. Set data.val_file or data.val_split_ratio > 0 in the config."
        )

    training_args = TrainingArguments(
        output_dir=os.path.join(cfg["project"].get("output_dir", "checkpoints"), "eval_tmp"),
        per_device_eval_batch_size=cfg["training"].get("per_device_eval_batch_size", 4),
        report_to="none",
    )
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    metrics = evaluate_model(trainer, val_dataset)
    logger.info(f"Final evaluation metrics: {metrics}")
    print(metrics)


if __name__ == "__main__":
    main()
