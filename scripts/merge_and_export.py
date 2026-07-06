#!/usr/bin/env python
"""
scripts/merge_and_export.py
Merges a trained LoRA adapter into its base model and saves a standalone
deployable model (no PEFT dependency required at inference time).

Usage:
    python scripts/merge_and_export.py --config configs/base_config.yaml \\
        --adapter_path checkpoints/run_20250101_120000/final_adapter \\
        --output_dir checkpoints/run_20250101_120000/merged_model
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_config, setup_logging
from src.merge_adapter import merge_lora_adapter


def parse_args():
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter into its base model")
    parser.add_argument("--config", type=str, required=True, help="Path to base YAML config")
    parser.add_argument("--override", type=str, default=None, help="Optional override YAML config")
    parser.add_argument("--adapter_path", type=str, required=True, help="Path to saved LoRA adapter directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the merged model")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.override)

    logger = setup_logging(cfg["project"].get("log_dir", "logs"), "merge_run")

    base_model_name = cfg["model"]["base_model_name"]
    trust_remote_code = cfg["model"].get("trust_remote_code", False)

    logger.info(
        f"Merging adapter '{args.adapter_path}' into base model '{base_model_name}' -> '{args.output_dir}'"
    )
    output_path = merge_lora_adapter(
        base_model_name=base_model_name,
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        trust_remote_code=trust_remote_code,
    )

    logger.info(f"Done. Merged model available at: {output_path}")
    print(f"Merged model saved to: {output_path}")


if __name__ == "__main__":
    main()
