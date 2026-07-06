"""
tests/test_trainer.py
Unit tests for src/trainer.py's build_training_arguments() — verifies config
values are translated correctly into TrainingArguments without needing to
run an actual training loop.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.trainer import build_training_arguments


def _base_cfg(has_eval=True):
    return {
        "project": {"run_name": "test_run", "log_dir": "logs", "seed": 42},
        "training": {
            "num_train_epochs": 2,
            "per_device_train_batch_size": 2,
            "per_device_eval_batch_size": 2,
            "gradient_accumulation_steps": 2,
            "learning_rate": 1e-4,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.03,
            "weight_decay": 0.0,
            "optim": "adamw_torch",
            "logging_steps": 5,
            "eval_strategy": "steps",
            "eval_steps": 20,
            "save_strategy": "steps",
            "save_steps": 20,
            "save_total_limit": 2,
            "fp16": False,
            "bf16": False,
            "gradient_checkpointing": True,
            "report_to": "none",
        },
        "_has_eval_dataset": has_eval,
    }


def test_build_training_arguments_with_eval():
    cfg = _base_cfg(has_eval=True)
    args = build_training_arguments(cfg, "checkpoints/test_run")
    assert args.num_train_epochs == 2
    assert args.per_device_train_batch_size == 2
    assert args.learning_rate == 1e-4
    assert args.eval_strategy == "steps"
    assert args.load_best_model_at_end is True
    assert args.metric_for_best_model == "eval_loss"


def test_build_training_arguments_without_eval():
    cfg = _base_cfg(has_eval=False)
    args = build_training_arguments(cfg, "checkpoints/test_run")
    assert args.eval_strategy == "no"
    assert args.load_best_model_at_end is False


if __name__ == "__main__":
    test_build_training_arguments_with_eval()
    test_build_training_arguments_without_eval()
    print("All trainer tests passed.")
