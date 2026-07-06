"""
trainer.py
Builds TrainingArguments and a HuggingFace Trainer (with a DataCollator for
causal LM), runs training, and saves the resulting LoRA adapter + tokenizer.
"""

import os
import logging
from typing import Any, Dict, Optional

from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

logger = logging.getLogger("lora_pipeline")


def build_training_arguments(cfg: Dict[str, Any], run_output_dir: str) -> TrainingArguments:
    """Translate the 'training' section of the config into TrainingArguments."""
    cfg_t = cfg["training"]

    has_eval = cfg.get("_has_eval_dataset", False)
    eval_strategy = cfg_t.get("eval_strategy", "steps") if has_eval else "no"

    return TrainingArguments(
        output_dir=run_output_dir,
        num_train_epochs=cfg_t.get("num_train_epochs", 3),
        per_device_train_batch_size=cfg_t.get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=cfg_t.get("per_device_eval_batch_size", 4),
        gradient_accumulation_steps=cfg_t.get("gradient_accumulation_steps", 4),
        learning_rate=cfg_t.get("learning_rate", 2e-4),
        lr_scheduler_type=cfg_t.get("lr_scheduler_type", "cosine"),
        warmup_ratio=cfg_t.get("warmup_ratio", 0.03),
        weight_decay=cfg_t.get("weight_decay", 0.0),
        optim=cfg_t.get("optim", "adamw_torch"),
        logging_steps=cfg_t.get("logging_steps", 10),
        eval_strategy=eval_strategy,
        eval_steps=cfg_t.get("eval_steps", 50) if has_eval else None,
        save_strategy=cfg_t.get("save_strategy", "steps"),
        save_steps=cfg_t.get("save_steps", 50),
        save_total_limit=cfg_t.get("save_total_limit", 3),
        fp16=cfg_t.get("fp16", False),
        bf16=cfg_t.get("bf16", False),
        gradient_checkpointing=cfg_t.get("gradient_checkpointing", True),
        report_to=cfg_t.get("report_to", "none"),
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss" if has_eval else None,
        greater_is_better=False if has_eval else None,
        remove_unused_columns=False,
        logging_dir=os.path.join(cfg["project"].get("log_dir", "logs"), cfg["project"]["run_name"]),
        seed=cfg["project"].get("seed", 42),
    )


def run_training(
    model,
    tokenizer,
    train_dataset,
    val_dataset: Optional[Any],
    cfg: Dict[str, Any],
    run_output_dir: str,
) -> Trainer:
    """
    Build the Trainer, run .train(), save the final adapter + tokenizer,
    and return the Trainer instance (useful for follow-up evaluation).
    """
    cfg["_has_eval_dataset"] = val_dataset is not None
    training_args = build_training_arguments(cfg, run_output_dir)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    logger.info("Starting training...")
    train_result = trainer.train()
    logger.info(f"Training completed. Metrics: {train_result.metrics}")

    # Save the LoRA adapter (only the small trainable weights) + tokenizer.
    final_dir = os.path.join(run_output_dir, "final_adapter")
    os.makedirs(final_dir, exist_ok=True)
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    logger.info(f"Saved final LoRA adapter to: {final_dir}")

    return trainer
