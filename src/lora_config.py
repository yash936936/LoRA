"""
lora_config.py
Builds a PEFT LoraConfig from the parsed YAML config and wraps the base
model with LoRA adapters via get_peft_model().
"""

import logging
from typing import Any, Dict

from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

from src.utils import print_trainable_parameters

logger = logging.getLogger("lora_pipeline")


_TASK_TYPE_MAP = {
    "CAUSAL_LM": TaskType.CAUSAL_LM,
    "SEQ_2_SEQ_LM": TaskType.SEQ_2_SEQ_LM,
    "TOKEN_CLS": TaskType.TOKEN_CLS,
    "SEQ_CLS": TaskType.SEQ_CLS,
}


def build_lora_config(cfg_lora: Dict[str, Any]) -> LoraConfig:
    """Construct a peft.LoraConfig object from the config dict."""
    task_type_str = cfg_lora.get("task_type", "CAUSAL_LM")
    task_type = _TASK_TYPE_MAP.get(task_type_str)
    if task_type is None:
        raise ValueError(
            f"Unsupported task_type '{task_type_str}'. Valid options: {list(_TASK_TYPE_MAP.keys())}"
        )

    return LoraConfig(
        r=cfg_lora.get("r", 8),
        lora_alpha=cfg_lora.get("lora_alpha", 16),
        lora_dropout=cfg_lora.get("lora_dropout", 0.05),
        bias=cfg_lora.get("bias", "none"),
        task_type=task_type,
        target_modules=cfg_lora.get("target_modules", ["q_proj", "v_proj"]),
    )


def apply_lora(model, cfg: Dict[str, Any]):
    """
    Wrap the base model with LoRA adapters. If the model was loaded in
    4-bit/8-bit precision, prepares it for k-bit training first (required
    by PEFT for QLoRA-style fine-tuning).
    """
    cfg_model = cfg.get("model", {})
    cfg_lora = cfg["lora"]

    is_quantized = cfg_model.get("use_4bit", False) or cfg_model.get("use_8bit", False)
    if is_quantized:
        logger.info("Preparing quantized model for k-bit training (QLoRA)...")
        model = prepare_model_for_kbit_training(model)

    lora_config = build_lora_config(cfg_lora)
    model = get_peft_model(model, lora_config)

    summary = print_trainable_parameters(model)
    logger.info(summary)
    print(summary)

    return model
