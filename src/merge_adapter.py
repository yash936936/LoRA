"""
merge_adapter.py
Loads a base model + a trained LoRA adapter and merges the adapter weights
into the base model, producing a standalone deployable model (no PEFT
dependency needed at inference time).
"""

import os
import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

logger = logging.getLogger("lora_pipeline")


def merge_lora_adapter(
    base_model_name: str,
    adapter_path: str,
    output_dir: str,
    trust_remote_code: bool = False,
) -> str:
    """
    Merge LoRA weights from `adapter_path` into the base model
    `base_model_name`, and save the merged full model to `output_dir`.
    Returns the output_dir path.
    """
    logger.info(f"Loading base model '{base_model_name}' for merging...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
        trust_remote_code=trust_remote_code,
    )

    logger.info(f"Loading adapter from '{adapter_path}'...")
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)

    logger.info("Merging adapter weights into base model...")
    merged_model = peft_model.merge_and_unload()

    os.makedirs(output_dir, exist_ok=True)
    merged_model.save_pretrained(output_dir)

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.save_pretrained(output_dir)

    logger.info(f"Merged model saved to: {output_dir}")
    return output_dir
