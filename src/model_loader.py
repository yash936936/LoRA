"""
model_loader.py
Loads the base causal LM and matching tokenizer, optionally applying
4-bit / 8-bit quantization (QLoRA-style) via bitsandbytes.
"""

import logging
from typing import Any, Dict, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

logger = logging.getLogger("lora_pipeline")


def _build_quantization_config(cfg_model: Dict[str, Any]):
    """Build a BitsAndBytesConfig if 4-bit or 8-bit quantization is requested."""
    use_4bit = cfg_model.get("use_4bit", False)
    use_8bit = cfg_model.get("use_8bit", False)

    if use_4bit and use_8bit:
        raise ValueError("Only one of use_4bit / use_8bit can be True, not both.")

    if use_4bit:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
            if torch.cuda.is_available()
            else torch.float32,
        )
    if use_8bit:
        return BitsAndBytesConfig(load_in_8bit=True)

    return None


def load_tokenizer(cfg_model: Dict[str, Any]):
    """Load the tokenizer matching the base model, ensuring a pad token exists."""
    base_model_name = cfg_model["base_model_name"]
    trust_remote_code = cfg_model.get("trust_remote_code", False)

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name, trust_remote_code=trust_remote_code
    )

    if tokenizer.pad_token is None:
        # Many causal LMs (e.g. GPT-2, LLaMA) don't define a pad token by default.
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model(cfg_model: Dict[str, Any]):
    """Load the base causal LM, applying quantization config if requested."""
    base_model_name = cfg_model["base_model_name"]
    trust_remote_code = cfg_model.get("trust_remote_code", False)
    device_map = cfg_model.get("device_map", "auto")

    quant_config = _build_quantization_config(cfg_model)

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
    }

    if torch.cuda.is_available():
        model_kwargs["device_map"] = device_map
        if quant_config is not None:
            model_kwargs["quantization_config"] = quant_config
        else:
            model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        # CPU fallback: quantization via bitsandbytes requires a GPU, so skip it.
        logger.warning(
            "CUDA not available — loading model on CPU in float32. "
            "Quantization settings (use_4bit/use_8bit) will be ignored."
        )
        model_kwargs["torch_dtype"] = torch.float32

    logger.info(f"Loading base model '{base_model_name}' with kwargs={model_kwargs}")
    model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
    return model


def load_model_and_tokenizer(cfg: Dict[str, Any]) -> Tuple[Any, Any]:
    """Convenience wrapper: load both tokenizer and base model from config."""
    cfg_model = cfg["model"]
    tokenizer = load_tokenizer(cfg_model)
    model = load_base_model(cfg_model)
    # Keep embedding size in sync in case a pad token was newly added.
    model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer
