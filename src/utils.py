"""
utils.py
Shared utility functions: config loading/merging, seed setting, logging setup,
and misc helpers used across the pipeline.
"""

import os
import sys
import copy
import random
import logging
import datetime
from typing import Any, Dict, Optional

import yaml
import numpy as np


def load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML file into a dict. Raises a clear error if the file is missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        data = {}
    return data


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge `override` into `base`.
    Values in `override` take precedence. Nested dicts are merged, not replaced.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(base_config_path: str, override_config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load the base config and optionally merge an override config on top of it.
    """
    base_cfg = load_yaml(base_config_path)
    if override_config_path:
        override_cfg = load_yaml(override_config_path)
        merged = deep_merge(base_cfg, override_cfg)
        return merged
    return base_cfg


def set_seed(seed: int = 42) -> None:
    """Set random seeds across python, numpy, and torch (if available) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        # torch may not be installed in lightweight/test environments
        pass


def get_run_name(run_name: Optional[str] = None) -> str:
    """Return a run name, auto-generating a timestamp-based one if not provided."""
    if run_name:
        return run_name
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"run_{timestamp}"


def setup_logging(log_dir: str, run_name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Configure a logger that writes to both console and a log file at
    <log_dir>/<run_name>/pipeline.log
    """
    run_log_dir = os.path.join(log_dir, run_name)
    os.makedirs(run_log_dir, exist_ok=True)
    log_file = os.path.join(run_log_dir, "pipeline.log")

    logger = logging.getLogger("lora_pipeline")
    logger.setLevel(level)
    logger.handlers.clear()  # avoid duplicate handlers on repeated calls

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def ensure_dir(path: str) -> str:
    """Create a directory if it doesn't exist and return its path."""
    os.makedirs(path, exist_ok=True)
    return path


def print_trainable_parameters(model) -> str:
    """
    Return a human-readable string summarizing how many parameters are
    trainable vs. total, and the percentage. Useful for sanity-checking
    that LoRA is actually freezing the base model.
    """
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    pct = 100 * trainable_params / all_params if all_params > 0 else 0.0
    return (
        f"trainable params: {trainable_params:,} || "
        f"all params: {all_params:,} || "
        f"trainable%: {pct:.4f}"
    )
