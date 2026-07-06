"""
tests/test_lora_config.py
Unit tests for src/lora_config.py — verifies LoraConfig is built correctly
from a config dict, without needing to load a real model.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from peft import LoraConfig, TaskType
from src.lora_config import build_lora_config


def test_build_lora_config_defaults():
    cfg_lora = {}
    lora_cfg = build_lora_config(cfg_lora)
    assert isinstance(lora_cfg, LoraConfig)
    assert lora_cfg.r == 8
    assert lora_cfg.lora_alpha == 16
    assert lora_cfg.lora_dropout == 0.05
    assert lora_cfg.bias == "none"
    assert lora_cfg.task_type == TaskType.CAUSAL_LM


def test_build_lora_config_custom_values():
    cfg_lora = {
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.1,
        "bias": "all",
        "task_type": "CAUSAL_LM",
        "target_modules": ["q_proj", "v_proj"],
    }
    lora_cfg = build_lora_config(cfg_lora)
    assert lora_cfg.r == 32
    assert lora_cfg.lora_alpha == 64
    assert lora_cfg.lora_dropout == 0.1
    assert lora_cfg.bias == "all"
    # PEFT normalizes target_modules into a set internally, so compare as sets.
    assert set(lora_cfg.target_modules) == {"q_proj", "v_proj"}


def test_build_lora_config_invalid_task_type():
    cfg_lora = {"task_type": "NOT_A_REAL_TASK"}
    try:
        build_lora_config(cfg_lora)
        assert False, "Expected ValueError for invalid task_type"
    except ValueError:
        pass


if __name__ == "__main__":
    test_build_lora_config_defaults()
    test_build_lora_config_custom_values()
    test_build_lora_config_invalid_task_type()
    print("All lora_config tests passed.")
