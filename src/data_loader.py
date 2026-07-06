"""
data_loader.py
Loads raw datasets (JSONL/JSON/CSV or HuggingFace Hub datasets), applies a
prompt template, tokenizes examples, and returns train/validation splits
ready for the Trainer.
"""

import os
import json
import logging
from typing import Any, Dict, Optional, Tuple

from datasets import Dataset, load_dataset

logger = logging.getLogger("lora_pipeline")


PROMPT_TEMPLATES = {
    "alpaca": {
        "with_input": (
            "Below is an instruction that describes a task, paired with an input "
            "that provides further context. Write a response that appropriately "
            "completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}"
        ),
        "no_input": (
            "Below is an instruction that describes a task. Write a response "
            "that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Response:\n{output}"
        ),
    },
    "chatml": {
        "with_input": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{instruction}\n{input}<|im_end|>\n"
            "<|im_start|>assistant\n{output}<|im_end|>"
        ),
        "no_input": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{instruction}<|im_end|>\n"
            "<|im_start|>assistant\n{output}<|im_end|>"
        ),
    },
}


def _format_example(example: Dict[str, Any], template_name: str, cfg_data: Dict[str, Any]) -> str:
    """Format a single example dict into a single training text string."""
    instruction_field = cfg_data.get("instruction_field", "instruction")
    input_field = cfg_data.get("input_field", "input")
    output_field = cfg_data.get("output_field", "output")

    instruction = example.get(instruction_field, "") or ""
    input_text = example.get(input_field, "") or ""
    output_text = example.get(output_field, "") or ""

    if template_name == "raw":
        # No template — assume the field already contains full text (e.g. "text")
        return example.get("text", f"{instruction}\n{input_text}\n{output_text}")

    templates = PROMPT_TEMPLATES.get(template_name)
    if templates is None:
        raise ValueError(
            f"Unknown prompt_template '{template_name}'. "
            f"Available options: {list(PROMPT_TEMPLATES.keys()) + ['raw']}"
        )

    if input_text.strip():
        return templates["with_input"].format(
            instruction=instruction, input=input_text, output=output_text
        )
    return templates["no_input"].format(instruction=instruction, output=output_text)


def _load_raw_dataset(file_path: str) -> Dataset:
    """
    Load a dataset from a local file (.jsonl/.json/.csv) or a HuggingFace Hub
    dataset identifier (if the path doesn't exist locally).
    """
    if file_path is None:
        raise ValueError("data.train_file must be set in the config.")

    if os.path.exists(file_path):
        ext = os.path.splitext(file_path)[1].lower()
        if ext in (".jsonl", ".json"):
            records = []
            with open(file_path, "r", encoding="utf-8") as f:
                # Support both JSONL (one object per line) and a JSON array.
                first_char = f.read(1)
                f.seek(0)
                if first_char == "[":
                    records = json.load(f)
                else:
                    for line in f:
                        line = line.strip()
                        if line:
                            records.append(json.loads(line))
            return Dataset.from_list(records)
        elif ext == ".csv":
            return load_dataset("csv", data_files=file_path, split="train")
        else:
            raise ValueError(f"Unsupported file extension: {ext}")
    else:
        # Treat as a HuggingFace Hub dataset identifier
        logger.info(f"'{file_path}' not found locally — attempting to load from HuggingFace Hub.")
        return load_dataset(file_path, split="train")


def load_and_prepare_dataset(
    cfg: Dict[str, Any],
    tokenizer,
) -> Tuple[Dataset, Optional[Dataset]]:
    """
    Main entry point: loads raw data, formats with the prompt template,
    tokenizes, and returns (train_dataset, val_dataset).
    """
    cfg_data = cfg["data"]
    train_file = cfg_data.get("train_file")
    val_file = cfg_data.get("val_file")
    max_seq_length = cfg_data.get("max_seq_length", 512)
    template_name = cfg_data.get("prompt_template", "alpaca")

    raw_train = _load_raw_dataset(train_file)
    raw_val = _load_raw_dataset(val_file) if val_file else None

    if raw_val is None:
        val_ratio = cfg_data.get("val_split_ratio", 0.1)
        if val_ratio and val_ratio > 0 and len(raw_train) > 1:
            split = raw_train.train_test_split(test_size=val_ratio, seed=cfg["project"].get("seed", 42))
            raw_train, raw_val = split["train"], split["test"]
        else:
            raw_val = None

    def _format_and_tokenize(example: Dict[str, Any]) -> Dict[str, Any]:
        text = _format_example(example, template_name, cfg_data)
        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=max_seq_length,
            padding="max_length",
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    logger.info(f"Formatting & tokenizing train set ({len(raw_train)} examples)...")
    train_dataset = raw_train.map(
        _format_and_tokenize,
        remove_columns=raw_train.column_names,
        desc="Tokenizing train split",
    )

    val_dataset = None
    if raw_val is not None:
        logger.info(f"Formatting & tokenizing validation set ({len(raw_val)} examples)...")
        val_dataset = raw_val.map(
            _format_and_tokenize,
            remove_columns=raw_val.column_names,
            desc="Tokenizing validation split",
        )

    return train_dataset, val_dataset
