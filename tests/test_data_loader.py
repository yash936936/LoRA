"""
tests/test_data_loader.py
Unit tests for prompt formatting and dataset loading logic in src/data_loader.py.
These tests use a fake/mock tokenizer so they run fast without needing a real model.
"""

import os
import sys
import json
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import _format_example, _load_raw_dataset, load_and_prepare_dataset


class FakeTokenizer:
    """Minimal tokenizer stand-in exposing just what data_loader.py needs."""

    pad_token_id = 0

    def __call__(self, text, truncation=True, max_length=512, padding="max_length"):
        # Fake tokenization: split on whitespace, cap at max_length, pad with 0s.
        tokens = text.split()[:max_length]
        input_ids = [hash(tok) % 1000 for tok in tokens]
        input_ids = input_ids + [0] * (max_length - len(input_ids))
        attention_mask = [1] * len(tokens) + [0] * (max_length - len(tokens))
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def test_format_example_alpaca_with_input():
    example = {"instruction": "Translate", "input": "Hello", "output": "Bonjour"}
    cfg_data = {"instruction_field": "instruction", "input_field": "input", "output_field": "output"}
    text = _format_example(example, "alpaca", cfg_data)
    assert "### Instruction:" in text
    assert "Translate" in text
    assert "### Input:" in text
    assert "Hello" in text
    assert "Bonjour" in text


def test_format_example_alpaca_no_input():
    example = {"instruction": "Say hi", "input": "", "output": "Hi!"}
    cfg_data = {"instruction_field": "instruction", "input_field": "input", "output_field": "output"}
    text = _format_example(example, "alpaca", cfg_data)
    assert "### Input:" not in text
    assert "Say hi" in text
    assert "Hi!" in text


def test_format_example_raw():
    example = {"text": "Just plain text."}
    text = _format_example(example, "raw", {})
    assert text == "Just plain text."


def test_load_raw_dataset_jsonl():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"instruction": "a", "input": "", "output": "b"}) + "\n")
        f.write(json.dumps({"instruction": "c", "input": "", "output": "d"}) + "\n")
        path = f.name

    try:
        ds = _load_raw_dataset(path)
        assert len(ds) == 2
        assert ds[0]["instruction"] == "a"
    finally:
        os.remove(path)


def test_load_and_prepare_dataset_splits_val():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for i in range(10):
            f.write(json.dumps({"instruction": f"q{i}", "input": "", "output": f"a{i}"}) + "\n")
        path = f.name

    try:
        cfg = {
            "project": {"seed": 42},
            "data": {
                "train_file": path,
                "val_file": None,
                "val_split_ratio": 0.2,
                "prompt_template": "alpaca",
                "max_seq_length": 16,
                "instruction_field": "instruction",
                "input_field": "input",
                "output_field": "output",
            },
        }
        tokenizer = FakeTokenizer()
        train_ds, val_ds = load_and_prepare_dataset(cfg, tokenizer)
        assert len(train_ds) == 8
        assert len(val_ds) == 2
        assert "input_ids" in train_ds.column_names
        assert "labels" in train_ds.column_names
    finally:
        os.remove(path)


if __name__ == "__main__":
    test_format_example_alpaca_with_input()
    test_format_example_alpaca_no_input()
    test_format_example_raw()
    test_load_raw_dataset_jsonl()
    test_load_and_prepare_dataset_splits_val()
    print("All data_loader tests passed.")
