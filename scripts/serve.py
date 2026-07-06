#!/usr/bin/env python
"""
scripts/serve.py
Minimal FastAPI server exposing a /generate endpoint backed by a base model
(+ optional LoRA adapter, + optional merged model).

Usage:
    python scripts/serve.py --config configs/base_config.yaml \\
        --adapter_path checkpoints/run_20250101_120000/final_adapter

    # Or serve a merged (standalone) model instead of base+adapter:
    python scripts/serve.py --config configs/base_config.yaml \\
        --merged_model_path checkpoints/run_20250101_120000/merged_model

Then:
    curl -X POST http://localhost:8000/generate \\
        -H "Content-Type: application/json" \\
        -d '{"prompt": "### Instruction:\\nWhat is LoRA?\\n\\n### Response:\\n"}'
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from src.utils import load_config
from src.inference import InferenceEngine

app = FastAPI(title="LoRA Fine-Tuned Model Server")
engine: InferenceEngine = None
default_gen_cfg = {}


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = None
    temperature: float = None
    top_p: float = None
    do_sample: bool = None


class GenerateResponse(BaseModel):
    generated_text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    text = engine.generate(
        prompt=request.prompt,
        max_new_tokens=request.max_new_tokens or default_gen_cfg.get("max_new_tokens", 200),
        temperature=request.temperature or default_gen_cfg.get("temperature", 0.7),
        top_p=request.top_p or default_gen_cfg.get("top_p", 0.9),
        do_sample=request.do_sample if request.do_sample is not None else default_gen_cfg.get("do_sample", True),
    )
    return GenerateResponse(generated_text=text)


def parse_args():
    parser = argparse.ArgumentParser(description="Serve a fine-tuned LoRA model via FastAPI")
    parser.add_argument("--config", type=str, required=True, help="Path to base YAML config")
    parser.add_argument("--override", type=str, default=None, help="Optional override YAML config")
    parser.add_argument("--adapter_path", type=str, default=None, help="Path to a saved LoRA adapter directory")
    parser.add_argument("--merged_model_path", type=str, default=None, help="Path to a merged standalone model")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main():
    global engine, default_gen_cfg
    args = parse_args()
    cfg = load_config(args.config, args.override)
    default_gen_cfg = cfg.get("inference", {})

    if args.merged_model_path:
        base_model_name = args.merged_model_path
        adapter_path = None
    else:
        base_model_name = cfg["model"]["base_model_name"]
        adapter_path = args.adapter_path

    engine = InferenceEngine(
        base_model_name=base_model_name,
        adapter_path=adapter_path,
        trust_remote_code=cfg["model"].get("trust_remote_code", False),
    )

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
