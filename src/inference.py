"""
inference.py
Loads a base model + (optional) LoRA adapter for quick text generation,
either for manual testing or to back the FastAPI server in scripts/serve.py.
"""

import logging
from typing import Any, Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

logger = logging.getLogger("lora_pipeline")


class InferenceEngine:
    """Wraps a (base + optional adapter) model for text generation."""

    def __init__(
        self,
        base_model_name: str,
        adapter_path: Optional[str] = None,
        trust_remote_code: bool = False,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Loading base model '{base_model_name}' for inference on {self.device}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float32 if self.device == "cpu" else torch.bfloat16,
            trust_remote_code=trust_remote_code,
        )

        tokenizer_source = adapter_path or base_model_name
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if adapter_path:
            logger.info(f"Attaching LoRA adapter from '{adapter_path}'...")
            self.model = PeftModel.from_pretrained(self.model, adapter_path)

        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> str:
        """Generate a text completion for a single prompt."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        generated = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return generated
