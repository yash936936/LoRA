"""
evaluator.py
Runs evaluation on a validation dataset: computes eval loss and perplexity,
and optionally other metrics.
"""

import math
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger("lora_pipeline")


def evaluate_model(trainer, eval_dataset: Optional[Any] = None) -> Dict[str, float]:
    """
    Run trainer.evaluate() and compute perplexity from the eval loss.
    Returns a dict of metrics.
    """
    if eval_dataset is None and trainer.eval_dataset is None:
        logger.warning("No evaluation dataset available — skipping evaluation.")
        return {}

    metrics = trainer.evaluate(eval_dataset=eval_dataset) if eval_dataset is not None else trainer.evaluate()

    eval_loss = metrics.get("eval_loss")
    if eval_loss is not None:
        try:
            metrics["perplexity"] = math.exp(eval_loss)
        except OverflowError:
            metrics["perplexity"] = float("inf")

    logger.info(f"Evaluation metrics: {metrics}")
    return metrics
