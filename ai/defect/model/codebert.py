"""CodeBERT model and tokenizer loader for defect detection.

Uses microsoft/codebert-base with a binary classification head:
  0 = clean / secure
  1 = defect / vulnerable

Architecture:
  Source Code
       ↓
  CodeBERT Tokenizer (RoBERTa architecture, byte-level BPE)
       ↓
  CodeBERT Backbone (12 layers, 768 hidden dimension, 12 attention heads)
       ↓
  Pooler / [CLS] Classification Representation
       ↓
  Classification Head (Dense -> Tanh -> Dropout -> Linear -> 2 logits)
       ↓
  2 Logits [Clean, Defect]
"""

from typing import Dict, Tuple, Union

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from ai.defect.config import (
    MAX_LENGTH,
    MODEL_NAME,
    NUM_LABELS,
    get_device,
)


def get_tokenizer(model_name: str = MODEL_NAME) -> PreTrainedTokenizerBase:
    """Load and return the pretrained CodeBERT tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer


def get_base_model(
    model_name: str = MODEL_NAME,
    num_labels: int = NUM_LABELS,
    device: Union[str, torch.device, None] = None,
) -> PreTrainedModel:
    """Load pretrained CodeBERT with an initialized sequence classification head.

    Args:
        model_name: Hugging Face model identifier (default: microsoft/codebert-base)
        num_labels: 2 for binary defect detection
        device: Target torch device (cuda or cpu)

    Returns:
        AutoModelForSequenceClassification instance
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
    )
    if device is not None:
        model = model.to(device)
    return model


def tokenize_code(
    code: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_LENGTH,
    device: Union[str, torch.device, None] = None,
) -> Dict[str, torch.Tensor]:
    """Tokenize a source code string into input_ids and attention_mask tensors.

    Args:
        code: Source code snippet
        tokenizer: Pretrained CodeBERT tokenizer
        max_length: Maximum sequence length (default 256)
        device: Target torch device

    Returns:
        Dict with input_ids [1, max_length] and attention_mask [1, max_length]
    """
    inputs = tokenizer(
        code,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    if device is not None:
        inputs = {k: v.to(device) for k, v in inputs.items()}
    return inputs


def test_forward_pass(
    model: PreTrainedModel,
    inputs: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    """Execute a forward pass and return logits and logits shape."""
    model.eval()
    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        logits = outputs.logits
    return logits, tuple(logits.shape)
