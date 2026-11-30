"""Low-Rank Adaptation (LoRA) Implementation and Parameter-Efficient Fine-Tuning (PEFT) Guide.

================================================================================
THEORETICAL FOUNDATION & MATHEMATICS OF LoRA
================================================================================

1. THE PROBLEM WITH FULL FINE-TUNING:
   CodeBERT contains ~125 million parameters. In standard full fine-tuning, every
   single weight matrix in all 12 transformer encoder layers is updated during
   gradient descent. This requires:
     - Massive GPU VRAM to store optimizer states (Adam stores 2 extra values per param)
     - Storing full duplicate copies of the 500MB+ model for every downstream task
     - Risk of catastrophic forgetting of general code semantics

2. THE LoRA MATHEMATICAL PRINCIPLE (Hu et al., 2021):
   For a dense pretrained weight matrix W_0 in R^{d x k}:
   During fine-tuning, rather than directly updating W_0, we freeze W_0 and inject
   a low-rank decomposition of the weight update delta W:

       W' = W_0 + ΔW
       ΔW = (α / r) * (B × A)

   Where:
     - W_0 in R^{d x k}  : Pretrained base model weight matrix (FROZEN)
     - B   in R^{d x r}  : Low-rank projection matrix (TRAINABLE, initialized to 0)
     - A   in R^{r x k}  : Low-rank projection matrix (TRAINABLE, Gaussian initialized)
     - r << min(d, k)    : Intrinsic rank hyperparameter (e.g., r = 8)
     - α (alpha)         : Constant scaling factor (e.g., alpha = 16)

   Why does B start at 0?
     Because B = 0 ensures ΔW = 0 at the start of training, meaning the model begins
     exact forward evaluation as the original pretrained CodeBERT before any gradient steps!

3. WHY THIS DRAMATICALLY REDUCES TRAINABLE PARAMETERS:
   For a CodeBERT hidden projection matrix where d = 768 and k = 768:
     - Full Matrix Parameters    : 768 × 768 = 589,824 parameters
     - LoRA Rank r = 8 Parameters: (768 × 8) + (8 × 768) = 6,144 + 6,144 = 12,288 parameters
     - Reduction Factor          : ~48x fewer parameters per projected layer!
   Across the entire model, we train under ~1% of total parameters while preserving
   all deep representations learned during pretraining.

================================================================================
ARCHITECTURE COMPONENT BREAKDOWN
================================================================================

                 CodeBERT Backbone (12 Layers)
                              │
            ┌─────────────────┴─────────────────┐
            │                                   │
     FROZEN WEIGHTS                       LoRA ADAPTERS
   Pretrained CodeBERT               Trainable Low-Rank Matrices
   (Attention projections,           A (r x k) and B (d x r)
    Feed-Forward, Embeddings)        on Query & Value projections
            │                                   │
            └─────────────────┬─────────────────┘
                              ▼
                   CLASSIFICATION HEAD
              (Dense -> Tanh -> Linear Head)
                  [EXPLICITLY TRAINABLE]
                              │
                              ▼
                     Clean (0) / Defect (1)

- WHAT IS FROZEN:
  The entire pretrained CodeBERT backbone (embeddings, layernorms, FFNs, key/dense projections).
- WHAT IS TRAINED:
  1. Low-rank adapter matrices (A and B) injected into Query and Value attention projections.
  2. The binary classification head on top of CodeBERT's pooler output.
"""

from typing import Dict, List, Tuple
import torch
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
)
from transformers import PreTrainedModel

from ai.defect.config import (
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    MODEL_NAME,
    TARGET_MODULES,
)


def get_lora_config(
    r: int = LORA_R,
    lora_alpha: int = LORA_ALPHA,
    lora_dropout: float = LORA_DROPOUT,
    target_modules: List[str] = TARGET_MODULES,
) -> LoraConfig:
    """Create PEFT LoRA configuration for sequence classification.

    Args:
        r: Intrinsic rank of low-rank matrices (default: 8)
        lora_alpha: Scaling factor (default: 16)
        lora_dropout: Dropout probability for LoRA layers (default: 0.10)
        target_modules: Names of module layers to inject LoRA into (['query', 'value'])

    Returns:
        LoraConfig instance configured for sequence classification
    """
    return LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        modules_to_save=["classifier"],  # Ensure classification head is trained
    )


def count_parameters(model: torch.nn.Module) -> Dict[str, float]:
    """Calculate and return exact parameter counts and percentages.

    Returns:
        Dict with total, trainable, frozen parameters and trainable percentage.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    trainable_pct = (trainable_params / total_params * 100) if total_params > 0 else 0.0

    return {
        "total": total_params,
        "trainable": trainable_params,
        "frozen": frozen_params,
        "trainable_percent": round(trainable_pct, 4),
    }


def print_lora_summary(
    model: torch.nn.Module,
    model_name: str = MODEL_NAME,
    r: int = LORA_R,
    alpha: int = LORA_ALPHA,
    dropout: float = LORA_DROPOUT,
    target_modules: List[str] = TARGET_MODULES,
) -> Dict[str, float]:
    """Print presentation-ready LoRA configuration and parameter breakdown."""
    stats = count_parameters(model)

    print("========================================")
    print("LoRA CONFIGURATION")
    print("========================================")
    print(f"\nBase model:\n{model_name}")
    print(f"\nRank:\n{r}")
    print(f"\nAlpha:\n{alpha}")
    print(f"\nDropout:\n{dropout:.2f}")
    print(f"\nTarget modules:\n{', '.join(target_modules)}")
    print("\n----------------------------------------")
    print("PARAMETERS")
    print("----------------------------------------")
    print(f"\nTotal parameters:\n{stats['total']:,}")
    print(f"\nTrainable parameters:\n{stats['trainable']:,}")
    print(f"\nTrainable percentage:\n{stats['trainable_percent']:.2f}%")
    print(f"\nFrozen parameters:\n{stats['frozen']:,}")
    print("========================================\n")

    return stats


def apply_lora_to_model(
    base_model: PreTrainedModel,
    lora_config: LoraConfig = None,
) -> PeftModel:
    """Wrap base CodeBERT model with PEFT LoRA adapters.

    Args:
        base_model: Pretrained AutoModelForSequenceClassification instance
        lora_config: Optional custom LoraConfig (defaults to get_lora_config())

    Returns:
        PeftModel with frozen backbone and trainable LoRA adapters + classifier
    """
    if lora_config is None:
        lora_config = get_lora_config()

    peft_model = get_peft_model(base_model, lora_config)

    # Verify that classifier parameters require gradients
    for name, param in peft_model.named_parameters():
        if "classifier" in name or "score" in name:
            param.requires_grad = True

    return peft_model
