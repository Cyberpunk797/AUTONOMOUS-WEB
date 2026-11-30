"""Neural defect scoring with explicit rule findings and honest fallback metadata."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Union

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.defect.config import (
    ADAPTER_DIR,
    MAX_LENGTH,
    MODEL_NAME,
    get_inference_device,
)

def _load_dl_stack():
    """Import expensive optional dependencies only when neural scoring is requested."""
    global torch, PeftModel, AutoModelForSequenceClassification, AutoTokenizer
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Neural scoring requires PyTorch, Transformers and PEFT.") from exc


# Module-level model cache to avoid reloading weights on every call
_CACHED_MODEL = None
_CACHED_TOKENIZER = None
_CACHED_KEY = None


def load_inference_pipeline(
    adapter_dir: Union[str, Path] = ADAPTER_DIR,
    base_model_name: str = MODEL_NAME,
    device=None,
):
    """Load and cache the trained LoRA adapter and tokenizer."""
    global _CACHED_MODEL, _CACHED_TOKENIZER, _CACHED_KEY

    _load_dl_stack()

    if device is None:
        device = get_inference_device()

    adapter_path = Path(adapter_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"\n[ERROR] LoRA adapter checkpoint not found at: {adapter_path}\n"
            f"Please run the training pipeline first to save the adapter:\n"
            f"    python ai/defect/train/train.py\n"
        )

    cache_key = (str(adapter_path.resolve()), base_model_name, str(device))
    if _CACHED_MODEL is None or _CACHED_TOKENIZER is None or _CACHED_KEY != cache_key:
        tokenizer = AutoTokenizer.from_pretrained(adapter_path, local_files_only=True)
        if (adapter_path / "adapter_config.json").is_file():
            base_model = AutoModelForSequenceClassification.from_pretrained(
                base_model_name, num_labels=2, local_files_only=True)
            model = PeftModel.from_pretrained(base_model, adapter_path, local_files_only=True)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(adapter_path, local_files_only=True)
        model.to(device)
        model.eval()
        _CACHED_TOKENIZER = tokenizer
        _CACHED_MODEL = model
        _CACHED_KEY = cache_key

    return _CACHED_MODEL, _CACHED_TOKENIZER, device


from ai.defect.infer.security import analyze_security
from ai.defect.eval.thresholds import load_threshold


def predict(code: str, adapter_dir=ADAPTER_DIR, device=None, *, mode="hybrid",
            threshold=0.5, strict=False, max_length=MAX_LENGTH, threshold_file=None) -> dict:
    """Score C/C++ code without presenting lexical rules as neural confidence.

    hybrid: model decision plus independent high-risk rule findings.
    neural: model only, for reproducible dataset evaluation.
    rules: offline findings only; no findings means unknown, never proven clean.
    Neural loading failures are returned in fallback_reason (or raised in strict mode).
    """
    if mode == "neural_full":
        return predict(code, adapter_dir=PROJECT_ROOT / ".artifacts/codebert_accuracy_full",
                       device=device, mode="neural", threshold=threshold, strict=strict,
                       max_length=512, threshold_file=threshold_file)
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Provide a nonempty code string.")
    if mode not in {"hybrid", "neural", "rules"}:
        raise ValueError("mode must be hybrid, neural, or rules")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    if not 4 <= max_length <= 512:
        raise ValueError("max_length must be between 4 and 512")
    if threshold_file is not None:
        threshold = load_threshold(threshold_file, adapter_dir, max_length)
    findings = analyze_security(code) if mode != "neural" else []
    probability = None
    failure = None
    truncated = False
    if mode != "rules":
        try:
            model, tokenizer, dev = load_inference_pipeline(adapter_dir, device=device)
            token_count = len(tokenizer.encode(code, add_special_tokens=True))
            truncated = token_count > max_length
            inputs = tokenizer(code, truncation=True, max_length=max_length,
                               padding=True, return_tensors="pt")
            with torch.inference_mode():
                outputs = model(**{key: value.to(dev) for key, value in inputs.items()})
                probability = float(torch.softmax(outputs.logits.float(), dim=-1)[0, 1].item())
                if not math.isfinite(probability):
                    probability = None
                    raise ValueError("Model returned a non-finite probability.")
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Neural inference failed: {exc}") from exc
            failure = f"{type(exc).__name__}: {exc}"
    neural_defect = probability is not None and probability >= threshold
    label = "defect" if findings or neural_defect else ("clean" if probability is not None else "unknown")
    # Truncation leaves an unexamined suffix: do not certify the entire input.
    if truncated and label == "clean":
        label = "unknown"
    return {
        "class": {"clean": 0, "defect": 1, "unknown": -1}[label], "label": label,
        "clean_probability": None if probability is None else round(1 - probability, 6),
        "defect_probability": None if probability is None else round(probability, 6),
        "neural_defect_probability": None if probability is None else round(probability, 6),
        "engine": ("codebert_full_finetune" if (Path(adapter_dir) / "model.safetensors").is_file()
                   else "codebert_lora") if probability is not None else "security_rules",
        "mode": mode, "threshold": threshold, "model_available": probability is not None,
        "fallback_reason": failure, "findings": findings, "input_truncated": truncated,
        "probability_kind": "neural_softmax_uncalibrated" if probability is not None else "unavailable",
        "decision_source": "security_rules" if findings else ("neural" if probability is not None else "insufficient_evidence"),
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze C/C++ code; model failures are visible.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--code", help="Source code string")
    source.add_argument("--file", type=Path, help="Analyze a source file")
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--mode", choices=["hybrid", "neural", "rules"], default="hybrid")
    parser.add_argument("--threshold-file", type=Path)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--strict", action="store_true", help="Fail if neural scoring is unavailable")
    args = parser.parse_args()
    code = args.file.read_text(encoding="utf-8") if args.file else args.code
    print(json.dumps(predict(code, adapter_dir=args.adapter_dir, mode=args.mode, threshold=args.threshold, strict=args.strict,
                             max_length=args.max_length, threshold_file=args.threshold_file), indent=2))


if __name__ == "__main__":
    main()
