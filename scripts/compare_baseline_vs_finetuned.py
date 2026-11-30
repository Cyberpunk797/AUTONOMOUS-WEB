"""Compare Pretrained Baseline CodeBERT vs. Fine-Tuned LoRA Model.

Evaluates both models on the exact same validation/test dataset split on the
NVIDIA GeForce RTX 5060 GPU and stores the benchmark metrics in results/comparison.json.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

# Suppress verbose warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")

from transformers import logging as hf_logging
hf_logging.set_verbosity_error()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ai.defect.config import (
    ADAPTER_DIR,
    BATCH_SIZE,
    MAX_LENGTH,
    MODEL_NAME,
    RESULTS_DIR,
    get_device,
    get_device_info,
)
from ai.defect.data.dataset import DefectDataset, load_data

COMPARISON_JSON = RESULTS_DIR / "comparison.json"


def evaluate_single_model(
    model: torch.nn.Module,
    tokenizer,
    records: List[Dict],
    device: torch.device,
    batch_size: int = 32,
    max_length: int = MAX_LENGTH,
) -> Dict:
    """Evaluate a model on records and measure inference speed and metrics."""
    model.to(device)
    model.eval()

    dataset = DefectDataset(records, tokenizer=tokenizer, max_length=max_length)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
    )

    y_true: List[int] = []
    y_pred: List[int] = []
    y_probs: List[float] = []

    start_time = time.perf_counter()

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                preds = torch.argmax(logits, dim=-1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            y_probs.extend(probs[:, 1].cpu().tolist())

    total_eval_time = time.perf_counter() - start_time
    ms_per_sample = (total_eval_time / len(records)) * 1000.0 if records else 0.0

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred).tolist()

    clean_count = sum(1 for p in y_pred if p == 0)
    defect_count = sum(1 for p in y_pred if p == 1)

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
        "predictions": {
            "clean": clean_count,
            "defect": defect_count,
        },
        "evaluation_time_seconds": round(total_eval_time, 2),
        "latency_ms_per_sample": round(ms_per_sample, 2),
    }


def run_comparison(
    split: str = "valid",
    samples: int = 0,
    batch_size: int = 32,
    adapter_dir: Path = ADAPTER_DIR,
    output_file: Path = COMPARISON_JSON,
):
    """Run baseline vs. fine-tuned comparison and save results to comparison.json."""
    device = get_device()
    dev_info = get_device_info()

    print("============================================================")
    print("   AUTONOMOUS WEB -- BASELINE vs FINETUNED BENCHMARK TEST")
    print("============================================================")
    print(f"Device             : {device.type.upper()}")
    print(f"GPU                : {dev_info.get('gpu_name', 'N/A')}")
    print(f"Compute Capability : {dev_info.get('compute_capability', 'N/A')}")
    print(f"CUDA Version       : {dev_info.get('cuda_version', 'N/A')}")
    print(f"Dataset Split      : {split}")

    # 1. Load data
    print("\n[1/4] Loading evaluation records...")
    records = load_data(split=split, limit=samples if samples > 0 else None)
    print(f"Loaded {len(records):,} samples for fair comparative evaluation.")

    # 2. Evaluate Baseline Model (Pretrained CodeBERT with Untrained Head)
    print("\n[2/4] Evaluating Baseline CodeBERT (Untrained Classification Head)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    baseline_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )
    baseline_metrics = evaluate_single_model(
        model=baseline_model,
        tokenizer=tokenizer,
        records=records,
        device=device,
        batch_size=batch_size,
    )
    del baseline_model
    torch.cuda.empty_cache()
    print(f"Baseline F1-Score: {baseline_metrics['f1_score']:.4f} (Acc: {baseline_metrics['accuracy']:.4f})")

    # 3. Evaluate Fine-Tuned Model (CodeBERT + LoRA Checkpoint)
    print("\n[3/4] Evaluating Fine-Tuned CodeBERT + LoRA Checkpoint...")
    adapter_path = Path(adapter_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter not found at {adapter_path}. Train first!")

    ft_tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    base_for_lora = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )
    finetuned_model = PeftModel.from_pretrained(base_for_lora, adapter_path)
    finetuned_metrics = evaluate_single_model(
        model=finetuned_model,
        tokenizer=ft_tokenizer,
        records=records,
        device=device,
        batch_size=batch_size,
    )
    del finetuned_model, base_for_lora
    torch.cuda.empty_cache()
    print(f"Fine-Tuned F1-Score: {finetuned_metrics['f1_score']:.4f} (Acc: {finetuned_metrics['accuracy']:.4f})")

    # 4. Compute Delta Improvements
    delta = {
        "accuracy_delta": round(finetuned_metrics["accuracy"] - baseline_metrics["accuracy"], 4),
        "precision_delta": round(finetuned_metrics["precision"] - baseline_metrics["precision"], 4),
        "recall_delta": round(finetuned_metrics["recall"] - baseline_metrics["recall"], 4),
        "f1_score_delta": round(finetuned_metrics["f1_score"] - baseline_metrics["f1_score"], 4),
        "tp_defects_detected_gain": (
            finetuned_metrics["confusion_matrix"][1][1] - baseline_metrics["confusion_matrix"][1][1]
        ),
    }

    comparison_payload = {
        "hardware": {
            "gpu": dev_info.get("gpu_name"),
            "cuda_version": dev_info.get("cuda_version"),
            "compute_capability": dev_info.get("compute_capability"),
            "device": device.type.upper(),
        },
        "dataset": {
            "name": "CodeXGLUE Devign",
            "split": split,
            "sample_count": len(records),
        },
        "baseline_codebert": {
            "model_architecture": "microsoft/codebert-base",
            "head_status": "Untrained / Randomly Initialized",
            **baseline_metrics,
        },
        "finetuned_lora": {
            "model_architecture": "microsoft/codebert-base + LoRA",
            "adapter_checkpoint": str(adapter_path),
            **finetuned_metrics,
        },
        "delta_improvement": delta,
    }

    # Save to JSON
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2)
    print(f"\n[4/4] Comparison benchmarks saved successfully to: {output_file}")

    # Display Side-by-Side Table
    b_cm = baseline_metrics["confusion_matrix"]
    f_cm = finetuned_metrics["confusion_matrix"]

    print("\n" + "=" * 70)
    print("       SIDE-BY-SIDE BENCHMARK COMPARISON TABLE")
    print("=" * 70)
    print(f"{'Metric':<25} | {'Baseline CodeBERT':<18} | {'Fine-Tuned LoRA':<18} | {'Improvement':<12}")
    print("-" * 70)
    print(f"{'Accuracy':<25} | {baseline_metrics['accuracy']:<18.4f} | {finetuned_metrics['accuracy']:<18.4f} | {delta['accuracy_delta']:>+10.4f}")
    print(f"{'Precision (Defect)':<25} | {baseline_metrics['precision']:<18.4f} | {finetuned_metrics['precision']:<18.4f} | {delta['precision_delta']:>+10.4f}")
    print(f"{'Recall (Defect)':<25} | {baseline_metrics['recall']:<18.4f} | {finetuned_metrics['recall']:<18.4f} | {delta['recall_delta']:>+10.4f}")
    print(f"{'F1-Score (Defect)':<25} | {baseline_metrics['f1_score']:<18.4f} | {finetuned_metrics['f1_score']:<18.4f} | {delta['f1_score_delta']:>+10.4f}")
    print(f"{'True Positives (Caught)':<25} | {b_cm[1][1]:<18} | {f_cm[1][1]:<18} | {delta['tp_defects_detected_gain']:>+10d}")
    print(f"{'False Negatives (Missed)':<25} | {b_cm[1][0]:<18} | {f_cm[1][0]:<18} | {f_cm[1][0] - b_cm[1][0]:>+10d}")
    print(f"{'Clean Predictions':<25} | {baseline_metrics['predictions']['clean']:<18} | {finetuned_metrics['predictions']['clean']:<18} | {'-':>10}")
    print(f"{'Defect Predictions':<25} | {baseline_metrics['predictions']['defect']:<18} | {finetuned_metrics['predictions']['defect']:<18} | {'-':>10}")
    print(f"{'Eval Time':<25} | {str(baseline_metrics['evaluation_time_seconds']) + 's':<18} | {str(finetuned_metrics['evaluation_time_seconds']) + 's':<18} | {'-':>10}")
    print(f"{'Latency per Sample':<25} | {str(baseline_metrics['latency_ms_per_sample']) + 'ms':<18} | {str(finetuned_metrics['latency_ms_per_sample']) + 'ms':<18} | {'-':>10}")
    print("=" * 70 + "\n")

    return comparison_payload


def main():
    parser = argparse.ArgumentParser(description="Compare Baseline CodeBERT vs Fine-Tuned LoRA.")
    parser.add_argument("--split", type=str, default="valid", help="Split to evaluate: valid or test")
    parser.add_argument("--samples", type=int, default=0, help="Number of samples to evaluate (0 for full)")
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size")
    parser.add_argument("--adapter-dir", type=str, default=str(ADAPTER_DIR), help="Path to adapter checkpoint")
    parser.add_argument("--output", type=str, default=str(COMPARISON_JSON), help="Output JSON path")
    args = parser.parse_args()

    run_comparison(
        split=args.split,
        samples=args.samples,
        batch_size=args.batch_size,
        adapter_dir=Path(args.adapter_dir),
        output_file=Path(args.output),
    )


if __name__ == "__main__":
    main()
