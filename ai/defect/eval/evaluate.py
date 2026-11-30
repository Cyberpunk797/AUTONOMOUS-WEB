"""Evaluation module for CodeBERT defect detection.

Computes:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - Confusion Matrix [[TN, FP], [FN, TP]]

Uses neural-only scores and writes separate validation/test evaluation reports.
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

from transformers import logging as hf_logging
hf_logging.set_verbosity_error()


import torch
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.defect.config import (
    ADAPTER_DIR,
    BATCH_SIZE,
    MAX_LENGTH,
    METRICS_FILE,
    MODEL_NAME,
    RESULTS_DIR,
    VALIDATION_SAMPLES,
    get_device,
)
from ai.defect.data.dataset import DefectDataset, load_data
from ai.defect.eval.thresholds import binary_metrics, select_threshold, checkpoint_fingerprint, load_threshold


def evaluate_model(
    model: torch.nn.Module,
    tokenizer,
    records: List[Dict],
    batch_size: int = BATCH_SIZE,
    max_length: int = MAX_LENGTH,
    device: Optional[torch.device] = None,
    evaluation_type: str = "smoke_test",
    save_path: Optional[Path] = None,
    threshold: float = 0.5,
    tune_threshold: bool = False,
    objective: str = "f1",
    scores_path: Optional[Path] = None,
) -> Dict:
    """Run model evaluation over records and compute classification metrics.

    Args:
        model: Evaluated PyTorch / PEFT model
        tokenizer: CodeBERT tokenizer
        records: List of test/validation records
        batch_size: Evaluation batch size
        max_length: Maximum sequence length
        device: Device (CPU/CUDA)
        evaluation_type: 'smoke_test' or 'full_test'
        save_path: Destination JSON file for metrics

    Returns:
        Dictionary containing real computed metrics
    """
    if device is None:
        device = get_device()

    model.to(device)
    model.eval()

    dataset = DefectDataset(records, tokenizer=tokenizer, max_length=max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    y_true: List[int] = []
    y_pred: List[int] = []
    y_probs: List[float] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds = (probs[:, 1] >= threshold).long()

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            y_probs.extend(probs[:, 1].cpu().tolist())

    default_metrics = binary_metrics(y_true, y_probs, 0.5)
    if tune_threshold:
        threshold = select_threshold(y_true, y_probs, objective=objective)["threshold"]
        y_pred = [int(value >= threshold) for value in y_probs]
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    print("========================================")
    print("EVALUATION")
    print("========================================")
    print(f"\nAccuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nConfusion Matrix:\n")
    print(f"[[{cm[0][0]:>4} {cm[0][1]:>4}]   [TN  FP]")
    print(f" [{cm[1][0]:>4} {cm[1][1]:>4}]]  [FN  TP]")
    print("========================================\n")

    metrics_payload = {
        "evaluation_type": evaluation_type,
        "threshold": threshold,
        "threshold_selected_on_this_split": tune_threshold,
        "threshold_objective": objective if tune_threshold else None,
        "default_threshold_metrics": default_metrics,
        "engine": "codebert_lora_neural_only",
        "max_length": max_length,
        "selection_comparison": {metric: select_threshold(y_true, y_probs, metric) for metric in ("accuracy", "f1", "balanced_accuracy")} if tune_threshold else None,
        "sample_count": len(records),
        "metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
        },
        "confusion_matrix": {
            "true_negatives_tn": cm[0][0],
            "false_positives_fp": cm[0][1],
            "false_negatives_fn": cm[1][0],
            "true_positives_tp": cm[1][1],
            "matrix": cm,
        },
        "baseline_comparison": {
            "architecture": "microsoft/codebert-base + binary sequence head",
            "status": "LoRA adapter fine-tuned",
        },
    }

    if scores_path:
        scores_path = Path(scores_path)
        scores_path.parent.mkdir(parents=True, exist_ok=True)
        scores_path.write_text(json.dumps({"evaluation_type": evaluation_type,
                                          "max_length": max_length,
                                          "labels": y_true, "probabilities": y_probs}, indent=2),
                               encoding="utf-8")
        metrics_payload["scores_path"] = str(scores_path)

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)
        print(f"Metrics saved to: {save_path}")

    return metrics_payload


def load_adapter_for_eval(
    adapter_dir: Path = ADAPTER_DIR,
    base_model_name: str = MODEL_NAME,
    device: Optional[torch.device] = None,
):
    """Load saved PEFT LoRA adapter for standalone evaluation."""
    if device is None:
        device = get_device()

    adapter_path = Path(adapter_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"LoRA adapter not found at {adapter_path}. Run training first:\n"
            f"    python ai/defect/train/train.py"
        )

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, local_files_only=True)
    if not (adapter_path / "adapter_config.json").exists():
        model = AutoModelForSequenceClassification.from_pretrained(adapter_path, local_files_only=True)
        return model.to(device), tokenizer
    base_model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name,
        num_labels=2,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.to(device)
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Evaluate neural scores; tune on validation, freeze for test.")
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--samples", type=int, default=0, help="0 means the entire split")
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--tune-threshold", action="store_true")
    parser.add_argument("--objective", choices=["f1", "accuracy", "balanced_accuracy"], default="f1")
    parser.add_argument("--threshold-file", type=Path, help="Write on validation; read on test")
    parser.add_argument("--scores-output", type=Path, help="Save raw labels/scores for reproducibility")
    parser.add_argument("--output", type=Path, help="Separate report; historical training metrics stay intact")
    parser.add_argument("--holdout-project", help="Validate on other projects and test only on this project")
    args = parser.parse_args()
    if args.tune_threshold and (args.split != "valid" or not args.threshold_file):
        parser.error("Tune only on --split valid and provide --threshold-file.")
    threshold = 0.5
    fingerprint = checkpoint_fingerprint(args.adapter_dir)
    if args.threshold_file and not args.tune_threshold:
        threshold = load_threshold(args.threshold_file, args.adapter_dir, args.max_length)
    records = load_data(split=args.split)
    if args.holdout_project:
        if args.holdout_project not in {row["project"] for row in records}:
            parser.error("Unknown project for selected split")
        records = [row for row in records if (row["project"] == args.holdout_project) == (args.split == "test")]
    records = records[:args.samples or None]
    model, tokenizer = load_adapter_for_eval(args.adapter_dir)
    report = evaluate_model(model, tokenizer, records, device=get_device(),
                            max_length=args.max_length, threshold=threshold,
                            tune_threshold=args.tune_threshold, objective=args.objective, scores_path=args.scores_output,
                            evaluation_type=f"{args.split}_neural_only" + (f"_holdout_{args.holdout_project}" if args.holdout_project else ""),
                            save_path=args.output or RESULTS_DIR / f"evaluation_{args.split}.json")
    if (args.adapter_dir / "model.safetensors").exists() and not (args.adapter_dir / "adapter_config.json").exists():
        report["engine"] = "codebert_full_finetune"
        report["baseline_comparison"]["status"] = "full classifier fine-tuned"
        (args.output or RESULTS_DIR / f"evaluation_{args.split}.json").write_text(json.dumps(report, indent=2))
    if args.tune_threshold:
        settings = {"threshold": report["threshold"], "selection_split": "valid",
                    "sample_count": len(records), "objective": args.objective,
                    "adapter_sha256": fingerprint, "max_length": args.max_length,
                    "base_model": MODEL_NAME}
        args.threshold_file.parent.mkdir(parents=True, exist_ok=True)
        args.threshold_file.write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
