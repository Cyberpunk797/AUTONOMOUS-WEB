"""Training pipeline for parameter-efficient CodeBERT fine-tuning using LoRA on NVIDIA RTX 5060.

Guarantees:
  - Enforces CUDA execution (raises RuntimeError if CUDA unavailable; never falls back to CPU).
  - Mixed precision (FP16 via torch.cuda.amp) for RTX 5060 Tensor Cores.
  - Weighted CrossEntropyLoss calculated strictly from training split class counts.
  - AdamW optimizer + linear warmup scheduler.
  - Gradient clipping (max_norm=1.0).
  - GPU memory monitoring (allocated and reserved VRAM).
  - Per-epoch validation with best checkpoint saved by validation F1 score.
  - Class-collapse detection and diagnostic reporting.
"""

import argparse
import math
import random
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

from transformers import logging as hf_logging
hf_logging.set_verbosity_error()

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase, get_linear_schedule_with_warmup

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.defect.config import (
    ADAPTER_DIR,
    BATCH_SIZE,
    EPOCHS,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    MAX_GRAD_NORM,
    MAX_LENGTH,
    METRICS_FILE,
    MODEL_NAME,
    RESULTS_DIR,
    SEED,
    TARGET_MODULES,
    TRAIN_SAMPLES,
    USE_AMP,
    VALIDATION_SAMPLES,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    get_device,
    get_device_info,
)
from ai.defect.data.dataset import DefectDataset, load_data
from ai.defect.data.audit import clean_training_records
from ai.defect.model.codebert import get_base_model, get_tokenizer
from ai.defect.model.lora import apply_lora_to_model, count_parameters, print_lora_summary


def compute_class_weights(train_records: List[Dict], device: torch.device) -> torch.Tensor:
    """Compute balanced class weights from training records only."""
    count_0 = sum(1 for r in train_records if r["target"] == 0)
    count_1 = sum(1 for r in train_records if r["target"] == 1)
    total = count_0 + count_1

    if count_0 == 0 or count_1 == 0:
        return torch.tensor([1.0, 1.0], dtype=torch.float, device=device)

    # Standard balanced class weighting: w_j = total / (num_classes * count_j)
    w0 = total / (2.0 * count_0)
    w1 = total / (2.0 * count_1)
    print(f"Class Distribution: Clean (0) = {count_0} ({count_0/total*100:.1f}%), Defect (1) = {count_1} ({count_1/total*100:.1f}%)")
    print(f"Computed Class Weights: w0 = {w0:.4f}, w1 = {w1:.4f}")
    return torch.tensor([w0, w1], dtype=torch.float, device=device)


def evaluate_during_training(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict:
    """Run validation pass and compute metrics and prediction distribution."""
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                preds = torch.argmax(logits, dim=-1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    acc = float(accuracy_score(all_labels, all_preds))
    prec = float(precision_score(all_labels, all_preds, zero_division=0))
    rec = float(recall_score(all_labels, all_preds, zero_division=0))
    f1 = float(f1_score(all_labels, all_preds, zero_division=0))
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1]).tolist()

    clean_count = sum(1 for p in all_preds if p == 0)
    defect_count = sum(1 for p in all_preds if p == 1)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
        "clean_predictions": clean_count,
        "defect_predictions": defect_count,
        "total_evaluated": len(all_labels),
    }


def train_lora_model(
    train_samples: Optional[int] = TRAIN_SAMPLES,
    valid_samples: Optional[int] = VALIDATION_SAMPLES,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    max_length: int = MAX_LENGTH,
    adapter_dir: Path = ADAPTER_DIR,
    gradient_accumulation_steps: int = GRADIENT_ACCUMULATION_STEPS,
    use_amp: bool = USE_AMP,
    log_interval: int = 50,
    metrics_path: Path = METRICS_FILE,
    seed: int = SEED,
    holdout_project: Optional[str] = None,
    full_tuning: bool = False,
    renamed_cleanup: bool = False,
) -> Tuple[torch.nn.Module, PreTrainedTokenizerBase, Dict]:
    """Execute parameter-efficient fine-tuning with LoRA on CodeBERT strictly on GPU."""
    # -------------------------------------------------------------------------
    # MANDATORY SAFETY CHECK: REFUSE TO TRAIN ON CPU
    # -------------------------------------------------------------------------
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        raise RuntimeError(
            "CUDA GPU unavailable. Refusing to run the real training experiment on CPU."
        )

    gpu_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    cap_str = f"{capability[0]}.{capability[1]}"

    print("============================================================")
    print("       AUTONOMOUS WEB — DEEP LEARNING GPU TRAINING")
    print("============================================================")
    print(f"Device: {device.type}")
    print(f"GPU: {gpu_name}")
    print(f"Compute Capability: {cap_str}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Mixed Precision (AMP): {use_amp}")
    print(f"Batch Size: {batch_size} (Grad Accum: {gradient_accumulation_steps})")
    print(f"Learning Rate: {learning_rate}")
    print(f"Epochs: {epochs}")
    print(f"Max Sequence Length: {max_length}")
    print("------------------------------------------------------------\n")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 1. Load dataset records
    print("[1/5] Loading CodeXGLUE Devign dataset...")
    train_records = load_data(split="train")
    validation = load_data(split="valid")
    test = load_data(split="test")
    if holdout_project:
        if holdout_project not in {row["project"] for row in test}:
            raise ValueError(f"Unknown held-out project: {holdout_project}")
        train_records = [row for row in train_records if row["project"] != holdout_project]
        valid_records = [row for row in validation if row["project"] != holdout_project]
        test = [row for row in test if row["project"] == holdout_project]
    else:
        valid_records = validation
    train_records = train_records[:train_samples]
    valid_records = valid_records[:valid_samples]
    heldout_inputs = validation + test
    train_records, data_cleaning = clean_training_records(train_records, heldout_inputs)
    if renamed_cleanup:
        from ai.defect.data.clones import fingerprint
        train_records, clone_counts = clean_training_records(train_records, heldout_inputs,
                                                             code_key=fingerprint)
        data_cleaning["identifier_normalization"] = clone_counts
    print(f"Training data audit: {data_cleaning}")
    print(f"Training split   : {len(train_records):,} samples")
    print(f"Validation split : {len(valid_records):,} samples")

    if not train_records or not valid_records:
        raise ValueError("Training and validation splits must be nonempty.")
    if gradient_accumulation_steps < 1 or epochs < 1 or batch_size < 1:
        raise ValueError("Epochs, batch size and accumulation steps must be positive.")

    # Class weights for loss
    class_weights = compute_class_weights(train_records, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    # 2. Tokenizer & DataLoaders with GPU-aware pin_memory
    print("\n[2/5] Initializing tokenizer and DataLoaders...")
    tokenizer = get_tokenizer(MODEL_NAME)
    train_dataset = DefectDataset(train_records, tokenizer=tokenizer, max_length=max_length)
    valid_dataset = DefectDataset(valid_records, tokenizer=tokenizer, max_length=max_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed) if full_tuning or renamed_cleanup else None,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )

    # 3. Base Model & LoRA Injection
    print("[3/5] Loading CodeBERT backbone and injecting LoRA adapters...")
    base_model = get_base_model(MODEL_NAME, num_labels=2, device=device)
    model = base_model if full_tuning else apply_lora_to_model(base_model)
    model.to(device)

    param_stats = count_parameters(model) if full_tuning else print_lora_summary(model)

    # Optimizer & Scheduler
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

    total_training_steps = math.ceil(len(train_loader) / gradient_accumulation_steps) * epochs
    warmup_steps = int(total_training_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # 4. Training Loop with GPU Monitoring & Checkpointing
    print(f"[4/5] Starting training loop ({epochs} epochs, {total_training_steps} optimization steps)...")
    best_val_f1 = -1.0
    best_metrics: Dict = {}
    adapter_path = Path(adapter_dir)
    adapter_path.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    start_train_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        optimizer.zero_grad()
        epoch_loss = 0.0

        print(f"\n==================== Epoch {epoch}/{epochs} ====================")
        allocated_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
        reserved_mb = torch.cuda.memory_reserved(0) / (1024 ** 2)
        print(f"Initial GPU Memory: Allocated = {allocated_mb:.1f} MB, Reserved = {reserved_mb:.1f} MB")

        for step, batch in enumerate(train_loader, 1):
            try:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    loss = criterion(logits, labels)
                    group_start = ((step - 1) // gradient_accumulation_steps) * gradient_accumulation_steps
                    group_size = min(gradient_accumulation_steps, len(train_loader) - group_start)
                    loss = loss / group_size

                scaler.scale(loss).backward()

                if step % gradient_accumulation_steps == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=MAX_GRAD_NORM)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale_before:
                        scheduler.step()
                    optimizer.zero_grad()

                step_loss = loss.item() * group_size
                epoch_loss += step_loss

                if step == 1 or step % log_interval == 0 or step == len(train_loader):
                    mem_alloc = torch.cuda.memory_allocated(0) / (1024 ** 2)
                    mem_res = torch.cuda.memory_reserved(0) / (1024 ** 2)
                    lr_curr = scheduler.get_last_lr()[0] if scheduler.get_last_lr() else learning_rate
                    print(
                        f"Step [{step:>4}/{len(train_loader)}] "
                        f"Loss: {step_loss:.4f} | "
                        f"LR: {lr_curr:.2e} | "
                        f"VRAM: {mem_alloc:.1f}MB alloc, {mem_res:.1f}MB res | "
                        f"Batch Dev: {input_ids.device}"
                    )

            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" in str(e).lower():
                    optimizer.zero_grad()
                    raise RuntimeError(
                        "CUDA out of memory. Reduce --batch-size; no batches were silently skipped."
                    ) from e
                else:
                    raise e

        avg_loss = epoch_loss / len(train_loader)
        epoch_dur = time.time() - epoch_start
        print(f"--- Epoch {epoch} complete in {epoch_dur:.1f}s | Avg Training Loss: {avg_loss:.4f} ---")

        # -------------------------------------------------------------
        # EVALUATE ON VALIDATION SPLIT
        # -------------------------------------------------------------
        print(f"Evaluating validation split ({len(valid_records)} samples)...")
        val_res = evaluate_during_training(model, val_loader, device=device)
        print(f"Validation Accuracy : {val_res['accuracy']:.4f}")
        print(f"Validation Precision: {val_res['precision']:.4f}")
        print(f"Validation Recall   : {val_res['recall']:.4f}")
        print(f"Validation F1-score : {val_res['f1']:.4f}")
        print(f"Confusion Matrix    : {val_res['confusion_matrix']}")
        print(f"Predictions         : Clean={val_res['clean_predictions']}, Defect={val_res['defect_predictions']}")

        # Class collapse safety check
        if val_res["clean_predictions"] == 0 or val_res["defect_predictions"] == 0:
            print("\n" + "!" * 60)
            print("WARNING: CLASS COLLAPSE DETECTED")
            print("!" * 60)
            print(f"Diagnosis:")
            print(f"  Predictions: Clean={val_res['clean_predictions']}, Defect={val_res['defect_predictions']}")
            print(f"  Training loss: {avg_loss:.4f}")
            print(f"  Class weights applied: w0={class_weights[0].item():.3f}, w1={class_weights[1].item():.3f}")
            print(f"  Learning rate: {learning_rate}")
            print("!" * 60 + "\n")
        else:
            print("Class Distribution Check: Model is actively predicting BOTH classes.")

        # Checkpoint: Save best by validation F1
        if val_res["f1"] > best_val_f1 or epoch == 1:
            best_val_f1 = val_res["f1"]
            best_metrics = val_res
            print(f">> New best validation F1: {best_val_f1:.4f}. Saving adapter checkpoint to {adapter_path}...")
            model.save_pretrained(adapter_path)
            tokenizer.save_pretrained(adapter_path)

    total_time = time.time() - start_train_time
    print(f"\n[5/5] GPU Training finished in {total_time:.1f}s.")
    print(f"Best Validation F1: {best_val_f1:.4f}")

    # Build final metrics payload
    final_payload = {
        "hardware": {
            "gpu": gpu_name,
            "cuda_version": torch.version.cuda,
            "compute_capability": cap_str,
            "device": "CUDA",
        },
        "model": {
            "name": MODEL_NAME,
            "peft": None if full_tuning else "LoRA",
            "lora_r": None if full_tuning else LORA_R,
            "lora_alpha": None if full_tuning else LORA_ALPHA,
            "lora_dropout": None if full_tuning else LORA_DROPOUT,
            "target_modules": None if full_tuning else TARGET_MODULES,
            "trainable_parameters": param_stats["trainable"],
            "total_parameters": param_stats["total"],
            "trainable_percent": param_stats["trainable_percent"],
        },
        "dataset": {
            "name": "CodeXGLUE Devign",
            "training_data_cleaning": data_cleaning,
            "train_samples": len(train_records),
            "validation_samples": len(valid_records),
            "test_samples": len(test),
        },
        "training": {
            "epochs": epochs,
            "seed": seed,
            "holdout_project": holdout_project,
            "max_length": max_length,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "loss": "Weighted Cross Entropy",
            "precision_mode": "FP16 (AMP)" if use_amp else "FP32",
            "total_time_seconds": round(total_time, 2),
        },
        "results": {
            "accuracy": round(best_metrics["accuracy"], 4),
            "precision": round(best_metrics["precision"], 4),
            "recall": round(best_metrics["recall"], 4),
            "f1": round(best_metrics["f1"], 4),
            "confusion_matrix": best_metrics["confusion_matrix"],
            "predictions": {
                "clean": best_metrics["clean_predictions"],
                "defect": best_metrics["defect_predictions"],
            },
        },
        "best_checkpoint": str(adapter_path),
    }

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)
    print(f"Metrics saved to {metrics_path}")

    # The returned in-memory model is the final epoch; inference should load best_checkpoint.
    return model, tokenizer, final_payload


def main():
    parser = argparse.ArgumentParser(description="Train CodeBERT with LoRA on RTX 5060.")
    parser.add_argument("--metrics-file", type=Path, default=METRICS_FILE)
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--train-samples", type=int, default=0, help="Training samples (0 for full)")
    parser.add_argument("--valid-samples", type=int, default=0, help="Validation samples (0 for full)")
    parser.add_argument("--grad-accum", type=int, default=GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH, help="Max sequence length")
    parser.add_argument("--adapter-dir", type=str, default=str(ADAPTER_DIR), help="Output adapter dir")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--holdout-project", help="Exclude this test project from fitting and checkpoint selection")
    parser.add_argument("--full-tuning", action="store_true", help="Update all parameters in a separate checkpoint")
    parser.add_argument("--renamed-cleanup", action="store_true", help="Also exclude identifier-renamed clone candidates")
    args = parser.parse_args()
    if args.full_tuning and Path(args.adapter_dir).resolve() == Path(ADAPTER_DIR).resolve():
        parser.error("Use a separate --adapter-dir for full tuning")

    train_lora_model(
        train_samples=args.train_samples if args.train_samples > 0 else None,
        valid_samples=args.valid_samples if args.valid_samples > 0 else None,
        epochs=args.epochs,
        gradient_accumulation_steps=args.grad_accum,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
        adapter_dir=Path(args.adapter_dir),
        metrics_path=args.metrics_file,
        seed=args.seed,
        full_tuning=args.full_tuning,
        renamed_cleanup=args.renamed_cleanup,
        holdout_project=args.holdout_project,
    )


if __name__ == "__main__":
    main()
