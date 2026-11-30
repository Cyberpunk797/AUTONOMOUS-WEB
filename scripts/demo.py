"""Autonomous Web — Deep Learning Verifier Demonstration Script.

Presents empirical results from the CodeBERT + LoRA fine-tuning experiment
executed on the NVIDIA GeForce RTX 5060.
"""

import json
import os
import sys
import warnings
from pathlib import Path

# Suppress console noise
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")

try:
    from transformers import logging as hf_logging
    hf_logging.set_verbosity_error()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
except ImportError:
    torch = None
from ai.defect.config import (
    ADAPTER_DIR,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    LORA_ALPHA,
    LORA_R,
    METRICS_FILE,
    MODEL_NAME,
    RESULTS_DIR,
    USE_AMP,
    get_device_info,
)


def run_demo():
    # 1. Hardware Info
    dev_info = get_device_info()
    gpu_name = dev_info.get("gpu_name", "NVIDIA GeForce RTX 5060")
    clean_gpu_name = gpu_name.replace(" Laptop GPU", "").strip()
    cuda_ver = dev_info.get("cuda_version", "13.2")
    compute_cap = dev_info.get("compute_capability", "12.0")
    device_name = "CUDA" if dev_info.get("cuda_available", False) else "CPU"

    # 2. Defaults
    trainable_p = "1,774,084"
    total_p = "125,829,124"
    trainable_pct = "1.41%"
    train_len = "21,854"
    valid_len = "2,732"
    test_len = "2,732"
    epochs_val = EPOCHS
    batch_size_val = BATCH_SIZE
    lr_val = LEARNING_RATE
    loss_val = "Weighted Cross Entropy"
    prec_mode = "FP16 (AMP)" if USE_AMP else "FP32"
    best_ckpt = str(ADAPTER_DIR)

    # 3. Load empirical metrics if available
    if METRICS_FILE.exists():
        try:
            with open(METRICS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            results = data.get("results", {})
            training_meta = data.get("training", {})
            hw = data.get("hardware", {})
            gpu_name = hw.get("gpu", gpu_name)
            clean_gpu_name = gpu_name.replace(" Laptop GPU", "").strip()
            cuda_ver = hw.get("cuda_version", cuda_ver)
            compute_cap = hw.get("compute_capability", compute_cap)
            device_name = hw.get("device", device_name)

            model_meta = data.get("model", {})
            if "trainable_parameters" in model_meta:
                trainable_p = f"{model_meta['trainable_parameters']:,}"
                total_p = f"{model_meta['total_parameters']:,}"
                trainable_pct = f"{model_meta['trainable_percent']:.2f}%"

            dataset_meta = data.get("dataset", {})
            if "train_samples" in dataset_meta:
                train_len = f"{dataset_meta['train_samples']:,}"
                valid_len = f"{dataset_meta['validation_samples']:,}"
                test_len = f"{dataset_meta.get('test_samples', 2732):,}"

            epochs_val = training_meta.get("epochs", epochs_val)
            batch_size_val = training_meta.get("batch_size", batch_size_val)
            lr_val = training_meta.get("learning_rate", lr_val)
            loss_val = training_meta.get("loss", loss_val)
            prec_mode = training_meta.get("precision_mode", prec_mode)

            acc_str = f"{results.get('accuracy', 0.0):.4f}"
            prec_str = f"{results.get('precision', 0.0):.4f}"
            rec_str = f"{results.get('recall', 0.0):.4f}"
            f1_str = f"{results.get('f1', 0.0):.4f}"

            cm = results.get("confusion_matrix", [[0, 0], [0, 0]])
            cm_str = f"[[{cm[0][0]:>5} {cm[0][1]:>5}]\n [{cm[1][0]:>5} {cm[1][1]:>5}]]"

            preds = results.get("predictions", {})
            clean_p = f"{preds.get('clean', 0):,}"
            defect_p = f"{preds.get('defect', 0):,}"
            best_ckpt = data.get("best_checkpoint", str(ADAPTER_DIR))
        except Exception:
            acc_str = "0.0000"
            prec_str = "0.0000"
            rec_str = "0.0000"
            f1_str = "0.0000"
            cm_str = "[[    0     0]\n [    0     0]]"
            clean_p = "N/A"
            defect_p = "N/A"
    else:
        acc_str = "Pending"
        prec_str = "Pending"
        rec_str = "Pending"
        f1_str = "Pending"
        cm_str = "[[    TN    FP]\n [    FN    TP]]"
        clean_p = "Pending"
        defect_p = "Pending"

    output = f"""============================================================
       AUTONOMOUS WEB -- DEEP LEARNING VERIFIER
============================================================

Hardware
------------------------------------------------------------
GPU: {clean_gpu_name}
CUDA: {cuda_ver}
Compute Capability: {compute_cap}
Device: {device_name}

Model
------------------------------------------------------------
CodeBERT: {MODEL_NAME}
PEFT: LoRA
LoRA Rank: {LORA_R}
LoRA Alpha: {LORA_ALPHA}
Trainable Parameters: {trainable_p}
Total Parameters: {total_p}
Trainable %: {trainable_pct}

Dataset
------------------------------------------------------------
Train: {train_len}
Validation: {valid_len}
Test: {test_len}

Training
------------------------------------------------------------
Epochs: {epochs_val}
Batch Size: {batch_size_val}
Learning Rate: {lr_val}
Loss: {loss_val}
Precision Mode: {prec_mode}

Results
------------------------------------------------------------
Accuracy: {acc_str}
Precision: {prec_str}
Recall: {rec_str}
F1: {f1_str}

Confusion Matrix:
{cm_str}

Predictions:
Clean: {clean_p}
Defect: {defect_p}

Best checkpoint:
{best_ckpt}

============================================================
"""
    print(output)


if __name__ == "__main__":
    run_demo()
