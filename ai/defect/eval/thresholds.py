"""Dependency-free binary metrics and validation-only threshold selection."""

import math
import hashlib
import json
from pathlib import Path


def binary_metrics(labels, probabilities, threshold=0.5):
    """Compute a fixed 2x2 confusion matrix, including single-class samples."""
    if not labels or len(labels) != len(probabilities):
        raise ValueError("Labels and probabilities must be nonempty and equally sized.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one.")
    counts = [[0, 0], [0, 0]]
    for label, probability in zip(labels, probabilities):
        if label not in (0, 1) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Expected binary labels and finite probabilities in [0, 1].")
        counts[label][int(probability >= threshold)] += 1
    (tn, fp), (fn, tp) = counts
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "accuracy": (tn + tp) / len(labels), "precision": precision, "recall": recall,
        "balanced_accuracy": (recall + (tn / (tn + fp) if tn + fp else 0.0)) / 2,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "confusion_matrix": counts, "sample_count": len(labels), "threshold": threshold,
    }


def select_threshold(labels, probabilities, objective="f1"):
    """Maximize the chosen validation metric; break ties by recall, then proximity to 0.5.

    Never call this on the held-out test split. Selection is not test evidence.
    """
    binary_metrics(labels, probabilities)
    if set(labels) != {0, 1}:
        raise ValueError("Threshold selection requires both classes.")
    if objective not in {"f1", "accuracy", "balanced_accuracy"}:
        raise ValueError("Unsupported threshold objective.")
    candidates = sorted({0.0, 0.5, 1.0, *probabilities})
    return max(
        (binary_metrics(labels, probabilities, value) for value in candidates),
        key=lambda m: (m[objective], m["recall"], -abs(m["threshold"] - 0.5)),
    )


def checkpoint_fingerprint(adapter_dir):
    """Identify adapter parameters and configuration without importing PyTorch."""
    digest = hashlib.sha256()
    path = Path(adapter_dir)
    files = ("adapter_config.json", "adapter_model.safetensors") if (path/"adapter_config.json").exists() else ("config.json","model.safetensors")
    for filename in files:
        with (path/filename).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def load_threshold(path, adapter_dir, max_length):
    """Reject settings selected for different weights or preprocessing."""
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    if settings["adapter_sha256"] != checkpoint_fingerprint(adapter_dir):
        raise ValueError("Threshold belongs to a different adapter.")
    if settings["max_length"] != max_length or settings["selection_split"] != "valid":
        raise ValueError("Threshold must match sequence length and be selected on validation.")
    value = settings["threshold"]
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid threshold value.")
    return value
