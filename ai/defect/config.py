"""Central configuration for Autonomous Web defect detection pipeline.

Uses pathlib for platform-independent paths.
All hyperparameters and model constants are defined here.
"""

from pathlib import Path

def _load_torch():
    """Keep configuration and offline tools usable without importing the ML stack."""
    try:
        import torch
        return torch
    except ImportError:
        return None


# Base directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
AI_DEFECT_ROOT = PROJECT_ROOT / "ai" / "defect"

# Dataset paths (Devign dataset from CodeXGLUE)
DATA_DIR = PROJECT_ROOT / "data" / "devign"
TRAIN_FILE = DATA_DIR / "train.jsonl"
VALID_FILE = DATA_DIR / "valid.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"

# Output directories
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_FILE = RESULTS_DIR / "metrics.json"
SAMPLE_FILE = RESULTS_DIR / "sample.json"
ADAPTER_DIR = AI_DEFECT_ROOT / "model" / "adapter"

# Backbone Model
MODEL_NAME = "microsoft/codebert-base"
NUM_LABELS = 2  # Binary classification: 0 = clean, 1 = defect
MAX_LENGTH = 256

# LoRA (PEFT) Hyperparameters
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.10
TARGET_MODULES = ["query", "value"]

# Training Hyperparameters
TRAIN_SAMPLES = None        # None = full training dataset (21,854 samples)
VALIDATION_SAMPLES = None   # None = full validation dataset (2,732 samples)
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0
GRADIENT_ACCUMULATION_STEPS = 1
USE_AMP = True             # Mixed precision (torch.cuda.amp)
SEED = 42


def is_cuda_functional() -> bool:
    """Check if CUDA is available AND device kernels can actually execute."""
    torch = _load_torch()
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        t = torch.zeros(1, device="cuda")
        del t
        return True
    except Exception:
        return False


def get_device():
    """Return functional CUDA GPU or raise RuntimeError.

    Per strict safety requirement: Never silently train on CPU.
    """
    torch = _load_torch()
    if torch is not None and torch.cuda.is_available() and is_cuda_functional():
        return torch.device("cuda")
    else:
        raise RuntimeError(
            "CUDA GPU unavailable. Refusing to run the real training experiment on CPU."
        )


def get_inference_device():
    """Return CUDA device if available, otherwise CPU for inference/verification."""
    torch = _load_torch()
    if torch is not None and torch.cuda.is_available() and is_cuda_functional():
        return torch.device("cuda")
    if torch is not None:
        return torch.device("cpu")
    return "cpu"


def get_device_info() -> dict:
    """Return dictionary with device details for logging."""
    torch = _load_torch()
    if torch is None:
        return {
            "cuda_available": False,
            "cuda_functional": False,
            "device": "cpu",
            "gpu_name": "NONE",
            "compute_capability": "NONE",
            "cuda_version": "NONE",
        }

    cuda_avail = torch.cuda.is_available()
    functional = is_cuda_functional() if cuda_avail else False
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "NONE"
    
    if cuda_avail:
        cap = torch.cuda.get_device_capability(0)
        capability_str = f"{cap[0]}.{cap[1]}"
        cuda_version = torch.version.cuda
    else:
        capability_str = "NONE"
        cuda_version = "NONE"

    return {
        "cuda_available": cuda_avail,
        "cuda_functional": functional,
        "device": "cuda" if functional else "cpu",
        "gpu_name": gpu_name,
        "compute_capability": capability_str,
        "cuda_version": cuda_version,
    }
