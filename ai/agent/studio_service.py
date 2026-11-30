"""Read-only data for the Studio UI, kept separate from HTTP and graph code."""

import json
import shutil
import urllib.request
from pathlib import Path

from ai.agent.graph_runtime import runtime_info
from ai.agent.scenarios import TASK_SCENARIOS
from ai.defect.config import ADAPTER_DIR

ROOT = Path(__file__).resolve().parents[2]


def status():
    """Report actual installed capabilities without loading CodeBERT into memory."""
    models = []
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=0.7) as response:
            models = [item["name"] for item in json.load(response).get("models", [])]
    except (OSError, ValueError, KeyError):
        pass
    return {
        "status": "online", "engine": "Autonomous Web Studio 4", "graph": runtime_info(),
        "compiler": shutil.which("gcc") or shutil.which("clang"),
        "adapter_present": (ADAPTER_DIR / "adapter_model.safetensors").is_file(),
        "ollama_models": models, "ollama_available": bool(models),
        "supported_language": "C / C++ defect review; executable C acceptance tests",
    }


def examples():
    """Supply teaching fixtures with clear provenance, not generated answers."""
    return {"examples": [{"key": key, "objective": item["objective"],
                           "filename": item["target_filename"],
                           "title": item["title"], "cwe": item["cwe"],
                           "difficulty": item["difficulty"], "summary": item["summary"],
                           "repair_explanation": item["repair_explanation"],
                           "api_changed": item.get("api_changed", False),
                           "vulnerable": item["initial_vulnerable_code"],
                           "repaired": item["repaired_secure_code"], "tests": item["c_test"]}
                          for key, item in TASK_SCENARIOS.items()]}


def evaluations():
    """Read named reports only; request paths cannot select arbitrary files."""
    files = {"thresholds": "upgrade_threshold_comparison.json", "audit": "data_audit.json",
             "workflow": "e2e_evaluation_v3.json", "transfer": "research_qemu_test.json",
             "pilot": "repair_pilot_controls_summary.json",
             "small_coder": "qwen05_summary.json", "large_coder": "qwen15_summary.json",
             "small_prefill": "qwen05_prefill_summary.json", "large_prefill": "qwen15_prefill_summary.json",
             "transfer_matrix": "transfer_matrix.json", "tuning_comparison": "matched_tuning.json"}
    results = {}
    for key, filename in files.items():
        path = ROOT / "results" / filename
        results[key] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    return {"reports": results, "scope": "Saved experiment reports, not live performance guarantees"}
