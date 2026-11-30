"""Measure rules, neural-only and hybrid decisions on six stored demo snippets.

This is a small ablation check, not a substitute for held-out dataset evaluation.
There are no simulated neural scores or hard-coded success percentages.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.agent.graph import run_autonomous_task
from ai.agent.scenarios import TASK_SCENARIOS
from ai.defect.infer.predict import predict


def run_three_tier_benchmark():
    start = time.perf_counter()
    examples = []
    for name, scenario in TASK_SCENARIOS.items():
        for version, key, expected in (("vulnerable", "initial_vulnerable_code", "defect"),
                                       ("repaired", "repaired_secure_code", "clean")):
            examples.append({
                "task": name, "version": version, "expected": expected,
                "decisions": {mode: predict(scenario[key], mode=mode)
                              for mode in ("rules", "neural", "hybrid")},
            })
    summary = {}
    for mode in ("rules", "neural", "hybrid"):
        available = [example for example in examples
                     if example["decisions"][mode]["label"] != "unknown"]
        correct = sum(example["decisions"][mode]["label"] == example["expected"]
                      for example in available)
        summary[mode] = {"total": len(examples), "classified": len(available),
                         "abstentions": len(examples) - len(available),
                         "correct": correct,
                         "accuracy_on_classified": correct / len(available) if available else None,
                         "accuracy_all_examples": correct / len(examples)}
    runs = [run_autonomous_task(task_key=name) for name in TASK_SCENARIOS]
    report = {
        "scope": "Six stored snippets and three fixture-repair tasks; not an unseen-code benchmark",
        "elapsed_seconds": time.perf_counter() - start,
        "detector_summary": summary, "examples": examples,
        "workflow_summary": {
            "tasks": len(runs),
            "verified": sum(run["status"] == "DELIVERED_VERIFIED" for run in runs),
            "executable_tests_passed": sum(run["test_result"]["passed"] for run in runs),
            "statuses": {run["task_key"]: run["status"] for run in runs},
        },
        "workflow_runs": runs,
    }
    output = ROOT / "results" / "three_way_benchmark_v3.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"detectors": summary, "workflow": report["workflow_summary"],
                      "report": str(output)}, indent=2))
    return report


if __name__ == "__main__":
    run_three_tier_benchmark()
