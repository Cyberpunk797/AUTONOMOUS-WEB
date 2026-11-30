"""Run both transfer directions at three seeds, reusing completed stages."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def execute(module, args):
    subprocess.run([sys.executable, "-m", module, *map(str,args)], cwd=ROOT,
                   env={**os.environ,"HF_HUB_OFFLINE":"1"},check=True)


def main():
    rows = []
    for target in ("qemu","FFmpeg"):
        for seed in (42,43,44):
            stem = f"research_{target}_{seed}"
            adapter = ROOT / ".artifacts" / f"research-{target}-{seed}"
            metrics = ROOT / "results" / (stem+".json")
            prefix = "research_qemu" if (target,seed)==("qemu",42) else stem
            base = ROOT/"results"
            cutoff = base/(prefix+"_cutoff.json")
            test = base/(prefix+"_test.json")
            valid = base/(prefix+"_valid.json")
            common = ["--holdout-project",target,"--adapter-dir",adapter]
            if not metrics.exists() or not (adapter/"adapter_model.safetensors").is_file():
                execute("ai.defect.train.train",common+["--epochs",2,"--seed",seed,"--metrics-file",metrics])
            if not cutoff.exists() or not valid.exists():
                execute("ai.defect.eval.evaluate",common+["--split","valid","--tune-threshold","--objective",
                        "balanced_accuracy","--threshold-file",cutoff,"--output",valid])
            if not test.exists():
                execute("ai.defect.eval.evaluate",common+["--split","test","--threshold-file",cutoff,
                        "--output",test,"--scores-output",base/(prefix+"_scores.json")])
            report=json.loads(test.read_text())
            rows.append(dict(target=target,seed=seed,threshold=report["threshold"],count=report["sample_count"],
                             metrics=report["metrics"],default=report["default_threshold_metrics"]))
            (base/"transfer_matrix.json").write_text(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
