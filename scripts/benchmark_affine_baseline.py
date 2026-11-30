"""Fit an affine integer expression to each pilot's visible example, then grade it."""
import json
import tempfile
from pathlib import Path

from benchmark_repair_pilot import ROOT, TASKS, grade


def fit(example):
    x, y = example
    # Prefer the identity slope on ties, then a constant, then negation.
    slopes = [1, 0, -1, 2, -2]
    slope = min(slopes, key=lambda a: abs(y - a*x) + abs(a-1))
    return f"int solve(int x) {{ return {slope} * x + ({y-slope*x}); }}"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT / ".artifacts") as directory:
        folder = Path(directory)
        for task in TASKS:
            (folder / (task[0]+".c")).write_text(fit(task[3]), encoding="utf-8")
        rows = grade(folder)
    for row in rows:
        if not all(row[split]["executed"] for split in ("visible", "reserved")):
            raise SystemExit(f"Execution failed on {row['task']}")
    result = {"method":"affine fit on one visible example", "tasks":len(rows),
              "visible_passes":sum(row["visible"]["passed"] for row in rows),
              "both_passes":sum(row["visible"]["passed"] and row["reserved"]["passed"] for row in rows),
              "rows":rows}
    (ROOT / "results/repair_affine_baseline.json").write_text(json.dumps(result, indent=2))
    print({k:v for k,v in result.items() if k != "rows"})
