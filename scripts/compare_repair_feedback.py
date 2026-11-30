"""Compare local model repairs on the public scalar-C pilot under fixed budgets."""
import argparse
import json
import time
import urllib.request
from pathlib import Path
from uuid import uuid4

from benchmark_repair_pilot import ROOT, TASKS, checks, run_c_tests, write_workspace_file


def check(source, examples):
    filename = f"research/{uuid4().hex}.c"
    write_workspace_file(filename, source)
    try:
        return run_c_tests(filename, checks(examples))
    finally:
        (ROOT / "workspace" / filename).unlink(missing_ok=True)


def trial(task, arm, args):
    name, faulty, _, visible, reserved = task
    original = f"int solve(int x) {{ return {faulty}; }}"
    prompt = (f"Repair the integer function for {name}. Example: solve({visible[0]}) == {visible[1]}. "
              f"Preserve int solve(int x). Return only complete C code.\n{original}")
    feedback = ""
    attempts = []
    selected = None
    selected_score = float("inf")
    started = time.monotonic()
    for i in range(1 if arm == "single" else args.attempts):
        payload = dict(model=args.model, prompt=prompt + feedback, stream=False,
                       options=dict(seed=args.seed + i, temperature=0.7, num_predict=256))
        request = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                answer = json.load(response)
            source = answer["response"].strip()
            if source.startswith(("```c\n", "```\n")) and source.endswith("```"):
                source = source.split("\n", 1)[1][:-3].strip()
            if not source:
                raise ValueError("empty candidate")
        except (OSError, ValueError, KeyError) as exc:
            attempts.append(dict(error=str(exc)))
            break
        result = check(source, [visible])
        attempts.append(dict(source=source, visible=result, output_tokens=answer.get("eval_count")))
        warning = ""
        score = 0
        if arm == "feedback_detector":
            from ai.defect.infer.predict import predict
            verdict = predict(source, mode="neural", strict=True)
            attempts[-1]["detector"] = verdict
            score = verdict["defect_probability"]
            warning = f" Detector label: {verdict['label']}."
        if result["passed"]:
            if score < selected_score:
                selected, selected_score = source, score
            if not warning or verdict["label"] == "clean":
                break
        if arm in {"feedback", "feedback_detector"}:
            feedback = (f"\nPrevious candidate:\n{source}\nVisible test passed: {result['passed']}. "
                        f"{result['stderr'][:1000]}{warning}")
    hidden = check(selected, reserved) if selected is not None else None
    return dict(task=name, arm=arm, attempts=attempts, reserved=hidden,
                solved=bool(hidden and hidden["passed"]), elapsed_seconds=time.monotonic()-started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--attempts", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trust-model-output", action="store_true",
                        help="Allow model-generated C to compile and execute on this host")
    args = parser.parse_args()
    if not args.trust_model_output:
        parser.error("Run in an isolated environment and explicitly authorize execution with --trust-model-output")
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
        models = json.load(response)["models"]
    model = next((m for m in models if m["name"] in {args.model, args.model + ":latest"}), None)
    if model is None:
        parser.error("Selected model is unavailable locally")
    with args.output.open("x", encoding="utf-8") as report:
        for task in TASKS:
            for arm in ("single", "independent", "feedback", "feedback_detector"):
                row = trial(task, arm, args)
                row.update(model=model["name"], digest=model.get("digest"), seed=args.seed,
                           attempt_budget=1 if arm=="single" else args.attempts)
                print(json.dumps(row), file=report, flush=True)
