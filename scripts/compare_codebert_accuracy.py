"""Compare two neural classifiers on exactly the same labeled Devign functions."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]


def main():
    results = ROOT / "results"
    baseline = json.loads((results / "upgrade_test_scores.json").read_text())
    candidate = json.loads((results / "codebert_accuracy_scores.json").read_text())
    cutoff = json.loads((results / "codebert_accuracy_cutoff.json").read_text())["threshold"]
    assert baseline["labels"] == candidate["labels"]
    with (ROOT / "data/devign/test.jsonl").open(encoding="utf-8") as stream:
        records = list(map(json.loads, stream))
    assert [r["target"] for r in records] == candidate["labels"]
    report = {}
    for project in [None, *sorted({r["project"] for r in records})]:
        outcomes = []
        commits = {}
        for row,old,new in zip(records,baseline["probabilities"],candidate["probabilities"],strict=True):
            if project is None or row["project"] == project:
                old_correct = (old >= 0.5) == row["target"]
                new_correct = (new >= cutoff) == row["target"]
                outcomes.append((old_correct,new_correct))
                group = commits.setdefault(row["commit_id"], [0,0])
                group[0] += int(new_correct) - int(old_correct)
                group[1] += 1
        wins = sum(new and not old for old,new in outcomes)
        losses = sum(old and not new for old,new in outcomes)
        groups = np.asarray(list(commits.values()))
        rng = np.random.default_rng(42)
        draws = rng.multinomial(len(groups), np.full(len(groups),1/len(groups)), size=2000)
        differences, counts = (draws @ groups).T
        interval = np.quantile(differences / counts,[0.025,0.975]).tolist()
        report[project or "all"] = dict(count=len(outcomes),new_only_correct=wins,old_only_correct=losses,
                accuracy_delta=(wins-losses)/len(outcomes),
                commit_bootstrap_interval=interval,
                paired_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.0)
    (results / "codebert_accuracy_comparison.json").write_text(json.dumps(report,indent=2))
    measured = json.loads((results / "codebert_accuracy_test.json").read_text())
    fit = json.loads((results / "codebert_accuracy_fit.json").read_text())
    original = json.loads((results / "upgrade_test.json").read_text())["default_threshold_metrics"]
    previous_tuned = json.loads((results/"upgrade_threshold_comparison.json").read_text())["profiles"]["accuracy"]
    fixed = measured["default_threshold_metrics"]
    tuned = measured["metrics"]
    lines = ["# CodeBERT classification accuracy", "",
             "All rows use the same 2,732 mixed-project Devign test functions.", "",
             "| Checkpoint | Cutoff | Accuracy | Defect recall | F1 |",
             "|---|---:|---:|---:|---:|",
             f"| Original LoRA | 0.500 | {original['accuracy']:.2%} | {original['recall']:.2%} | {original['f1']:.3f} |",
             f"| Original LoRA, validation accuracy cutoff | {previous_tuned['threshold']:.4f} | {previous_tuned['accuracy']:.2%} | {previous_tuned['recall']:.2%} | {previous_tuned['f1']:.3f} |",
             f"| New full fine-tune | 0.500 | {fixed['accuracy']:.2%} | {fixed['recall']:.2%} | {fixed['f1']:.3f} |",
             f"| New full fine-tune | {cutoff:.4f} | {tuned['accuracy']:.2%} | {tuned['recall']:.2%} | {tuned['f1_score']:.3f} |",
             "", f"The new fit used {fit['dataset']['train_samples']:,} cleaned training functions, "
             "three epochs, a learning rate of 0.00002, effective batch size 32, weighted cross-entropy and a 512-token limit. "
             "Validation F1 selected the saved checkpoint. Validation accuracy selected its operating cutoff. "
             "The fixed-cutoff comparison includes the combined effects of the training changes and the longer input.",
             "", "The original benchmark has been evaluated in earlier development. Results on this split should be reported separately from cross-project transfer scores.", "",
             "Microsoft reports 62.08% for its published Devign configuration. [Official CodeXGLUE benchmark](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection)"]
    (ROOT / "CODEBERT_ACCURACY.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
