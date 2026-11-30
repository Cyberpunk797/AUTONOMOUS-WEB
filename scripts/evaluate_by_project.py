"""Report default-cutoff performance by source project on the saved Devign test run."""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def summarize(rows):
    tp = sum(label == 1 and score >= 0.5 for label, score in rows)
    fp = sum(label == 0 and score >= 0.5 for label, score in rows)
    positives = sum(label for label, _ in rows)
    negatives = len(rows) - positives
    return dict(functions=len(rows), defects=positives, alerts=tp + fp,
                false_alarms=fp, missed=positives - tp,
                accuracy=(tp + negatives - fp) / len(rows),
                recall=tp / positives if positives else None)


def main():
    scores = json.loads((ROOT / "results/upgrade_test_scores.json").read_text())
    projects = defaultdict(list)
    with (ROOT / "data/devign/test.jsonl").open(encoding="utf-8") as stream:
        for line, label, score in zip(stream, scores["labels"], scores["probabilities"], strict=True):
            record = json.loads(line)
            if record["target"] != label or not 0 <= score <= 1:
                raise ValueError("Test labels or scores do not match the saved run.")
            projects[record["project"]].append((label, score))
    print(json.dumps({name: summarize(rows) for name, rows in sorted(projects.items())}, indent=2))


if __name__ == "__main__":
    main()
