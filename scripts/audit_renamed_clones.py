"""Audit identifier-renamed clone candidates and stratify existing test predictions."""
import sys
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ai.defect.data.clones import fingerprint


def main():
    signatures = {}
    for split in ("train","valid","test"):
        with (ROOT/f"data/devign/{split}.jsonl").open(encoding="utf-8") as stream:
            signatures[split] = [(fingerprint(r["func"]),r["target"]) for r in map(json.loads,stream)]
    training = defaultdict(set)
    for key,label in signatures["train"]:
        training[key].add(label)
    scores=json.loads((ROOT/"results/upgrade_test_scores.json").read_text())
    groups=defaultdict(list)
    for (key,label),prob,target in zip(signatures["test"],scores["probabilities"],scores["labels"],strict=True):
        assert label == target
        groups["matched_train" if key in training else "no_match"].append((label,prob))
    report={"method":"identifier normalization with preserved literals and repeated-name structure",
            "train_valid_matches":sum(k in training for k,_ in signatures["valid"]),
            "conflicting_train_groups":sum(len(v)>1 for v in training.values()),
            "test":{name:dict(functions=len(rows),defects=sum(y for y,_ in rows),
                               correct=sum((p>=0.5)==y for y,p in rows)) for name,rows in groups.items()}}
    (ROOT/"results/renamed_clone_audit.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == "__main__":
    main()
