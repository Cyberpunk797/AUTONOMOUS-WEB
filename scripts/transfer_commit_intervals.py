"""Bootstrap commit groups for fixed-checkpoint transfer results on each target."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def bounds(values):
    return [float(v) for v in np.nanquantile(values,[0.025,0.975])]


def main():
    results=ROOT/"results"
    matrix=json.loads((results/"transfer_matrix.json").read_text())
    if len(matrix)!=6:
        raise ValueError("Complete all six transfer runs first")
    report=[]
    for run in matrix:
        target,seed=run["target"],run["seed"]
        prefix="research_qemu" if (target,seed)==("qemu",42) else f"research_{target}_{seed}"
        scores=json.loads((results/(prefix+"_scores.json")).read_text())
        with (ROOT/"data/devign/test.jsonl").open(encoding="utf-8") as stream:
            rows=[r for r in map(json.loads,stream) if r["project"]==target]
        groups=defaultdict(lambda:np.zeros(4,dtype=int))
        for row,label,p in zip(rows,scores["labels"],scores["probabilities"],strict=True):
            assert row["target"]==label
            groups[row["commit_id"]][2*label+int(p>=run["threshold"])]+=1
        table=np.array(list(groups.values()))
        rng=np.random.default_rng(2026)
        draws=rng.multinomial(len(table),np.full(len(table),1/len(table)),size=2000)
        tn,fp,fn,tp=(draws@table).T
        with np.errstate(divide="ignore",invalid="ignore"):
            report.append(dict(target=target,seed=seed,commits=len(table),resamples=len(draws),
                    accuracy_interval=bounds((tn+tp)/(tn+fp+fn+tp)),recall_interval=bounds(tp/(tp+fn)),
                    f1_interval=bounds(2*tp/(2*tp+fp+fn))))
    (results/"transfer_commit_intervals.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
