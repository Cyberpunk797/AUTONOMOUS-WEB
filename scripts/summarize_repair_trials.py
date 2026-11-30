"""Summarize paired repair outcomes with exact two-sided discordant-pair tests."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def summarize(path):
    data=defaultdict(dict)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row=json.loads(line)
            group=data[row["arm"]]
            if row["task"] in group:
                raise ValueError("Duplicate task and arm")
            group[row["task"]]=row
    arms=("single","independent","feedback","feedback_detector")
    tasks=set(data["single"])
    if len(tasks)!=30 or any(set(data[arm])!=tasks for arm in arms):
        raise ValueError("Incomplete paired pilot")
    metrics={}
    for arm in arms:
        rows=data[arm].values()
        metrics[arm]=dict(solved=sum(r["solved"] for r in rows),accepted=sum(r["selected"] is not None for r in rows),
                          calls=sum(len(r["attempts"]) for r in rows),
                          generated_tokens=sum(a["tokens"] for r in rows for a in r["attempts"]))
    comparisons=[]
    for left,right in [("independent","feedback"),("feedback","feedback_detector")]:
        wins=sum(data[right][t]["solved"] and not data[left][t]["solved"] for t in tasks)
        losses=sum(data[left][t]["solved"] and not data[right][t]["solved"] for t in tasks)
        n=wins+losses
        p=min(1.0,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)
        comparisons.append(dict(first=left,second=right,second_only=wins,first_only=losses,
                                paired_difference=(wins-losses)/len(tasks),exact_two_sided_p=p))
    return dict(tasks=len(tasks),arms=metrics,paired=comparisons)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.trials),indent=2))
