"""Measure neural ordering of known C correctness edits in the scalar pilot."""
import json
from benchmark_repair_pilot import ROOT,TASKS
from ai.defect.infer.predict import predict


def main():
    rows=[]
    for name,old,new,_,_ in TASKS:
        pair=[]
        for body in (old,new):
            source=f"int solve(int x) {{ return {body}; }}"
            pair.append(predict(source,mode="neural",strict=True))
        rows.append({"task":name,"original":pair[0],"reference":pair[1]})
    report={"scope":"ordinary scalar correctness edits; these are not security ground-truth labels",
            "tasks":len(rows),"lower_score_after":sum(r["original"]["defect_probability"] >
                r["reference"]["defect_probability"] for r in rows),
            "same_label":sum(r["original"]["label"]==r["reference"]["label"] for r in rows),"pairs":rows}
    (ROOT/"results/pilot_detector_pairs.json").write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k!="pairs"})


if __name__=="__main__":
    main()
