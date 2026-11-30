"""Matched small-data ablation of full vs adapter tuning with renamed-clone filtering."""
import json
from run_transfer_matrix import ROOT, execute


def main():
    rows=[]
    for method in ("lora","full"):
        stem=f"matched_{method}"
        adapter=ROOT/".artifacts"/stem
        base=ROOT/"results"
        train=base/(stem+"_train.json")
        cutoff=base/(stem+"_cutoff.json")
        test=base/(stem+"_test.json")
        common=["--holdout-project","qemu","--adapter-dir",adapter]
        execute("ai.defect.train.train",common+["--seed",42,"--epochs",2,"--lr",0.00002,
                "--batch-size",4,"--grad-accum",4,"--train-samples",1024,"--renamed-cleanup",
                "--metrics-file",train]+(["--full-tuning"] if method=="full" else []))
        execute("ai.defect.eval.evaluate",common+["--split","valid","--tune-threshold","--objective",
                "balanced_accuracy","--threshold-file",cutoff,"--output",base/(stem+"_valid.json")])
        execute("ai.defect.eval.evaluate",common+["--split","test","--threshold-file",cutoff,
                "--output",test])
        r=json.loads(test.read_text())
        rows.append(dict(method=method,metrics=r["metrics"],fixed=r["default_threshold_metrics"],
                         training=json.loads(train.read_text())["dataset"]))
    (ROOT/"results/matched_tuning.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
