"""Fit a whole-function lexical detector on clone-filtered Devign training data."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai.defect.data.audit import clean_training_records
from ai.defect.data.clones import fingerprint
from ai.defect.eval.thresholds import binary_metrics


def load(split):
    with (ROOT / "data/devign" / f"{split}.jsonl").open(encoding="utf-8") as stream:
        return [dict(code=r["func"], target=r["target"], project=r["project"]) for r in map(json.loads, stream)]


def main():
    train, valid, test = map(load, ("train", "valid", "test"))
    train, cleaning = clean_training_records(train, valid + test, code_key=fingerprint)
    results = {}
    for target in (None, "qemu", "FFmpeg"):
        fit = [r for r in train if r["project"] != target]
        dev = [r for r in valid if r["project"] != target]
        held = [r for r in test if target is None or r["project"] == target]
        estimator = make_pipeline(TfidfVectorizer(token_pattern=r"(?u)\w+|[^\w\s]", lowercase=False,
                                  ngram_range=(1,2), min_df=3, max_features=100000, sublinear_tf=True),
                                  LogisticRegression(C=1, solver="liblinear", random_state=42))
        estimator.fit([r["code"] for r in fit], [r["target"] for r in fit])
        scores = estimator.predict_proba([r["code"] for r in dev])[:,1]
        labels = np.array([r["target"] for r in dev])
        cutoff = max(np.linspace(.30,.70,81), key=lambda t: (np.mean((scores>=t)==labels),-abs(t-.5)))
        scores = estimator.predict_proba([r["code"] for r in held])[:,1]
        labels = [r["target"] for r in held]
        if target is None:
            dest = ROOT/".artifacts/whole_function_detector.joblib"
            joblib.dump(dict(model=estimator,threshold=float(cutoff)),dest,compress=3)
        name=target or "mixed"
        results[name]=dict(train=len(fit),validation=len(dev),test=len(held),
                           metrics=binary_metrics(labels,scores.tolist(),float(cutoff)),
                           default=binary_metrics(labels,scores.tolist(),0.5))
        print(name, results[name]["metrics"],flush=True)
    (ROOT/"results/whole_function_detector.json").write_text(json.dumps(dict(cleaning=cleaning,runs=results),indent=2))


if __name__=="__main__":
    main()
