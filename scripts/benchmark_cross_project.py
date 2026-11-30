"""Cross-project lexical baseline. Fit only on source-project training functions."""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, recall_score
from sklearn.pipeline import make_pipeline

DATA = Path(__file__).resolve().parents[1] / "data/devign"


def load(split):
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def run():
    train, test = load("train"), load("test")
    for target in sorted({row["project"] for row in test}):
        held = [row for row in test if row["project"] == target]
        fingerprints = {" ".join(row["func"].split()) for row in held}
        pool = {}
        for row in train:
            key = " ".join(row["func"].split())
            if row["project"] != target and key not in fingerprints:
                pool.setdefault(key, set()).add(row["target"])
        samples = [(code, next(iter(labels))) for code, labels in pool.items() if len(labels) == 1]
        model = make_pipeline(TfidfVectorizer(lowercase=False, min_df=2),
                              LogisticRegression(max_iter=300, random_state=42))
        model.fit([code for code, _ in samples], [label for _, label in samples])
        code = [row["func"] for row in held]
        labels = [row["target"] for row in held]
        predictions = model.predict(code)
        print(json.dumps(dict(target=target, train=len(samples), test=len(labels),
                              accuracy=accuracy_score(labels, predictions),
                              recall=recall_score(labels, predictions),
                              average_precision=average_precision_score(labels, model.predict_proba(code)[:, 1]))))


if __name__ == "__main__":
    run()
