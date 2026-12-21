import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.build_features import build_features, load_split
from src.models.evaluate import evaluate

SEED = 42


def make_baseline():
    return {
        "dummy": DummyClassifier(strategy= "prior"),
        "logreg": LogisticRegression(max_iter=1000, random_state=SEED),
        }


if __name__ == "__main__":
    train, val = load_split("train"), load_split("val")
    y_train, y_val = train["label_id"], val["label_id"]

    rows = {}
    for name, clf in make_baseline().items():
        model = Pipeline([("features", build_features()), ("clf", clf)])
        model.fit(train, y_train)
        proba = model.predict_proba(val)[:, 1]
        rows[name] = evaluate(y_val, proba)

        hard = (val["source_folder"] == "hard_ham").values
        hard_fp = int((proba[hard] >= 0.5).sum())
        rows[name]["hard_ham_FP"] = f"{hard_fp}/{int(hard.sum())}"


    print(pd.DataFrame(rows).T.round(3))