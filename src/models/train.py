import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.features.build_features import build_features, load_split
from src.models.evaluate import evaluate

SEED = 42


def make_models():
    # (مدل، آیا ویژگی‌های عددی استفاده شود)
    return {
        "dummy": (DummyClassifier(strategy="prior"), True),
        "logreg": (LogisticRegression(max_iter=1000, random_state=SEED), True),
        "logreg_text_only": (LogisticRegression(max_iter=1000, random_state=SEED), False),
        "nb": (MultinomialNB(alpha=0.1), False),  # NB مقدار منفی نمی‌پذیرد
        "svm": (CalibratedClassifierCV(LinearSVC(max_iter=10000, random_state=SEED), cv=5), True),
        "rf": (RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED), True),
    }


if __name__ == "__main__":
    train, val = load_split("train"), load_split("val")
    y_train, y_val = train["label_id"], val["label_id"]
    hard = (val["source_folder"] == "hard_ham").values

    rows = {}
    for name, (clf, use_numeric) in make_models().items():
        model = Pipeline([("features", build_features(use_numeric=use_numeric)), ("clf", clf)])
        model.fit(train, y_train)
        proba = model.predict_proba(val)[:, 1]
        rows[name] = evaluate(y_val, proba)
        rows[name]["hard_ham_FP"] = f"{int((proba[hard] >= 0.5).sum())}/{int(hard.sum())}"
        print("done:", name, flush=True)

    print(pd.DataFrame(rows).T.round(3))