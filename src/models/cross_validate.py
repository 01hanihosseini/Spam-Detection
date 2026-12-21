import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.data.split import make_groups
from src.features.build_features import build_features, load_split
from src.models.train import SEED, make_models

SCORING = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
}

if __name__ == "__main__":
    train = load_split("train")
    y =train["label_id"]
    groups = make_groups(train)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows = {}
    for name, (clf, use_numeric) in make_models().items():
        if name == "dummy":
            continue
        model = Pipeline([("feature", build_features(use_numeric=use_numeric)), ("clf", clf)])
        res = cross_validate(model, train, y, cv=cv, groups=groups, scoring=SCORING)
        rows[name] = {
            m: f"{res['test_' + m].mean():.3f} + {res['test_' + m].std():.3f}"
            for m in SCORING
        }
        print("done:", name, flush= True)

    print(pd.DataFrame(rows).T)