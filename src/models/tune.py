import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data.split import make_groups
from src.features.build_features import build_features, load_split
from src.models.cross_validate import SCORING
from src.models.train import SEED

CONFIGS = [(C, mf) for mf in  (20000, 50000) for C in (3.0, 10.0, 30.0)]

if __name__ == "__main__":
    train = load_split("train")
    y = train["label_id"]
    groups = make_groups(train)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows = {}
    for C, mf in CONFIGS:
        model = Pipeline([
            ("features", build_features(use_numeric=False, max_features=mf)),
            ("clf", LinearSVC(C=C, max_iter=10000, random_state=SEED)),
        ])
        res = cross_validate(model, train, y, cv=cv, groups=groups, scoring=SCORING)
        key = f"C={C}, max_features={mf}"
        rows[key] = {
            m: f"{res['test_' + m].mean():.3f} ± {res['test_' + m].std():.3f}"
            for m in SCORING
        }
        print("done:", key, flush=True)

    print(pd.DataFrame(rows).T)