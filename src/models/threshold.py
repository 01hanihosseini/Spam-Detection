import joblib 
import numpy as np
import pandas as pd

from src.features.build_features import load_split
from src.models.fit_final import MODEL_PATH

COST_FP, COST_FN = 10, 1

if __name__ == "__main__":
    val = load_split("val")
    y = val["label_id"].values
    hard = (val["source_folder"] == "hard_ham").values
    proba = joblib.load(MODEL_PATH).predict_proba(val)[:, 1]

    rows = []
    for t in np.arange(0.1, 0.96, 0.05):
        pred = proba >= t
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())

        rows.append({
            "threshold": round(float(t), 2),
            "FP": fp,
            "FN": fn,
            "hard_ham_FP": int((pred & hard).sum()),
            "cost": COST_FP * fp + COST_FN * fn,
        })

    print(pd.DataFrame(rows).to_string(index=False))