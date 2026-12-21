import joblib
import pandas as pd

from src.features.build_features import load_split
from src.models.fit_final import MODEL_PATH
from src.utils.config import THRESHOLD


if __name__ == "__main__":
    val = load_split("val")
    val["proba"] = joblib.load(MODEL_PATH).predict_proba(val)[:, 1].round(3)
    val["pred"] = (val["proba"] >= THRESHOLD).astype(int)
    val["sinppet"] = val["body_clean"].str[:90]

    errors = val[val["pred"] != val["label_id"]]
    pd.set_option("display.max_colwidth", 60)
    pd.set_option("display.width", 200)
    cols = ["file_id", "label", "proba", "subject", "sinppet"]
    print(errors.sort_values("proba")[cols].to_string(index=False))