import joblib

from src.features.build_features import load_split
from src.models.evaluate import evaluate
from src.models.fit_final import MODEL_PATH
from src.utils.config import THRESHOLD

if __name__ == "__main__":
    test = load_split("test")
    y = test["label_id"]
    proba = joblib.load(MODEL_PATH).predict_proba(test)[:, 1]

    res = evaluate(y, proba, threshold=THRESHOLD)
    print({k: round(float(v), 3) for k, v in res.items()})

    wrong = (proba >= THRESHOLD).astype(int) != y.values
    print(test.assign(wrong=wrong).groupby("source_folder")["wrong"].agg(["sum", "count"]))