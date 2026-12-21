import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.features.build_features import build_features, load_split
from src.models.evaluate import evaluate
from src.models.train import SEED
from src.utils.config import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "models" / "spam_model.joblib"


def build_final_model(stop_words=None):
    return Pipeline([
        ("features", build_features(use_numeric=False, max_features=20000, stop_words = stop_words)),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=10.0, max_iter=10000, random_state=SEED), cv=5)),
    ])


if __name__ == "__main__":
    train , val = load_split("train"), load_split("val")
    model = build_final_model().fit(train, train["label_id"])

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    proba = model.predict_proba(val)[:, 1]
    print({k: round(float(v), 3) for k, v in evaluate(val["label_id"], proba).items()})
    print("saved:", MODEL_PATH)