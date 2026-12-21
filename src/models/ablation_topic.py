import pandas as pd

from src.features.build_features import load_split
from src.models.evaluate import evaluate
from src.models.fit_final import build_final_model
from src.utils.config import THRESHOLD

ARTIFACT_TERMS = [
    "razor", "spamassassin", "spambayes", "irish", "ilug", "linux", "rpm",
    "users", "list", "group", "url", "urltoken", "emailtoken", "date",
    "wrote", "re", "sf", "net", "thinkgeek", "exmh", "zzzzteana", "satalk",
    "spam", "sightings", "deathtospamdeathtospamdeathtospam", "heaven",
    "geek", "jim", "yahoo",
]

if __name__ == "__main__":
    train, val = load_split("train"), load_split("val")
    rows = {}
    for name, sw in {"baseline": None, "topic_blind": ARTIFACT_TERMS}.items():
        model = build_final_model(stop_words=sw).fit(train, train["label_id"])
        proba = model.predict_proba(val)[:, 1]
        for t in (0.5, THRESHOLD):
            rows[f"{name}@{t}"] = evaluate(val["label_id"], proba, threshold=t)
    print(pd.DataFrame(rows).T.round(3))