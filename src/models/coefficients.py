import textwrap

import numpy as np
from sklearn.linear_model import  LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.build_features import build_features, load_split
from src.models.train import SEED

if __name__ == "__main__":
    train =load_split("train")
    model = Pipeline([
        ("features", build_features(use_numeric=False)),
        ("clf", LogisticRegression(C=10.0, max_iter=1000, random_state=SEED)),
    ])
    model.fit(train, train["label_id"])

    names = np.array([n.replace("tfidf__", "")
                      for n in model.named_steps["features"].get_feature_names_out()])
    order = np.argsort(model.named_steps["clf"].coef_[0])
    
    print(textwrap.fill("SPAM: " + ", ".join(names[order[-30:]][::-1]), 90))
    print()
    print(textwrap.fill("HAM: " + ", ".join(names[order[:30]]), 90))