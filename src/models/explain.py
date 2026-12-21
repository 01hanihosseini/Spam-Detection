import joblib
import pandas as pd
from lime.lime_text import LimeTextExplainer

from src.features.build_features import load_split
from src.models.fit_final import MODEL_PATH

PREFIXES = ["easy_ham_2/01311", "spam_2/01269", "spam_2/00226"]

if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    val = load_split("val")

    def predict_fn(texts):
        return model.predict_proba(pd.DataFrame({"text": texts}))

    # علاوه بر موارد خطا، قوی‌ترین spam درست
    val["proba"] = predict_fn(val["text"].tolist())[:, 1]
    top_spam = val[val["label_id"] == 1].sort_values("proba").iloc[-1]["file_id"]

    explainer = LimeTextExplainer(class_names=["ham", "spam"], random_state=42)
    for prefix in [top_spam] + PREFIXES:
        row = val[val["file_id"].str.startswith(prefix)].iloc[0]
        exp = explainer.explain_instance(
            row["text"], predict_fn, num_features=8, num_samples=1000)
        print(row["file_id"], "| label:", row["label"], "| p_spam: %.3f" % exp.predict_proba[1])
        print(exp.as_list())
        print()

