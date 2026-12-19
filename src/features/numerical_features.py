import numpy as np
import pandas as pd
import re

_UPPER_WORD = re.compile(r"\b[A-Z]{3,}\b")

COUNT_COLS = ["n_exclaim", "n_urls", "n_upper_words", "body_len", "subject_len"]

NUMERIC_NAMES = [
    "n_exclaim", "n_urls", "n_upper_words",
    "body_len", "subject_len", "subject_upper_ratio",
]


def numeric_feature_names(transformer, input_features):
    return np.array(NUMERIC_NAMES)



def numeric_features(df):
    body = df["body_clean"].fillna("")
    subject = df["subject_clean"].fillna("")

    out = pd.DataFrame(index=df.index)
    out["n_exclaim"] = body.str.count("!")
    out["n_urls"] = body.str.count("urltoken")
    out["n_upper_words"] = body.str.count(_UPPER_WORD)
    out["body_len"] = body.str.len()
    out["subject_len"] = subject.str.len()

    letters = subject.str.count(r"[A-Za-z]").clip(lower=1)
    out["subject_upper_ratio"] = subject.str.count(r"[A-Z]") / letters

    out[COUNT_COLS] = np.log1p(out[COUNT_COLS])
    return out