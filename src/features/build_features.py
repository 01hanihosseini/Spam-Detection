import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.features.numerical_features import numeric_features
from src.utils.config import PROCESSED_DIR
from src.features.numerical_features import numeric_features, numeric_feature_names

TEXT_COLS = ["subject_clean", "body_clean", "text"]


def load_split(name):
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv")
    df[TEXT_COLS] = df[TEXT_COLS].fillna("")
    return df


def build_features(ngram_range=(1, 2), min_df=2, max_features=20000,
                   token_pattern=r"(?u)\b[^\W\d_]{2,}\b", use_numeric=True, stop_words= None):
    tfidf = TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        token_pattern=token_pattern,
        stop_words= stop_words,
    )
    blocks = [("tfidf", tfidf, "text")]
    if use_numeric:
        numeric = Pipeline([
            ("compute", FunctionTransformer(numeric_features, feature_names_out=numeric_feature_names)),
            ("scale", StandardScaler()),
        ])
        blocks.append(("num", numeric, ["subject_clean", "body_clean"]))
    return ColumnTransformer(blocks)



if __name__ == "__main__":
    train, val, test = (load_split(n) for n in ["train", "val", "test"])

    feats = build_features()
    X_train = feats.fit_transform(train)   # فقط train
    X_val = feats.transform(val)
    X_test = feats.transform(test)

    print("train:", X_train.shape)
    print("val:  ", X_val.shape)
    print("test: ", X_test.shape)

    names = feats.get_feature_names_out()
    print("n features:", len(names))
    print([n for n in names if n.startswith("num__")])
    print(list(names[1000:1010]))