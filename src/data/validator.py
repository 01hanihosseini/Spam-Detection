import pandas as pd


def _dedup_key(df: pd.DataFrame) -> pd.Series:
    text = df["subject"].fillna("") + " " + df["body"].fillna("")
    return text.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def validate(df: pd.DataFrame) -> dict:
    """Report data-quality problems without modifying the data."""
    key = _dedup_key(df)
    return {
        "n_rows": len(df),
        "labels": df["label"].value_counts().to_dict(),
        "parse_failures": int((~df["parse_ok"]).sum()),
        "empty_body": int((df["body"].str.strip() == "").sum()),
        "empty_subject": int((df["subject"].str.strip() == "").sum()),
        "body_types": df["body_type"].value_counts().to_dict(),
        "exact_duplicates": int(key.duplicated().sum()),
        "label_conflicts": int((df.groupby(key)["label"].transform("nunique") > 1).sum()),
    }


def clean(df:pd.DataFrame) ->pd.DataFrame:
    """Drop corrupted, empty, conflicting and exact-duplicate emails."""
    key = _dedup_key(df)
    conflict = df.groupby(key)["label"].transform("nunique") > 1
    empty = key.str.len() == 0

    out = df[df["parse_ok"] & ~empty & ~conflict].copy()
    out = out[~_dedup_key(out).duplicated(keep="first")]
    out["label_id"] = (out["label"] == "spam").astype(int)
    return out.reset_index(drop=True)