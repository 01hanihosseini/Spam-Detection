import pandas as pd


from src.preprocessing.text_cleaner import clean_body, clean_subject
from src.utils.config import PROCESSED_DIR

def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "emails_clean.csv")
    df[["subject", "body"]] = df[["subject", "body"]].fillna("")

    df["subject_clean"] =  df["subject"].apply(clean_subject)
    df["body_clean"] = df["body"].apply(clean_body)
    df["text"] = (df["subject_clean"] + " " + df["body_clean"]).str.strip()

    print("rows:", len(df))
    print("empty text after cleaning:", int((df["text"] == "").sum()))
    print("median body length (raw -> clean):",
          int(df["body"].str.len().median()), "->", 
          int(df["body_clean"].str.len().median()))
    print("duplicated text after cleaning:", int(df["text"].duplicated().sum()))

    df.to_csv(PROCESSED_DIR / "emails_preprocessed.csv", index=False)


if __name__  == "__main__":
    main()