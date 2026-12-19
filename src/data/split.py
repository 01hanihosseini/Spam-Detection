import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.config import PROCESSED_DIR

SEED = 42


def make_groups(df):
    # ایمیل‌های با متن یکسان یک گروه می‌شوند؛ متن خالی هر کدام گروه خودشان
    key = df["text"].where(df["text"] != "", df["file_id"])
    return key.factorize()[0]


def split_dataset(df, seed=SEED):
    groups = make_groups(df)
    y = df["label_id"]

    # مرحله ۱: جدا کردن test (حدود ۱۵٪ = ۱ از ۷ فولد)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(sgkf.split(df, y, groups))
    trainval = df.iloc[trainval_idx]

    # مرحله ۲: جدا کردن validation از بقیه (حدود ۱۵٪ کل = ۱ از ۶ فولد)
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    tr_idx, val_idx = next(sgkf2.split(trainval, trainval["label_id"], groups[trainval_idx]))

    return trainval.iloc[tr_idx], trainval.iloc[val_idx], df.iloc[test_idx]


if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DIR / "emails_preprocessed.csv")
    cols = ["subject", "body", "subject_clean", "body_clean", "text"]
    df[cols] = df[cols].fillna("")

    train, val, test = split_dataset(df)

    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        spam_share = part["label_id"].mean()
        print(f"{name:5s} rows={len(part):5d} spam={spam_share:.3f}")