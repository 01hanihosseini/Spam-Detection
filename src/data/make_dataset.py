from pprint import pprint

from src.data.loader import load_corpus
from src.data.validator import clean, validate
from src.utils.config import INTERIM_DIR, PROCESSED_DIR

def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_corpus()
    df.to_csv(INTERIM_DIR / "emails_parsed.csv", index=False)

    print("=== Validation (before cleaning) ===")
    pprint(validate(df))

    cleaned = clean(df)
    cleaned.to_csv(PROCESSED_DIR / "emails_clean.csv", index=False)
    print(f"\nKept {len(cleaned)} of {len(df)} emails")
    print(cleaned["label"].value_counts())

if __name__ == "__main__":
    main()