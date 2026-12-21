from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "spamassassin"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


FOLDERS = {
    "easy_ham": "ham",
    "easy_ham_2": "ham",
    "hard_ham":"ham",
    "spam": "spam",
    "spam_2": "spam"
}

THRESHOLD = 0.80