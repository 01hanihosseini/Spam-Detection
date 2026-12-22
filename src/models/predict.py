from email import policy
from email.parser import BytesParser
from functools import lru_cache

import joblib
import pandas as pd

from src.data.loader import extract_body
from src.models.fit_final import MODEL_PATH
from src.preprocessing.text_cleaner import clean_body, clean_subject
from src.utils.config import THRESHOLD


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


def build_text(subject: str, body: str) -> str:
    return (clean_subject(subject or "") + " " + clean_body(body or "")).strip()


def predict_text(subject: str, body: str, threshold: float = THRESHOLD) -> dict:
    text = build_text(subject, body)
    proba = float(load_model().predict_proba(pd.DataFrame({"text": [text]}))[0, 1])
    return {
        "proba": proba,
        "label": "spam" if proba >= threshold else "ham",
        "threshold": threshold,
    }


def predict_raw_email(raw: bytes, threshold: float = THRESHOLD) -> dict:
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    body, _ = extract_body(msg)
    return predict_text(str(msg["subject"] or ""), body, threshold)