from email import policy
from email.parser import BytesParser
from pathlib import Path
import pandas as pd
from src.utils.config import RAW_DIR, FOLDERS


def extract_body(msg):
    plain, html = [], []

    for part in msg.walk():
        if part.is_multipart():
            continue
        if part.get_content_disposition() == "attachment":
            continue

        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue

        try:
            text = part.get_content()
        except (LookupError, UnicodeDecodeError, ValueError):
            payload = part.get_payload(decode = True) or b""
            text = payload.decode("utf-8", errors="replace")

        if ctype == "text/plain":
            plain.append(text)
        else:
            html.append(text)
            
    if plain:
        return "\n".join(plain), "plain"
    if html:
        return "\n".join(html), "html"
    return "", "none"



def parse_email_file(path: Path, label:str, source_folder: str)-> dict:
    """Parse one raw email file into a flat record. Never raises."""
    record = {
        "file_id": f"{source_folder}/{path.name}",
        "source_folder": source_folder,
        "label": label,
        "subject": "",
        "body": "",
        "body_type": "none",
        "parse_ok": True,
    }
    try:
        with open(path, "rb") as f:
            msg = BytesParser(policy=policy.default).parse(f)
            record["subject"] = str(msg.get("subject", "")or "").strip()
            record["body"], record["body_type"] = extract_body(msg)
    except Exception as exc:
        record["parse_ok"] = False
        record["error"] = repr(exc)
    return record



def load_corpus(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    records = []
    for folder, label in FOLDERS.items():
        for path in sorted((raw_dir / folder).iterdir()):
            if path.is_file() and path.name != "cmds":
                records.append(parse_email_file(path, label, folder))
    return pd.DataFrame(records)
