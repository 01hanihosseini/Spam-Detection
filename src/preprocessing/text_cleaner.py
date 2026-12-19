import re
from bs4 import BeautifulSoup


_HTML_HINT  = re.compile(
    r"<\s*/?\s*(html|body|head|font|table|tr|td|div|span|p|br|a|b|I|center|img)\b",
)

def looks_like_html(text: str) -> bool:
    """Return if the text contains common HTML tags."""
    return bool(_HTML_HINT.search(text))


def strip_html(text: str) -> str:
    """Remove HTML tags and decode entities, keep visible text."""
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    return soup.get_text(separator=" ")

def clean_html_if_needed(text: str) -> str:
    return strip_html(text) if looks_like_html(text) else text


_LIST_TAG = re.compile(r"\[[^\]\n]{1,40}\]")
_FOOTER_LINE = re.compile(
    r"listinfo|mailman/|lists\.sourceforge\.net|^[\s_\-=*]{10,}$",
    re.IGNORECASE,
)

def strip_list_tags(subject: str) -> str:
    """Remove bracketed tags like [ILUG] from a subject line."""
    return re.sub(r"\s+", " ", _LIST_TAG.sub(" ", subject)).strip()

def strip_list_footers(text: str) -> str:
    """Drop mailing-list footer lines and long separator lines."""
    lines = [ln for ln in text.splitlines() if not _FOOTER_LINE.search(ln)]
    return "\n".join(lines)



_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")

def replace_urls_emails(text: str) -> str:
    """Return URLS email addresses with placeholder tokens."""
    text = _URL.sub(" urltoken ", text)
    text = _EMAIL.sub(" emailtoken ", text)
    return text


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace, control characters and long separator runs."""
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)
    text = re.sub(r"([_\-=*~#.])\1{3,}", " ", text)  # 4+ repeated symbols
    return re.sub(r"\s+", " ", text).strip()

def clean_subject(subject: str) -> str:
    return normalize_whitespace(strip_list_tags(subject))


def clean_body(body:str) -> str:
    body = clean_html_if_needed(body)
    body = strip_list_footers(body)
    body = replace_urls_emails(body)
    return normalize_whitespace(body)

