from src.preprocessing.text_cleaner import (
    clean_body,
    clean_subject,
    normalize_whitespace,
    replace_urls_emails,
)


def test_urls_and_emails_are_replaced():
    out = replace_urls_emails("Visit http://example.com or mail bob@example.com now")
    assert "urltoken" in out
    assert "emailtoken" in out
    assert "http" not in out
    assert "@" not in out


def test_list_tag_removed_from_subject():
    assert "[WM]" not in clean_subject("[WM] Hello there")


def test_html_is_stripped_from_body():
    out = clean_body("<html><body><p>Hello <b>world</b></p></body></html>")
    assert "<" not in out
    assert "Hello" in out


def test_whitespace_is_normalized():
    assert "   " not in normalize_whitespace("a      b")


def test_empty_input_is_safe():
    assert clean_subject("") == ""
    assert clean_body("") == ""