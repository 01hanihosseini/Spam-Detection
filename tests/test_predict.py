from src.models.predict import predict_raw_email, predict_text

SPAM = ("GREAT News for Men! NEW Breakthrough!",
        "Click here to be removed from our mailing list. Free offer, order now and save money!")
HAM = ("Re: meeting notes",
       "Hi Jim, I wrote the notes from yesterday. Can you review them before Friday?")


def test_output_structure():
    res = predict_text(*HAM)
    assert set(res) == {"proba", "label", "threshold"}
    assert 0.0 <= res["proba"] <= 1.0


def test_obvious_spam_and_ham():
    assert predict_text(*SPAM)["label"] == "spam"
    assert predict_text(*HAM)["label"] == "ham"


def test_threshold_changes_decision():
    assert predict_text(*HAM, threshold=0.0)["label"] == "spam"


def test_empty_input_does_not_crash():
    res = predict_text("", "")
    assert 0.0 <= res["proba"] <= 1.0


def test_raw_email_parsing():
    raw = b"Subject: Free money\r\nFrom: a@b.com\r\n\r\nClick here to order now!\r\n"
    res = predict_raw_email(raw)
    assert res["label"] in {"spam", "ham"}
    assert 0.0 <= res["proba"] <= 1.0