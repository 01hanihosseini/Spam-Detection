import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.models.predict import predict_raw_email, predict_text
from src.utils.config import THRESHOLD

st.set_page_config(page_title="Email Spam Intelligence", page_icon="📧")
st.title("Email Spam Intelligence")
st.caption("TF-IDF + calibrated LinearSVC trained on the SpamAssassin corpus.")

threshold = st.sidebar.slider("Spam threshold", 0.05, 0.95, float(THRESHOLD), 0.05)
st.sidebar.write(
    "Default 0.80 was chosen on validation (false positive costs 10x a missed spam)."
)


def show(result: dict) -> None:
    p = result["proba"]
    if result["label"] == "spam":
        st.error("SPAM")
    else:
        st.success("HAM (not spam)")
    st.metric("Spam probability", f"{p:.1%}")
    st.progress(min(max(p, 0.0), 1.0))
    st.caption(f"Decision threshold: {result['threshold']:.2f}")


tab_text, tab_file = st.tabs(["Paste text", "Upload .eml"])

with tab_text:
    subject = st.text_input("Subject")
    body = st.text_area("Body", height=220)
    if st.button("Classify", key="text"):
        if not (subject.strip() or body.strip()):
            st.warning("Enter a subject or a body.")
        else:
            show(predict_text(subject, body, threshold))

with tab_file:
    uploaded = st.file_uploader("Raw email file", type=["eml", "txt"])
    if uploaded is not None and st.button("Classify", key="file"):
        show(predict_raw_email(uploaded.getvalue(), threshold))

with st.expander("Limitations"):
    st.write(
        "Trained on an early-2000s English corpus, so modern spam and non-English "
        "emails may be missed. Mailing-list footers can influence the score. "
        "Reported test performance: precision 1.00, recall 0.93, F1 0.96 at threshold 0.80."
    )