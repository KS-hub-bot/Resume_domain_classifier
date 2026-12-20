"""Streamlit app:  streamlit run app.py"""
import io
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import load_model, predict_top_k

st.set_page_config(page_title="Resume Domain Classifier", page_icon="📄")
st.title("📄 Resume Domain Classifier")
st.caption("TF-IDF + a tuned scikit-learn model predicts which job domain a resume belongs to.")

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_model.joblib"
if not MODEL_PATH.exists():
    st.error("No trained model found. Run: `python -m src.train --data data/UpdatedResumeDataSet.csv`")
    st.stop()


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


def read_upload(f) -> str:
    data = f.getvalue()            # getvalue() (not read()) so the text survives Streamlit reruns
    if f.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return " ".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")


upload = st.file_uploader("Upload a resume (.txt or .pdf)", type=["txt", "pdf"])
uploaded_text = read_upload(upload) if upload else ""
if upload and not uploaded_text.strip():
    st.warning("No text could be read from this file (it may be a scanned PDF). Paste the text instead.")
text = st.text_area("...or paste resume text", value=uploaded_text, height=250)

if st.button("Predict domain", type="primary"):
    if len(text.split()) < 20:
        st.warning("Please provide at least ~20 words of resume text.")
    else:
        top = predict_top_k(get_model(), text, k=3)
        st.success(f"Predicted domain: **{top[0][0]}**")
        st.bar_chart(pd.DataFrame(top, columns=["domain", "score"]).set_index("domain"))
        st.caption("Scores are relative (they sum to 1 across all domains); higher means a closer match.")
