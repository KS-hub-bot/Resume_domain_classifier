"""Load and clean the resume data (NLP preprocessing)."""
import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

URL = re.compile(r"https?://\S+|www\.\S+")
EMAIL = re.compile(r"\S+@\S+")
NON_LETTER = re.compile(r"[^a-z+#\s]")      # keep + and # so "c++" and "c#" survive


def clean_text(text: str) -> str:
    """lowercase -> drop URLs/emails/digits/punctuation -> remove stop words and 1-letter tokens."""
    text = URL.sub(" ", str(text).lower())
    text = EMAIL.sub(" ", text)
    text = NON_LETTER.sub(" ", text)
    return " ".join(t for t in text.split() if t not in ENGLISH_STOP_WORDS and len(t) > 1)


def load_data(path: str) -> pd.DataFrame:
    """Read the CSV, remove duplicate resumes, add a cleaned-text column. Prints what it did."""
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:                      # some copies of the Kaggle file are not UTF-8
        df = pd.read_csv(path, encoding="latin-1")
    missing = {"Category", "Resume"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(sorted(missing))}")
    df = df[["Category", "Resume"]].dropna()
    df["Category"] = df["Category"].astype(str).str.strip()
    raw = len(df)
    df = df.drop_duplicates(subset="Resume").reset_index(drop=True)   # duplicates across train/test = data leakage
    print(f"Loaded {raw} resumes; {raw - len(df)} duplicates removed -> {len(df)} unique resumes, "
          f"{df['Category'].nunique()} categories")
    df["clean"] = df["Resume"].apply(clean_text)
    return df[df["clean"].str.len() > 0].reset_index(drop=True)   # drop resumes with no usable text
