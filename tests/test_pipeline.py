import random

import pandas as pd

from src.predict import load_model, predict_top_k
from src.preprocess import clean_text, load_data
from src.train import run

VOCAB = {
    "Data Science": "python pandas numpy machine learning regression statistics model scikit".split(),
    "Web Designing": "html css javascript bootstrap responsive website frontend design".split(),
    "HR": "recruitment payroll onboarding employee talent hiring policies interviews".split(),
    "Testing": "selenium test cases automation bugs regression qa manual defects".split(),
}


def fake_df(n=30):
    rnd, rows = random.Random(0), []
    filler = "experience project team work responsibilities developed managed worked".split()
    for cat, words in VOCAB.items():
        for _ in range(n):
            rows.append((cat, " ".join(rnd.choices(words, k=15) + rnd.choices(filler, k=10))))
    df = pd.DataFrame(rows, columns=["Category", "Resume"])
    df["clean"] = df["Resume"].apply(clean_text)
    return df


def test_clean_text():
    out = clean_text("Contact: me@x.com, https://x.com  Skills: C++, Python3 & the SQL!")
    assert "x.com" not in out and "the" not in out.split()
    assert "c++" in out and "python" in out and "sql" in out


def test_train_and_predict(tmp_path):
    s = run(fake_df(), tmp_path / "res", tmp_path / "models", fast=True)
    assert s["n_classes"] == 4 and s["results"][s["best_model"]]["test_acc"] > 0.9
    for f in ["confusion_matrix.png", "class_distribution.png", "metrics.json", "results_table.md"]:
        assert (tmp_path / "res" / f).exists()
    model = load_model(str(tmp_path / "models" / "best_model.joblib"))
    top = predict_top_k(model, "selenium automation test cases bugs qa defects manual " * 3, k=3)
    assert top[0][0] == "Testing" and len(top) == 3 and top[0][1] >= top[1][1]


def test_load_data_removes_duplicates_and_empty(tmp_path):
    csv = tmp_path / "r.csv"
    pd.DataFrame({"Category": ["HR", "HR", " Testing ", "Testing"],
                  "Resume": ["payroll hiring onboarding", "payroll hiring onboarding", "selenium qa tests", "123 !!"]}
                 ).to_csv(csv, index=False, encoding="latin-1")
    df = load_data(str(csv))
    assert len(df) == 2 and set(df["Category"]) == {"HR", "Testing"}
