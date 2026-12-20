"""Train, tune and compare models:   python -m src.train --data data/UpdatedResumeDataSet.csv"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .preprocess import load_data

SEED = 42


def model_zoo(fast: bool):
    """(estimator, hyper-parameter grid) for each model. `fast` = tiny grids for tests."""
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000), {"clf__C": [1] if fast else [1, 10, 100]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1),
                          {"clf__n_estimators": [50] if fast else [100, 300], "clf__max_depth": [None] if fast else [None, 30]}),
        "SVM (LinearSVC)": (LinearSVC(dual="auto", random_state=SEED), {"clf__C": [1] if fast else [0.1, 1, 10]}),
    }


def plot_class_balance(df: pd.DataFrame, out: Path):
    counts = df["Category"].value_counts()
    ax = counts.plot.barh(figsize=(8, 8), color="#4c72b0")
    ax.invert_yaxis(); ax.set_xlabel("resumes"); ax.set_title("Class distribution")
    plt.tight_layout(); plt.savefig(out / "class_distribution.png", dpi=150); plt.close()


def run(df: pd.DataFrame, out_dir: Path, model_dir: Path, fast: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True); model_dir.mkdir(parents=True, exist_ok=True)
    plot_class_balance(df, out_dir)

    X_tr, X_te, y_tr, y_te = train_test_split(df["clean"], df["Category"], test_size=0.2,
                                              stratify=df["Category"], random_state=SEED)
    folds = int(min(5, y_tr.value_counts().min()))            # k-fold cross-validation (5 if every class has >=5 samples)
    cv = StratifiedKFold(n_splits=max(folds, 2), shuffle=True, random_state=SEED)

    results, fitted = {}, {}
    for name, (clf, grid) in model_zoo(fast).items():
        pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000)),
                         ("clf", clf)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_weighted", n_jobs=-1).fit(X_tr, y_tr)
        pred = gs.predict(X_te)
        p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average="weighted", zero_division=0)
        results[name] = dict(best_params=gs.best_params_, cv_f1=round(gs.best_score_, 4),
                             train_acc=round(accuracy_score(y_tr, gs.predict(X_tr)), 4),
                             test_acc=round(accuracy_score(y_te, pred), 4),
                             precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4))
        fitted[name] = (gs.best_estimator_, pred)
        print(f"{name:22s} cv_f1={gs.best_score_:.3f}  test_acc={results[name]['test_acc']:.3f}")

    best = max(results, key=lambda n: results[n]["cv_f1"])    # choose by cross-validation, NOT by the test set
    model, pred = fitted[best]
    joblib.dump(model, model_dir / "best_model.joblib")

    # confusion matrix + error analysis for the best model
    fig, ax = plt.subplots(figsize=(13, 11))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, normalize="true", include_values=False,
                                            xticks_rotation=90, ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix (row-normalised): {best}")
    plt.tight_layout(); plt.savefig(out_dir / "confusion_matrix.png", dpi=150); plt.close()
    errors = pd.DataFrame({"true": y_te.values, "predicted": pred, "text": df.loc[y_te.index, "Resume"].str[:200].values})
    errors = errors[errors["true"] != errors["predicted"]]
    errors.to_csv(out_dir / "misclassified.csv", index=False)
    top_conf = errors.groupby(["true", "predicted"]).size().sort_values(ascending=False).head(5)

    (out_dir / "classification_report.txt").write_text(classification_report(y_te, pred, zero_division=0))
    summary = dict(best_model=best, n_resumes=len(df), n_classes=int(df["Category"].nunique()), cv_folds=cv.n_splits,
                   results=results, top_confusions={f"{a} -> {b}": int(n) for (a, b), n in top_conf.items()})
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))

    rows = ["| Model | CV F1 | Train acc | Test acc | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|"]
    for n, r in results.items():
        rows.append(f"| {n} | {r['cv_f1']} | {r['train_acc']} | {r['test_acc']} | {r['precision']} | {r['recall']} | {r['f1']} |")
    (out_dir / "results_table.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows), f"\nBest model: {best}  |  misclassified: {len(errors)}/{len(y_te)}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/UpdatedResumeDataSet.csv")
    ap.add_argument("--fast", action="store_true", help="tiny grids (quick check)")
    a = ap.parse_args()
    run(load_data(a.data), Path("results"), Path("models"), a.fast)
