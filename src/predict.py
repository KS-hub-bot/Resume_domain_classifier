import joblib
import numpy as np

from .preprocess import clean_text


from pathlib import Path

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"


def load_model(path: str | Path = DEFAULT_MODEL):
    return joblib.load(path)


def predict_top_k(model, text: str, k: int = 3) -> list[tuple[str, float]]:
    """Top-k (label, score) pairs. Uses probabilities when the model has them; otherwise (LinearSVC) a softmax of
    decision scores, which ranks classes correctly but is a relative score, not a calibrated probability."""
    x = [clean_text(text)]
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(x)[0]
    else:
        d = model.decision_function(x)[0]
        e = np.exp(d - d.max())
        scores = e / e.sum()
    classes = model.classes_
    order = np.argsort(-scores)[:k]
    return [(str(classes[i]), float(scores[i])) for i in order]
