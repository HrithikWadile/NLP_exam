"""Automatic document classification: which family does a document belong to?

TF-IDF + logistic regression on the document TEXT only (never the file name or file format).
Trained on the older documents in data/pool, tested on the 31 documents of data/raw.
"""
import csv
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .config import CLASSIFIER_PATH, ROOT

MIN_CONFIDENCE = 0.40       # below this the label is 'unknown'. Set after an invented, unrelated memo got a wrong label with 0.32
WORDS = 4000


def head_text(blocks):
    return " ".join(" ".join(t for _, t in blocks).split()[:WORDS])


def make_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b"),
                         LogisticRegression(C=30, class_weight="balanced", max_iter=2000))


def load_set(manifest):
    from .readers import read_blocks
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    return rows, [head_text(read_blocks(ROOT / r["file"], max_pages=30)) for r in rows], [r["family"] for r in rows]


def predict(text):
    if not CLASSIFIER_PATH.exists():
        return "unknown", 0.0
    m = joblib.load(CLASSIFIER_PATH)
    p = m.predict_proba([text])[0]
    return (str(m.classes_[p.argmax()]) if p.max() >= MIN_CONFIDENCE else "unknown"), float(p.max())
