"""Is the fine-tuned model really better than the baseline, or could the gap be luck?

Paired bootstrap: draw the 277 test pairs again 5,000 times with replacement, score both models on the same draw, look at the gap.
Pairs that share an abstract are drawn together, because they are not independent of each other.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer
from investigator.config import ROOT
from investigator.nli_data import splits

train, val, test = splits(); y = lambda s: np.array([p["label"] for p in s]); true = y(test)
part = lambda k: make_pipeline(FunctionTransformer(lambda s: [p[k] for p in s]), TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True))


def pair_features(s):                                                # same as in script 10
    rows = []
    for p in s:
        a, b = set(p["claim"].lower().split()), set(p["evidence"].lower().split()); neg = {"not", "no", "without", "neither", "nor"}
        rows.append([len(a & b) / len(a), bool(a & neg), bool(b & neg), bool(a & neg) != bool(b & neg), len(b) / 100])
    return np.array(rows, float)


saved = json.loads((ROOT / "results" / "nli.json").read_text())
base = make_pipeline(make_union(part("claim"), part("evidence"), FunctionTransformer(pair_features)),
                     LogisticRegression(C=saved["tfidf_claim_evidence"]["C"], class_weight="balanced", max_iter=3000)).fit(train, y(train)).predict(test)
f1 = lambda i, p: f1_score(true[i], p[i], average="macro", labels=[0, 1, 2], zero_division=0)
everything = np.arange(len(test)); assert round(f1(everything, base), 4) == saved["tfidf_claim_evidence"]["test"]["macro_f1"], "baseline not reproduced"
key = "doc" if "doc" in test[0] else next(k for k in test[0] if "doc" in k or "abstract" in k)
groups = {}
for i, p in enumerate(test): groups.setdefault(p[key], []).append(i)
groups = [np.array(g) for g in groups.values()]; rng = np.random.default_rng(0); out = {"test_pairs": len(test), "independent_abstracts": len(groups)}
for f in sorted((ROOT / "results").glob("nli_*_test_probs.npy")):
    pred = np.load(f).argmax(1); gaps = []
    for _ in range(5000):
        i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]); gaps.append(f1(i, pred) - f1(i, base))
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    out[f.name.replace("_test_probs.npy", "")] = dict(macro_f1=round(f1(everything, pred), 4), gap_to_tfidf=round(f1(everything, pred) - f1(everything, base), 4), interval_95=[round(lo, 4), round(hi, 4)])
(ROOT / "results" / "nli_comparison.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
