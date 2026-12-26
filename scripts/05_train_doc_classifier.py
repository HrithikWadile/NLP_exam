"""Two honest tests of the document classifier.

Test 1: train on the pool (mostly older documents), test on the 31 core documents.
Test 2: leave-one-out over all 75 documents: each document is predicted by a model that never saw it.
The shipped model is trained on all 75 documents, so test 2 is the estimate that belongs to it.
"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
from sklearn.metrics import accuracy_score, f1_score
from investigator.classifier import MIN_CONFIDENCE, load_set, make_model
from investigator.config import CLASSIFIER_PATH, DATA, ROOT

_, Xtr, ytr = load_set(DATA / "pool_manifest.csv")
rows, Xte, yte = load_set(DATA / "manifest.csv")
model = make_model().fit(Xtr, ytr)
proba = model.predict_proba(Xte)
pred = [str(model.classes_[p.argmax()]) if p.max() >= MIN_CONFIDENCE else "unknown" for p in proba]
major = Counter(ytr).most_common(1)[0][0]
res = dict(train_docs=len(ytr), test_docs=len(yte), train_per_class=dict(Counter(ytr)),
           majority_accuracy=accuracy_score(yte, [major] * len(yte)), accuracy=accuracy_score(yte, pred),
           macro_f1=f1_score(yte, pred, average="macro", labels=sorted(set(yte)), zero_division=0),
           accuracy_seen_classes=accuracy_score(*zip(*[(t, p) for t, p in zip(yte, pred) if t in set(ytr)])),
           predictions=[dict(doc=r["doc_id"], true=t, predicted=p, confidence=round(float(q.max()), 3)) for r, t, p, q in zip(rows, yte, pred, proba)])
X, y = Xtr + Xte, ytr + yte
loo = []
for i in range(len(y)):
    m = make_model().fit(X[:i] + X[i + 1:], y[:i] + y[i + 1:]); p = m.predict_proba([X[i]])[0]
    loo.append(str(m.classes_[p.argmax()]) if p.max() >= MIN_CONFIDENCE else "unknown")
res["leave_one_out_accuracy"] = accuracy_score(y, loo)
res["leave_one_out_macro_f1"] = f1_score(y, loo, average="macro", labels=sorted(set(y)), zero_division=0)
res["leave_one_out_errors"] = [(t, p, x[:80]) for t, p, x in zip(y, loo, X) if t != p]
for p in res["predictions"]: print(("ok   " if p["true"] == p["predicted"] else "WRONG"), p)
print({k: v for k, v in res.items() if k != "predictions"})
(ROOT / "results").mkdir(exist_ok=True)
json.dump(res, open(ROOT / "results" / "doc_classifier.json", "w"), indent=1)
joblib.dump(make_model().fit(X, y), CLASSIFIER_PATH)
