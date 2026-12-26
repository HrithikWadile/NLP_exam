"""Fine-tune a transformer to decide: does the evidence support the claim, refute it, or not decide it?

Compared on the same test pairs:  majority class, TF-IDF + logistic regression (claim only, and claim + evidence),
a ready-made NLI model without fine-tuning, DistilBERT fine-tuned, the ready-made model fine-tuned.
The epoch and the final model are chosen on the validation pairs. The test pairs are scored once per model.
Usage: python scripts/10_finetune_nli.py baselines | distilbert | transfer   [seed]
"""
import json, sys, time
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from investigator.config import ROOT
from investigator.nli_data import LABELS, splits

OUT = ROOT / "results" / "nli.json"
MODELS = {"distilbert": ("distilbert/distilbert-base-uncased", 3e-5, 5), "transfer": ("cross-encoder/nli-distilroberta-base", 2e-5, 4)}
train, val, test = splits()
y = lambda s: np.array([p["label"] for p in s])


def score(true, pred):
    f = f1_score(true, pred, average=None, labels=[0, 1, 2], zero_division=0)
    return dict(accuracy=round(accuracy_score(true, pred), 4), macro_f1=round(float(f.mean()), 4), f1_per_class={l: round(float(v), 4) for l, v in zip(LABELS, f)},
                confusion=confusion_matrix(true, pred, labels=[0, 1, 2]).tolist())


def save(name, **kw):
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d["data"] = {n: dict(pairs=len(s), **{LABELS[k]: v for k, v in sorted(Counter(y(s).tolist()).items())}) for n, s in (("train", train), ("val", val), ("test", test))}
    d[name] = kw; OUT.write_text(json.dumps(d, indent=1)); print(name, {k: v for k, v in kw.items() if k != "history"}, flush=True)


def baselines():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.preprocessing import FunctionTransformer
    m = Counter(y(train).tolist()).most_common(1)[0][0]; save("majority", test=score(y(test), np.full(len(test), m)))
    part = lambda k: make_pipeline(FunctionTransformer(lambda s: [p[k] for p in s]), TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True))
    def pair_features(s):
        rows = []
        for p in s:
            a, b = set(p["claim"].lower().split()), set(p["evidence"].lower().split()); neg = {"not", "no", "without", "neither", "nor"}
            rows.append([len(a & b) / len(a), bool(a & neg), bool(b & neg), bool(a & neg) != bool(b & neg), len(b) / 100])
        return np.array(rows, float)
    for name, feats in (("tfidf_claim_only", part("claim")), ("tfidf_claim_evidence", make_union(part("claim"), part("evidence"), FunctionTransformer(pair_features)))):
        best = max(((C, make_pipeline(feats, LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(train, y(train))) for C in (0.3, 1, 3, 10, 30)), key=lambda x: f1_score(y(val), x[1].predict(val), average="macro"))
        save(name, C=best[0], val=score(y(val), best[1].predict(val)), test=score(y(test), best[1].predict(test)))


def transformer(which, seed):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name, lr, epochs = MODELS[which]; torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(name); model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)
    if which == "transfer":                                           # reorder the ready-made output layer to our label order
        have = {v.lower(): k for k, v in model.config.id2label.items()}; order = [have["contradiction"], have["neutral"], have["entailment"]]
        with torch.no_grad():
            model.classifier.out_proj.weight.copy_(model.classifier.out_proj.weight[order].clone()); model.classifier.out_proj.bias.copy_(model.classifier.out_proj.bias[order].clone())
    model.config.id2label, model.config.label2id = dict(enumerate(LABELS)), {l: i for i, l in enumerate(LABELS)}
    enc = lambda s: tok([p["evidence"] for p in s], [p["claim"] for p in s], truncation="only_first", max_length=256, padding=True, return_tensors="pt")

    def predict(s):
        model.eval(); out = np.zeros((len(s), 3)); idx = sorted(range(len(s)), key=lambda i: len(s[i]["evidence"]))
        with torch.no_grad():
            for i in range(0, len(s), 32): out[idx[i:i + 32]] = model(**enc([s[j] for j in idx[i:i + 32]])).logits.softmax(-1).numpy()
        return out
    if which == "transfer" and seed == 0: save("ready_made_nli_no_finetuning", model=name, val=score(y(val), predict(val).argmax(1)), test=score(y(test), predict(test).argmax(1)))
    w = torch.tensor(len(train) / (3 * np.bincount(y(train))), dtype=torch.float32)
    loss_fn, opt = torch.nn.CrossEntropyLoss(weight=w), torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * -(-len(train) // 16); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (0.1 * steps)) * max(0, 1 - s / steps))
    history, best, t0 = [], -1, time.time()
    folder = ROOT / "models" / f"nli_{which}_seed{seed}"
    for ep in range(1, epochs + 1):
        model.train(); total, t1 = 0, time.time()
        order = rng.permutation(len(train)); chunks = [sorted(order[i:i + 64], key=lambda j: len(train[j]["evidence"])) for i in range(0, len(train), 64)]   # similar lengths together: less padding
        for batch in [c[i:i + 16] for c in chunks for i in range(0, len(c), 16)]:
            b = [train[j] for j in batch]; loss = loss_fn(model(**enc(b)).logits, torch.tensor([p["label"] for p in b]))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(); total += loss.item() * len(b)
        v = score(y(val), predict(val).argmax(1)); history.append(dict(epoch=ep, train_loss=round(total / len(train), 4), val_macro_f1=v["macro_f1"], val_accuracy=v["accuracy"], seconds=round(time.time() - t1)))
        print(which, seed, history[-1], flush=True)
        if v["macro_f1"] > best: best, best_val = v["macro_f1"], v; model.save_pretrained(folder); tok.save_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder)
    t = time.time(); p = predict(test)
    save(f"{which}_finetuned_seed{seed}", model=name, lr=lr, epochs=epochs, batch=16, max_length=256, parameters=sum(q.numel() for q in model.parameters()), train_minutes=round((t - t0) / 60, 1),
         ms_per_pair=round((time.time() - t) / len(test) * 1000, 1), history=history, val=best_val, test=score(y(test), p.argmax(1)))
    np.save(ROOT / "results" / f"nli_{which}_seed{seed}_test_probs.npy", p)


if __name__ == "__main__":
    what, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    baselines() if what == "baselines" else transformer(what, seed)
