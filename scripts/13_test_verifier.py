"""Test of the verifier on claims with a known answer (data/eval/verifier_claims.csv). Usage: 13_test_verifier.py tune | test

tune: 9 tuning passages, used to choose which sentences the model reads and the threshold of the word-overlap baseline. test: scores the fixed settings once on the 19 test passages.
Main question: does the verifier let a wrong or unstated claim pass as 'supported'? That is the expensive error.
"""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import f1_score
from investigator import verify
from investigator.config import DATA, ROOT
from investigator.textutil import tokens

L = ["contradicted", "not_stated", "supported"]
part = sys.argv[1]
rows = [r for r in csv.DictReader(open(DATA / "eval" / "verifier_claims.csv", encoding="utf-8-sig")) if r["split"] == part and r["claim_ok (yes/no)"].strip().lower() != "no"]
true = [r["label"] for r in rows]
overlap = np.array([len(set(tokens(r["claim"])) & set(tokens(r["passage"]))) / max(1, len(set(tokens(r["claim"])))) for r in rows])


def score(pred):
    t, p = np.array(true) == "supported", np.array(pred) == "supported"
    ok = lambda kind: round(float(np.mean([q != "supported" for q, x in zip(pred, true) if x == kind])), 3)
    return dict(correct_claims_accepted=round(float(p[t].mean()), 3), false_claims_stopped=ok("contradicted"), unstated_claims_stopped=ok("not_stated"), f1_supported=round(f1_score(t, p), 3),
                macro_f1_three_way=round(f1_score(true, pred, average="macro", labels=L, zero_division=0), 3))


READY = "cross-encoder/nli-distilroberta-base"
raw = {}
for name, folder in (("finetuned", None), ("ready", READY)):
    out = []
    for r in rows:
        if name == "ready":                                            # this model has another label order: contradiction, entailment, neutral
            keep = verify.nli; verify.nli = lambda p, f, keep=keep: keep(p, f)[:, [0, 2, 1]]
        out.append(verify.verify_claim(r["claim"], [r["passage"]], folder=folder, support=0.5, refute=0.5))
        if name == "ready": verify.nli = keep
    raw[name] = out


def decide(name, s, f, numbers=True):
    pred = []
    for x in raw[name]:
        wrong = numbers and any("the passage gives" in w for w in x["reasons"]); missing = numbers and x["missing"]
        pred.append("contradicted" if wrong or (x["refute"] >= f and x["refute"] > x["support"]) else "supported" if not missing and x["support"] >= s else "not_stated")
    return pred


only_numbers = ["not_stated" if x["missing"] else "supported" for x in raw["finetuned"]]
SET = DATA / "eval" / "verifier_settings.json"
if part == "tune":                                                     # the only tuned number is the word-overlap baseline; our own thresholds stay at 0.5
    best = max(np.arange(0.3, 0.96, 0.05), key=lambda t: score(["supported" if o >= t else "not_stated" for o in overlap])["f1_supported"])
    SET.write_text(json.dumps({"overlap": round(float(best), 2)}))
best = json.loads(SET.read_text()); ft = rd = (verify.SUPPORT, verify.REFUTE)
res = {"claims": len(rows),
       "accept everything": score(["supported"] * len(rows)),
       "word overlap": score(["supported" if o >= best["overlap"] else "not_stated" for o in overlap]),
       "numbers only": score(only_numbers),
       "ready-made NLI + numbers": score(decide("ready", *rd)),
       "fine-tuned NLI without numbers (ablation)": score(decide("finetuned", *ft, numbers=False)),
       "fine-tuned NLI + numbers (our verifier)": score(decide("finetuned", *ft))}
for k, v in res.items(): print(f"{k:45}", v)
pred = decide("finetuned", *ft); res["errors"] = []
for r, p, x in zip(rows, pred, raw["finetuned"]):
    if p != r["label"]: res["errors"].append(dict(id=r["id"], claim=r["claim"], label=r["label"], planted=r["planted_error"], got=p, reasons=x["reasons"]))
for e in res["errors"]: print("  ", e["id"], e["label"], "->", e["got"], "|", e["claim"], "|", e["reasons"])
(ROOT / "results" / f"verifier_{part}.json").write_text(json.dumps(res, indent=1))
