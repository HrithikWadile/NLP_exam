"""Is a generated claim really backed by the evidence? Three checks that do not depend on the model that wrote the answer.

1. Numbers: every number, year and ID of the claim must be written in the passage. If the claim is an emission figure, it is also
   compared with the extracted number facts of the passage (same place, gas, year and scope, but another value = contradicted).
2. Entailment: the fine-tuned NLI model reads the passage and the claim: supports / refutes / not enough information.
3. Coverage (for the whole answer): is there a supported claim for every part of the question?
A claim is 'supported' only if check 1 AND check 2 agree. Then: answer, retrieve again, or abstain.
"""
import re

import numpy as np

from .chunking import sentences
from .contradictions import nli
from .extract import number_facts
from .store import embed

SUPPORT, REFUTE = 0.5, 0.5                                             # kept at the neutral value: 27 tuning claims are too few to tune thresholds finely
_NUMBER = re.compile(r"R20\d\d-\d{3}|(?<![\w.])\d[\d,]*(?:\.\d+)?")


def numbers(text):
    """'1,050.0' and '1050' are the same number. Digits inside names such as CO2 or AR7 are not numbers."""
    out = set()
    for m in _NUMBER.findall(text):
        m = m.rstrip(",")
        out.add(m if m.startswith("R") else f"{float(m.replace(',', '')):g}")
    return out


def windows(claim, passage, top=3):
    """The sentences closest in meaning to the claim, each with the sentence before it. The whole passage is NOT scored:
    on the tuning claims the model then found support in the wrong part of it. Single sentences lose words like 'it' or 'this sector'."""
    s = sentences(passage)
    if len(s) < 3: return [passage]
    sim = embed(s) @ embed([claim])[0]
    return [" ".join(s[max(0, i - 1):i + 1]) for i in np.argsort(-sim)[:top]]


def number_check(claim, passage, family=""):
    """-> (missing numbers, reason if an emission figure differs)"""
    missing = sorted(numbers(claim) - numbers(passage)); wrong = None
    for c in number_facts(claim, family):
        same = [p for p in number_facts(passage, family) if p["metric"] != "other" and all(p[k] == c[k] for k in ("entity", "metric", "gas", "year"))
                and (p["scope"] == c["scope"] or "not stated" in (p["scope"], c["scope"]))]
        if same and all(abs(p["value"] - c["value"]) > 0.5 * 10 ** -min(p["decimals"], c["decimals"]) for p in same):
            wrong = f"the passage gives {same[0]['value']} for {c['year']}, not {c['value']}"
    return missing, wrong


def verify_claim(claim, passages, support=None, refute=None, use_numbers=True, use_nli=True, folder=None):
    """passages: [text] or [chunk dict]. Returns the verdict, the passage that decides it, and the reasons."""
    support, refute = SUPPORT if support is None else support, REFUTE if refute is None else refute
    texts = [p["text"] if isinstance(p, dict) else p for p in passages]
    if not texts: return dict(claim=claim, verdict="not_stated", passage=None, support=0.0, refute=0.0, reasons=["no evidence"])
    W = [windows(claim, t) for t in texts] if use_nli else [[] for _ in texts]
    P = nli([(w, claim) for ws in W for w in ws], folder) if use_nli else np.zeros((0, 3))
    results, at = [], 0
    for i, (t, ws) in enumerate(zip(texts, W)):
        fam = passages[i].get("family", "") if isinstance(passages[i], dict) else ""
        p = P[at:at + len(ws)]; at += len(ws)
        s, r = (float(p[:, 2].max()), float(p[:, 0].max())) if use_nli else (1.0, 0.0)
        missing, wrong = number_check(claim, t, fam) if use_numbers else ([], None)
        why = []
        if missing: why.append("not in the passage: " + ", ".join(missing))
        if wrong: why.append(wrong)
        if use_nli: why.append(f"model: supports {s:.2f}, refutes {r:.2f}")
        if wrong: v = "contradicted"
        elif use_nli and r >= refute and r > s: v = "contradicted"
        elif not missing and s >= support: v = "supported"
        else: v = "not_stated"
        results.append(dict(verdict=v, passage=i, support=round(s, 3), refute=round(r, 3), missing=missing, reasons=why))
    good = [x for x in results if x["verdict"] == "supported"]; bad = [x for x in results if x["verdict"] == "contradicted"]
    best = max(good, key=lambda x: x["support"]) if good else max(bad, key=lambda x: x["refute"]) if bad else max(results, key=lambda x: x["support"])
    return dict(best, claim=claim, conflicting=[x["passage"] for x in bad] if good else [])
