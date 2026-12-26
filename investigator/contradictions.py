"""Do two sources really contradict each other, or do they talk about different things?

Numbers: rules, because transformers compare numbers badly. Two number facts are compared in a fixed order, and the first
difference that explains the gap is the answer:
    entity -> gas -> year -> scope -> value (rounding) -> release date -> nothing explains it
Text: the fine-tuned NLI model says whether two statements exclude each other. Then the same idea: if they talk about
different years, entities or scopes, that difference is reported instead of a contradiction.

Verdicts: agree, different_entity, different_terminology, different_period, different_scope, revision, genuine, unsure.
'unsure' is a real answer: something needed for the decision (usually the scope) is missing in the source.
"""
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .config import ROOT

STATISTICS = ("provisional_statistics", "final_statistics", "data_tables")
NLI_FOLDER = ROOT / "models" / "nli_transfer_seed0"
NOT_STATED = "not stated"


# ---------------------------------------------------------------- numbers
def same_value(a, b):
    """384 and 384.2 agree: compare at the precision of the less precise number."""
    return abs(a["value"] - b["value"]) <= 0.5 * 10 ** -min(a["decimals"], b["decimals"]) + 1e-9


def compare_numbers(a, b, official=()):
    """a, b: facts with the fields of the facts table plus title, family, publisher, published.
    official: published facts of the statistics releases; used to find out which release a report has copied its number from."""
    say = lambda verdict, why: dict(verdict=verdict, why=why, gap=round(a["value"] - b["value"], 2))
    for field, verdict, word in (("entity", "different_entity", "places"), ("metric", "different_entity", "sectors"), ("gas", "different_terminology", "gases"), ("year", "different_period", "years")):
        if a[field] != b[field]: return say(verdict, f"The numbers are for different {word}: {a[field]} and {b[field]}.")
    unknown = NOT_STATED in (a["scope"], b["scope"])
    if a["scope"] != b["scope"] and not unknown:
        return say("different_scope", f"Same year, but a different definition: one is '{a['scope']}', the other '{b['scope']}'.")
    if same_value(a, b): return say("agree", "The values are equal after rounding.")
    if unknown:
        x = a if a["scope"] == NOT_STATED else b
        return say("unsure", f"'{x['title']}' does not say whether aviation and shipping are included, so the two values cannot be compared safely.")
    da, db = a["published"] or "", b["published"] or ""
    if not da or not db: return say("unsure", "The publication date of one document is unknown, so a later revision cannot be ruled out.")
    if a["doc_id"] == b["doc_id"]: return say("genuine", "The same document gives two different values for the same thing.")
    if da == db: return say("genuine", "Both documents were published on the same day and give different values for the same thing.")
    stat = lambda f: f["family"] in STATISTICS
    if stat(a) and stat(b): return say("revision", f"The official estimate was revised between {min(da, db)} and {max(da, db)}.")
    copied = {}
    for name, f, other in (("a", a, b), ("b", b, a)):
        if stat(f): copied[name] = f; continue
        known = [o for o in official if o["published"] <= f["published"] and all(o[k] == f[k] for k in ("entity", "metric", "gas", "year", "scope")) and same_value(o, f)]
        if known: copied[name] = max(known, key=lambda o: o["published"])
    if len(copied) == 2 and copied["a"]["published"] != copied["b"]["published"]:
        return say("revision", f"The values come from different releases of the same statistic: '{copied['a']['title']}' ({copied['a']['published']}) and '{copied['b']['title']}' ({copied['b']['published']}).")
    if a["publisher"] == b["publisher"] and not stat(a): return say("revision", f"The same publisher gave a new estimate later ({min(da, db)} and {max(da, db)}).")
    return say("unsure", "Same place, year, gas and scope, but no release explains the gap. It may be a real conflict or an unpublished revision.")


_FACTS = ("SELECT f.*, d.title, d.family, d.publisher, d.published, c.locator FROM facts f JOIN docs d USING(doc_id) JOIN chunks c ON c.id=f.chunk_id WHERE d.near_duplicate_of IS NULL")


def facts_for(store, entity="UK", metric="total", year=None, gas="GHG"):
    """All facts for one question, taken from the whole index. A top-k search could miss the one document that disagrees."""
    q, p = _FACTS, []
    for k, v in (("entity", entity), ("metric", metric), ("year", year), ("gas", gas)):
        if v is not None: q += f" AND f.{k}=?"; p.append(v)
    return [dict(r) for r in store.db.execute(q + " ORDER BY d.published, f.chunk_id", p)]


def values(facts):
    """Puts equal statements together: one line per scope, value and publication day, with all places where it is written."""
    out = []
    for f in sorted(facts, key=lambda f: (f["published"] or "", -f["decimals"])):
        for v in out:
            if v["scope"] == f["scope"] and v["published"] == f["published"] and v["publisher"] == f["publisher"] and same_value(v, f): v["sources"].append(f); break
        else: out.append(dict(f, sources=[f]))
    return out


def number_report(store, entity="UK", metric="total", year=None, gas="GHG"):
    """Every distinct value for this question and every disagreement between them, with the reason."""
    facts = facts_for(store, entity, metric, year, gas); official = [f for f in facts if f["family"] in STATISTICS]; groups, pairs = values(facts), []
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            r = compare_numbers(a, b, official)
            if r["verdict"] != "agree": pairs.append(dict(r, a=a, b=b))
    return groups, pairs


# ---------------------------------------------------------------- text
@lru_cache(maxsize=2)
def _model(folder):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    return AutoTokenizer.from_pretrained(folder), AutoModelForSequenceClassification.from_pretrained(folder).eval()


def nli(pairs, folder=None, batch=16):
    """[(evidence, claim)] -> probabilities in the order refutes, not enough information, supports."""
    import torch
    if not pairs: return np.zeros((0, 3))
    tok, model = _model(str(folder or NLI_FOLDER)); out = []
    with torch.no_grad():
        for i in range(0, len(pairs), batch):
            e, c = zip(*pairs[i:i + batch])
            out.append(model(**tok(list(e), list(c), truncation="only_first", max_length=256, padding=True, return_tensors="pt")).logits.softmax(-1).numpy())
    return np.vstack(out)


_IAS = re.compile(r"(includ|exclud)\w*[^.]{0,60}(?:IAS|aviation and shipping)", re.I)
_PLACES = re.compile(r"\b(England|Scotland|Wales|Northern Ireland)\b")


def explained(a, b):
    """A difference in entity, period, scope or terminology that already explains why two texts disagree; None if there is none."""
    pa, pb = set(_PLACES.findall(a)), set(_PLACES.findall(b))
    if pa and pb and not pa & pb: return "different_entity", f"They speak about different places: {', '.join(sorted(pa))} and {', '.join(sorted(pb))}."
    ia, ib = {x.lower() for x in _IAS.findall(a)}, {x.lower() for x in _IAS.findall(b)}
    fa, fb = bool(re.search(r"footprint|consumption.based", a, re.I)), bool(re.search(r"footprint|consumption.based", b, re.I))
    if (ia and ib and not ia & ib) or fa != fb and re.search(r"emissions", a) and re.search(r"emissions", b): return "different_scope", "They use a different definition of emissions."
    ya, yb = set(re.findall(r"\b(?:19|20)\d\d\b", a)), set(re.findall(r"\b(?:19|20)\d\d\b", b))
    if ya and yb and not ya & yb: return "different_period", f"They speak about different years: {', '.join(sorted(ya))} and {', '.join(sorted(yb))}."
    return None


def compare_texts(pairs, threshold=0.5, rules=True, folder=None):
    """pairs: [(text a, text b)]. Both directions are scored, because 'a refutes b' and 'b refutes a' should both hold.
    rules=False is the ablation: the NLI model alone."""
    p = nli([x for a, b in pairs for x in ((a, b), (b, a))], folder).reshape(-1, 2, 3) if pairs else []
    out = []
    for (a, b), q in zip(pairs, p):
        m = q.mean(0); r = dict(refutes=round(float(m[0]), 3), neutral=round(float(m[1]), 3), supports=round(float(m[2]), 3))
        why = explained(a, b) if rules else None
        if m[0] < threshold: r.update(verdict="agree" if m[2] >= threshold else "no_conflict_found", why="The model does not find that one statement excludes the other.")
        elif why: r.update(verdict=why[0], why=why[1])
        else: r.update(verdict="genuine", why="Same topic, no difference in place, year or definition found, and the model says the statements exclude each other.")
        out.append(r)
    return out
