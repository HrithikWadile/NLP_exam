"""Contradiction detection against the labels that a human gave in data/contradiction_checklist.csv. Ablation: the NLI model without rules.

The 13 pairs are few, so the numbers only show a tendency. 'genuine' = one source rejects or denies what the other says."""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from investigator.config import DATA, ROOT
from investigator.contradictions import STATISTICS, compare_numbers, compare_texts, facts_for
from investigator.store import Store
import re

rows = list(csv.DictReader(open(DATA / "contradiction_checklist.csv", encoding="utf-8-sig"))); s = Store(); d = s.docs(); out = []


def fact(doc, quote):
    """The number fact of this document that the quote talks about. A year in the quote decides; otherwise the year of the report."""
    values = [float(x) for x in re.findall(r"(?<![\d.])\d{3}(?:\.\d+)?(?= ?(?:Mt|million))", quote)]; years = [int(y) for y in re.findall(r"\b(20\d\d) figure|for (20\d\d)", quote) for y in y if y]
    f = [dict(r) for r in s.db.execute("SELECT * FROM facts WHERE doc_id=? AND metric='total' AND gas='GHG'", (doc,)) if abs(r["value"] - values[0]) < 0.051 and (not years or r["year"] in years)]
    return {**f[0], **{k: d[doc][k] for k in ("title", "family", "publisher", "published")}} if f else None


texts = [r for r in rows if r["id"].startswith("C")]
for use, name in ((True, "with rules"), (False, "NLI alone")):
    for r, v in zip(texts, compare_texts([(r["quote_a"], r["quote_b"]) for r in texts], rules=use)): r[name] = v["verdict"]; r["refutes"] = v["refutes"]
numbers = [r for r in rows if r["id"].startswith("N")]
alone = compare_texts([(r["quote_a"], r["quote_b"]) for r in numbers], rules=False)
for r, v in zip(numbers, alone):
    a, b = fact(r["doc_a"], r["quote_a"]), fact(r["doc_b"], r["quote_b"]); r["NLI alone"], r["refutes"] = v["verdict"], v["refutes"]
    r["with rules"] = compare_numbers(a, b, [f for f in facts_for(s, year=a["year"]) if f["family"] in STATISTICS])["verdict"] if a and b else "fact not found"
same = lambda want, got: want == got or (want == "not_contradiction" and got in ("no_conflict_found", "agree"))
for r in rows: out.append(dict(id=r["id"], topic=r["topic"], human=r["my_label"].strip(), **{k: r[k] for k in ("with rules", "NLI alone", "refutes")})); print(out[-1])
res = {"pairs": len(rows), **{k: dict(correct=sum(same(r["my_label"].strip(), r[k]) for r in rows), texts=sum(same(r["my_label"].strip(), r[k]) for r in texts), numbers=sum(same(r["my_label"].strip(), r[k]) for r in numbers), false_alarms=sum(r[k] == "genuine" and r["my_label"].strip() != "genuine" for r in rows)) for k in ("with rules", "NLI alone")}, "rows": out}
print({k: v for k, v in res.items() if k != "rows"}); (ROOT / "results" / "contradictions.json").write_text(json.dumps(res, indent=1))
