"""Random sample of extracted number facts for checking by hand (fills data/eval/fact_check.csv once, never overwrites)."""
import csv, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from investigator.config import DATA
from investigator.store import Store
out = DATA / "eval" / "fact_check.csv"
if out.exists(): sys.exit(f"{out} exists already")
s = Store(); rows = [dict(r) for r in s.db.execute("SELECT f.*, c.locator FROM facts f JOIN chunks c ON c.id=f.chunk_id WHERE f.metric NOT IN ('other','footprint part')")]
text = [r for r in rows if "tables" not in r["doc_id"]]; tab = [r for r in rows if "tables" in r["doc_id"]]
print(len(rows), "comparable facts:", len(text), "from text,", len(tab), "from tables")
random.seed(2026)                     # seed 42 was the first sample: used to repair the rules, so not used for measuring
pick = random.sample(text, 30) + random.sample(tab, 5)
cols = ["doc_id", "locator", "entity", "metric", "gas", "year", "value", "scope", "sentence"]
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(cols + ["all_correct (yes/no)", "what_is_wrong"])
    for r in pick: w.writerow([r[c] for c in cols] + ["", ""])
for i, r in enumerate(pick, 1): print(i, [r[c] for c in cols[:8]], "|", r["sentence"][:330] if "tables" not in r["doc_id"] else r["sentence"][-90:])
