"""Does the system notice when the government rejects a recommendation? Usage: python scripts/19_refusal_check.py make | test

make: runs the refusal check of the system on every recommendation that has a reply, then draws up to 10 pairs that it flags and fills up to 20 with pairs
      that it does not flag (random, shuffled). Refusals are rare, so 20 purely random pairs would contain almost none. Pairs that were used or seen before are left out.
      The decisions of the system go to data/eval/refusal_check_system.json. Do not open this file before the labels are finished.
test: compares the human labels with these stored decisions. (The labels were typed into the column 'comment'; if the label column is empty, they are read from there.) The two groups are weighted with their real size to estimate the result for all pairs.
"""
import csv, json, random, re, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from investigator.config import DATA, ROOT

SHEET, KEY, LABEL = DATA / "eval" / "refusal_check.csv", DATA / "eval" / "refusal_check_system.json", "government_rejects (yes/no/unclear)"


def join(chunks):
    """Puts the pieces of one reply together again; the first sentence of a piece repeats the last one of the piece before."""
    text = chunks[0]
    for c in chunks[1:]:
        n = next((n for n in range(min(len(text), len(c)), 15, -1) if text.endswith(c[:n])), 0); text += " " + c[n:].strip()
    return re.sub(r"\s+", " ", text).strip()


def make(seen_files):
    if SHEET.exists() and any(r[LABEL].strip() for r in csv.DictReader(open(SHEET, encoding="utf-8-sig"))): sys.exit("The sheet already contains labels. Nothing was changed.")
    from investigator.investigate import Investigator
    I = Investigator(); db = I.store.db; I._text_step = lambda q, *a, **k: dict(question=q, found=True, absent=[], hits=[])      # the ID is known, so the search step is not needed
    rec, rep, seen = {}, defaultdict(list), set()
    for r in db.execute("SELECT c.rec_id,c.text,c.locator,c.doc_id,d.family FROM chunks c JOIN docs d USING(doc_id) WHERE c.rec_id!='' AND d.family IN ('ccc_progress_report','government_response') ORDER BY c.id"):
        if r["family"] == "government_response": rep[r["rec_id"]].append(dict(r))
        elif r["text"].startswith(r["rec_id"]): rec.setdefault(r["rec_id"], dict(r))
    for f in seen_files: seen |= set(re.findall(r"R20\d\d-\d{3}", Path(f).read_text(encoding="utf-8-sig", errors="ignore")))
    quotes = [q[:60].lower() for r in csv.DictReader(open(DATA / "contradiction_checklist.csv", encoding="utf-8-sig")) for q in (r["quote_a"], r["quote_b"])]
    both = sorted(set(rec) & set(rep)); known = {b for b in both if b in seen or any(q in (rec[b]["text"] + " ".join(x["text"] for x in rep[b])).lower() for q in quotes)}; rows = []
    for n, rid in enumerate(both):
        res = dict(steps=[], supported=[], conflicts=[], inferences=[], missing=[], uncertainty=[]); I._chain(rid, res, "auto", 8, False); c = res["conflicts"]
        score = float(re.search(r"refutes ([\d.]+)", c[0]["why"])[1]) if c else None
        rows.append(dict(rec_id=rid, used_before=rid in known, flagged=bool(c), phrase=bool(c) and "explicit refusal" in c[0]["why"], model=bool(c) and score >= 0.5, score=score, sentence=c[0]["b"] if c else ""))
        if n % 50 == 0: print(n, len(both), flush=True)
    new = [r for r in rows if not r["used_before"]]; groups = {g: [r for r in new if r["flagged"] == g] for g in (True, False)}; rng = random.Random(19)
    print("all pairs", len(rows), "| left out, used or seen before", len(known), "| flagged", len(groups[True]), "by phrase", sum(r["phrase"] for r in groups[True]), "by model", sum(r["model"] for r in groups[True]), "| not flagged", len(groups[False]))
    n = min(10, len(groups[True])); chosen = rng.sample(groups[True], n) + rng.sample(groups[False], 20 - n); rng.shuffle(chosen)
    KEY.write_text(json.dumps(dict(sizes={"flagged": len(groups[True]), "not flagged": len(groups[False])}, decisions_for_all_pairs=rows, rows=[dict(id=f"G{i:02}", **r) for i, r in enumerate(chosen, 1)]), indent=1), encoding="utf-8")
    with open(SHEET, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["id", "rec_id", "recommendation", "recommendation_source", "government_reply (may first repeat the recommendation)", "reply_source", LABEL, "comment"])
        for i, r in enumerate(chosen, 1):
            a, b = rec[r["rec_id"]], rep[r["rec_id"]]; docs = list(dict.fromkeys(x["doc_id"] for x in b))
            w.writerow([f"G{i:02}", r["rec_id"], re.sub(r"\s+", " ", a["text"]), f"{a['doc_id']}, {a['locator']}", " || ".join(join([x["text"] for x in b if x["doc_id"] == d]) for d in docs), "; ".join(f"{d}, {next(x['locator'] for x in b if x['doc_id'] == d)}" for d in docs), "", ""])
    print("written", SHEET.name)


def test():
    human = {r["id"]: (r[LABEL].strip() or r["comment"].strip()).lower() for r in csv.DictReader(open(SHEET, encoding="utf-8-sig"))}; key = json.loads(KEY.read_text(encoding="utf-8")); empty = [i for i, v in human.items() if v not in ("yes", "no", "unclear")]
    if empty: sys.exit(f"Please fill in yes, no or unclear first: {', '.join(empty)}")
    R = [dict(r, human=human[r["id"]]) for r in key["rows"]]; use = [r for r in R if r["human"] != "unclear"]; out = dict(pairs=len(R), unclear=len(R) - len(use), human_yes=sum(r["human"] == "yes" for r in use))
    for name in ("flagged", "phrase", "model"): out[name] = dict(right=sum(r[name] == (r["human"] == "yes") for r in use), found=sum(r[name] and r["human"] == "yes" for r in use), false_alarms=sum(r[name] and r["human"] == "no" for r in use), missed=sum(not r[name] and r["human"] == "yes" for r in use))
    rate = {g: [r["human"] == "yes" for r in use if r["flagged"] == g] for g in (True, False)}
    if all(rate.values()):
        hit, miss = sum(rate[True]) / len(rate[True]) * key["sizes"]["flagged"], sum(rate[False]) / len(rate[False]) * key["sizes"]["not flagged"]
        out["estimate_for_all_pairs"] = dict(precision=round(sum(rate[True]) / len(rate[True]), 3), recall=round(hit / (hit + miss), 3) if hit + miss else None, note="rough: recall depends on very few labels of the group 'not flagged'")
    print(json.dumps(out, indent=1)); (ROOT / "results" / "refusal_check.json").write_text(json.dumps(dict(**out, rows=R), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__": make(sys.argv[2:]) if sys.argv[1] == "make" else test()
