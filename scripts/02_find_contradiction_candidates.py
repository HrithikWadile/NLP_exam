"""Build data/rec_triples.json: recommendation -> government reply -> later CCC score,
and list candidates for a genuine contradiction. A person must confirm every candidate."""
import json, re
from pathlib import Path
from bs4 import BeautifulSoup
from openpyxl import load_workbook
from pypdf import PdfReader
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RID = re.compile(r"R20\d\d\s?-\s?\d{3}")
norm = lambda s: re.sub(r"\s+", "", s)

def scores(y):
    out = {}
    for ws in load_workbook(RAW / f"ccc_scores_{y}.xlsx", read_only=True).worksheets:
        head = None
        for n, r in enumerate(ws.iter_rows(values_only=True), 1):
            r = ["" if c is None else str(c).strip() for c in r]
            if "ID" in r and "Recommendation" in r: head = r; continue
            if head and RID.search(" ".join(r)):
                d = dict(zip(head, r)); out[norm(d["ID"])] = dict(row=n, rec=d["Recommendation"], score=d.get("Score", ""), why=d.get("Justification", ""), who=d.get("Responsibility (primary)", ""))
    return out

def replies(y):
    p = RAW / f"govresponse_{y}.pdf"
    if p.exists():
        pages = [re.sub(r"\s+", " ", x.extract_text() or "") for x in PdfReader(p).pages]
    else:
        pages = [re.sub(r"\s+", " ", BeautifulSoup((RAW / f"govresponse_{y}.html").read_text(encoding="utf-8"), "html.parser").get_text(" "))]
    marks, text = [], ""
    for i, t in enumerate(pages, 1): marks.append((len(text), i)); text += t + " "
    page = lambda pos: [i for s, i in marks if s <= pos][-1]
    ms = list(RID.finditer(text)); out = {}
    for a, b in zip(ms, ms[1:] + [None]):
        seg = text[a.end(): b.start() if b else a.end() + 3000].strip()
        k = norm(a.group(0))
        if len(seg) > len(out.get(k, {}).get("text", "")): out[k] = dict(page=page(a.start()), text=seg[:3500])
    return out

PUSH = re.compile(r"(do(?:es)? not (?:agree|accept|believe|consider|support|intend|plan)|disagree|not necessary|no plans|not (?:currently )?(?:intend|planning|appropriate|minded)|already (?:in place|has|have|set|deliver|publish)|we (?:do not|don.t)|rather than|will not (?:be )?|is not (?:needed|required)|remain[s]? (?:of the view|confident)|confident)", re.I)
triples = []
for y in (2022, 2023, 2024, 2025):
    s, g = scores(y), replies(y)
    both = set(s) & set(g)
    print(y, "scored", len(s), "| replies", len(g), "| matched", len(both))
    for k in set(s) | set(g):
        triples.append(dict(year=y, id=k, **{"score": s.get(k, {})}, reply=g.get(k, {}), push=[m.group(0) for m in PUSH.finditer(g.get(k, {}).get("text", ""))][:6]))
(RAW.parent / "rec_triples.json").write_text(json.dumps(triples, ensure_ascii=False, indent=1), encoding="utf-8")
neg = [t for t in triples if re.match(r"(no progress|insufficient|some but)", t["score"].get("score", ""), re.I) and t["reply"]]
print("negative score + a government reply:", len(neg), "| of those with push-back wording:", sum(bool(t["push"]) for t in neg))
