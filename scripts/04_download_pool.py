"""Download OLDER official documents into data/pool (provenance in data/pool_manifest.csv).

They are used for two things only:
1. training the document classifier (the core collection is its test set, so train and test are different documents);
2. extra documents for the index-size and latency experiments.
They are NOT part of the hand-checked core collection.
"""
import csv, datetime, hashlib, importlib.util, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dl", ROOT / "scripts" / "01_download_data.py")
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
POOL = ROOT / "data" / "pool"
S, P = dl.STAT, dl.PUB
PAGES = []  # (label, year, page, title regex, title exclude regex)
REL = r"(statistical release|statistical summary|provisional figures|final figures)"
for y in (2013, 2014, 2015, 2016, 2017, 2018):
    slug = "provisional-uk-emissions-estimates" if y == 2013 else f"provisional-uk-greenhouse-gas-emissions-national-statistics-{y}"
    PAGES.append(("provisional_statistics", y, S + slug, REL, r"(table|annex|data|method)"))
    PAGES.append(("data_tables", y, S + slug, r"(table|data)", r"(method)"))
for y in (2014, 2015, 2016, 2017, 2018):
    slug = f"final-uk-greenhouse-gas-emissions-national-statistics-1990-{'to-' if y == 2018 else ''}{y}"
    PAGES.append(("final_statistics", y, S + slug, REL, r"(table|annex|data|method|end.?user|industrial)"))
    PAGES.append(("data_tables", y, S + slug, r"(table|data)", r"(method)"))
for y in range(2015, 2022):
    slug = f"committee-on-climate-changes-{y}-progress-report{'s' if y == 2019 else ''}-government-response{'s' if y == 2019 else ''}"
    PAGES.append(("government_response", y, P + slug, r"", r"(welsh|summary)"))
for y in (2021, 2022):
    PAGES.append(("methodology", y, f"{S}provisional-uk-greenhouse-gas-emissions-national-statistics-{y}", r"method", r"$^"))
PAGES.append(("methodology", 2024, S + "provisional-uk-greenhouse-gas-emissions-statistics-2024", r"method", r"$^"))
CCC = [("ccc_progress_report", 2021, dl.CCC + "2021/06/Progress-in-reducing-emissions-2021-Report-to-Parliament.pdf"),
       ("ccc_progress_report", 2025, dl.CCC + "2025/02/The-Seventh-Carbon-Budget.pdf"),
       ("ccc_scorecard", 2021, dl.CCC + "2022/06/Progress-in-reducing-emissions-2021-Recommendation-scores.xlsx")]
rows = []
def save(label, year, title, page, url, fmt, data):
    h = hashlib.sha256(data).hexdigest()
    if any(r["sha256"] == h for r in rows): return
    name = f"pool_{label}_{year}_{h[:6]}.{fmt}"; (POOL / name).write_bytes(data)
    rows.append(dict(doc_id=name.rsplit(".", 1)[0], family=label, reference_year=year, title=title, format=fmt, file=f"data/pool/{name}",
                     source_page=page, file_url=url, bytes=len(data), sha256=h, retrieved=datetime.date.today().isoformat()))
for label, year, page, inc, exc in PAGES:
    try:
        atts = json.loads(dl.fetch(dl.API + page))["details"].get("attachments", [])
    except Exception as e:
        print("FAIL", label, year, repr(e)[:80]); continue
    want = ("xlsx",) if label == "data_tables" else ("pdf",)
    got = 0
    for a in atts:
        if dl.kind(a) in want and re.search(inc, a["title"], re.I) and not re.search(exc, a["title"], re.I) and got < (1 if label == "data_tables" else 2) and a.get("file_size", 0) < 8e6:
            save(label, year, a["title"], page, a["url"], dl.kind(a), dl.fetch(a["url"])); got += 1
    print(label, year, "files:", got, "" if got else [(dl.kind(a), a["title"][:50]) for a in atts][:4])
for label, year, url in CCC:
    try: save(label, year, url.rsplit("/", 1)[1], "https://www.theccc.org.uk/", url, url.rsplit(".", 1)[1], dl.fetch(url)); print(label, year, "ok")
    except Exception as e: print("FAIL", label, year, repr(e)[:80])
with open(ROOT / "data" / "pool_manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "pool documents", round(sum(r["bytes"] for r in rows) / 1e6), "MB")
