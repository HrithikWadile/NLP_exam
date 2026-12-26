"""Download the core document collection and write data/manifest.csv (provenance).

Run from the NLP_exam folder:   python scripts/01_download_data.py
Files that already exist are not downloaded again.

Sources: GOV.UK (Department for Energy Security and Net Zero and its predecessors, Defra)
and the Climate Change Committee. The licence statement is searched for in every file and
the sentence that was found is stored in the manifest. An empty value means "not found in
the file - check the website by hand".
"""
import csv, datetime, hashlib, json, re, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
HEADERS = {"User-Agent": "Mozilla/5.0 (student research script)"}
API = "https://www.gov.uk/api/content"
STAT = "/government/statistics/"
PUB = "/government/publications/"
CCC = "https://www.theccc.org.uk/wp-content/uploads/"

# (doc_id, family, reference_year, GOV.UK page, regex for the attachment title, wanted format)
GOVUK = []
for y in (2019, 2020, 2021, 2022, 2023):
    GOVUK.append((f"provisional_{y}", "provisional_statistics", y,
                  f"{STAT}provisional-uk-greenhouse-gas-emissions-national-statistics-{y}", r"statistical release", "pdf"))
GOVUK += [
    ("provisional_2024", "provisional_statistics", 2024, STAT + "provisional-uk-greenhouse-gas-emissions-statistics-2024", r"statistical release", "pdf"),
    ("provisional_2025", "provisional_statistics", 2025, STAT + "provisional-uk-greenhouse-gas-emissions-statistics-2025", r"statistical release", "html"),
    ("provisional_2025_tables", "data_tables", 2025, STAT + "provisional-uk-greenhouse-gas-emissions-statistics-2025", r"data tables", "xlsx"),
]
for y in (2019, 2020, 2021, 2022):
    GOVUK.append((f"final_{y}", "final_statistics", y,
                  f"{STAT}final-uk-greenhouse-gas-emissions-national-statistics-1990-to-{y}", r"statistical release", "pdf"))
for y in (2023, 2024):
    GOVUK.append((f"final_{y}", "final_statistics", y,
                  f"{STAT}final-uk-greenhouse-gas-emissions-statistics-1990-to-{y}", r"statistical release", "pdf"))
GOVUK += [
    ("final_2024_tables", "data_tables", 2024, STAT + "final-uk-greenhouse-gas-emissions-statistics-1990-to-2024", r"final figures - data tables", "xlsx"),
    ("methodology_2023", "methodology", 2023, STAT + "provisional-uk-greenhouse-gas-emissions-national-statistics-2023", r"methodology summary", "pdf"),
    ("methodology_2025", "methodology", 2025, STAT + "provisional-uk-greenhouse-gas-emissions-statistics-2025", r"methodology summary", "html"),
    ("govresponse_2022", "government_response", 2022, PUB + "committee-on-climate-change-2022-progress-report-government-response", r"", "pdf"),
    ("govresponse_2023", "government_response", 2023, PUB + "committee-on-climate-change-2023-progress-report-government-response", r"", "pdf"),
    ("govresponse_2024", "government_response", 2024, PUB + "committee-on-climate-change-2024-progress-report-government-response", r"", "html"),
    ("govresponse_2025", "government_response", 2025, PUB + "committee-on-climate-change-2025-progress-report-government-response", r"", "pdf"),
    ("carbon_footprint", "consumption_statistics", 2023, STAT + "uks-carbon-footprint", r"", "html"),
]

# (doc_id, family, year, page, direct file url, publication month)
CCC_FILES = [
    ("ccc_progress_2022", "ccc_progress_report", 2022, "https://www.theccc.org.uk/publication/2022-progress-report-to-parliament/", CCC + "2022/06/Progress-in-reducing-emissions-2022-Report-to-Parliament.pdf", "2022-06"),
    ("ccc_progress_2023", "ccc_progress_report", 2023, "https://www.theccc.org.uk/publication/2023-progress-report-to-parliament/", CCC + "2023/06/Progress-in-reducing-UK-emissions-2023-Report-to-Parliament-1.pdf", "2023-06"),
    ("ccc_progress_2024", "ccc_progress_report", 2024, "https://www.theccc.org.uk/publication/progress-in-reducing-emissions-2024-report-to-parliament/", CCC + "2024/07/Progress-in-reducing-emissions-2024-Report-to-Parliament-Web.pdf", "2024-07"),
    ("ccc_progress_2025", "ccc_progress_report", 2025, "https://www.theccc.org.uk/publication/progress-in-reducing-emissions-2025-report-to-parliament/", CCC + "2025/06/Progress-in-reducing-emissions-2025-report-to-Parliament.pdf", "2025-06"),
    ("ccc_progress_2026", "ccc_progress_report", 2026, "https://www.theccc.org.uk/publication/progress-in-reducing-emissions-2026-report-to-parliament/", CCC + "2026/06/Progress-in-reducing-emissions-2026-report-to-Parliament-4789075r42yrdoubcy2dgh012hdcb-uieb782939edih2e.pdf", "2026-06"),
    ("ccc_scores_2022", "ccc_scorecard", 2022, "https://www.theccc.org.uk/publication/2023-progress-report-to-parliament/", CCC + "2023/06/Progress-in-reducing-emissions-2022-recommendation-scores.xlsx", "2023-06"),
    ("ccc_scores_2023", "ccc_scorecard", 2023, "https://www.theccc.org.uk/publication/progress-in-reducing-emissions-2024-report-to-parliament/", CCC + "2024/07/Progress-in-reducing-emissions-2023-recommendation-scores.xlsx", "2024-07"),
    ("ccc_scores_2024", "ccc_scorecard", 2024, "https://www.theccc.org.uk/publication/progress-in-reducing-emissions-2025-report-to-parliament/", CCC + "2025/06/Progress-in-reducing-emissions-2024-recommendation-scores-1.xlsx", "2025-06"),
    ("ccc_scores_2025", "ccc_scorecard", 2025, "https://www.theccc.org.uk/publication/progress-in-reducing-emissions-2026-report-to-parliament/", CCC + "2026/06/Recommendation-scores-Progress-in-reducing-emissions-2025-6y24938ryfguwedhg3y8rty93109iedhgcbwbf2.xlsx", "2026-06"),
]


def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120).read()


def kind(a):
    if a.get("attachment_type") == "html":
        return "html"
    ct = a.get("content_type", "")
    return "pdf" if "pdf" in ct else "xlsx" if "spreadsheetml" in ct else ct


def find_licence(path):
    """Return the licence sentence found inside the file, or an empty string."""
    if path.suffix == ".pdf":
        from pypdf import PdfReader
        pages = PdfReader(path).pages
        idx = list(range(min(6, len(pages)))) + list(range(max(0, len(pages) - 3), len(pages)))
        text = " ".join(pages[i].extract_text() or "" for i in idx)
    elif path.suffix == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True)
        text = " ".join(str(c) for ws in wb.worksheets[:3] for r in ws.iter_rows(max_row=60, values_only=True) for c in r if c)
    else:
        text = re.sub(r"<[^>]+>", " ", path.read_text(encoding="utf-8"))
    m = re.search(r"[^.]{0,90}Open\s+Government\s+Licen[cs]e[^.]{0,60}", re.sub(r"\s+", " ", text), re.I)
    return m.group(0).strip() if m else ""


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []

    def save(doc_id, family, year, title, publisher, page, url, fmt, date, data):
        path = RAW / f"{doc_id}.{fmt}"
        if not path.exists():
            path.write_bytes(data() if callable(data) else data)
        rows.append(dict(doc_id=doc_id, family=family, reference_year=year, title=title, publisher=publisher,
                         published=date, format=fmt, file=f"data/raw/{path.name}", source_page=page, file_url=url,
                         licence_text_in_file=find_licence(path), bytes=path.stat().st_size,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         retrieved=datetime.date.today().isoformat()))
        print(f"ok   {doc_id:26} {fmt:5} {path.stat().st_size/1024:8.0f} KB  licence in file: {'yes' if rows[-1]['licence_text_in_file'] else 'NO'}")

    for doc_id, family, year, page, pattern, fmt in GOVUK:
        try:
            d = json.loads(fetch(API + page))
            atts = [a for a in d["details"].get("attachments", []) if kind(a) == fmt and re.search(pattern, a["title"], re.I)]
            if not atts:
                print("MISS", doc_id, [(kind(a), a["title"][:60]) for a in d["details"].get("attachments", [])]); continue
            a = atts[0]
            org = "; ".join(o["title"] for o in d.get("links", {}).get("organisations", []))
            url = a["url"] if a["url"].startswith("http") else "https://www.gov.uk" + a["url"]
            if fmt == "html":
                def data(u=a["url"], t=a["title"]):
                    body = json.loads(fetch(API + u.replace("https://www.gov.uk", "")))["details"]["body"]
                    return f"<html><head><meta charset='utf-8'><title>{t}</title></head><body><h1>{t}</h1>{body}</body></html>".encode("utf-8")
            else:
                data = lambda u=url: fetch(u)
            date = d.get("first_published_at", "")[:10]
            if fmt == "html":                                        # a yearly page keeps the date of its first edition (2012); the attachment has the date of this edition
                date = (json.loads(fetch(API + url.replace("https://www.gov.uk", ""))).get("first_published_at") or date)[:10]
            save(doc_id, family, year, a["title"], org, "https://www.gov.uk" + page, url, fmt, date, data)
        except Exception as e:
            print("FAIL", doc_id, repr(e)[:150])
    for doc_id, family, year, page, url, date in CCC_FILES:
        try:
            save(doc_id, family, year, url.rsplit("/", 1)[1].rsplit(".", 1)[0].replace("-", " ")[:110], "Climate Change Committee",
                 page, url, url.rsplit(".", 1)[1], date, lambda u=url: fetch(u))
        except Exception as e:
            print("FAIL", doc_id, repr(e)[:150])
    with open(ROOT / "data" / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n{len(rows)} documents, manifest written")


if __name__ == "__main__":
    main()
