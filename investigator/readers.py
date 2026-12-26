"""Read PDF, HTML, XLSX, DOCX and TXT files into a list of (locator, text) blocks.

The locator is what we later show as the source: 'p. 13', 'section Key findings', 'sheet 1a_GHG row 8'.
"""
import re
from collections import Counter
from pathlib import Path

MAX_SHEET_ROWS = 340
REC_ID = re.compile(r"R(20\d\d)\s*-\s*(\d{3})")


# Contact details of named civil servants are not needed for the task, so they are not stored.
_CONTACT = re.compile(r"Responsible statisticians?:.{0,60}?(?=Email|Tel|Media|\n)|[\w.+-]+@[\w-]+\.[\w.]+|(?<!\d)0\d{2,4} ?\d{3,4} ?\d{3,4}(?!\d)", re.I | re.S)


def clean(text):
    """Repair typical PDF problems without changing the content."""
    text = _CONTACT.sub(" ", text)
    text = text.replace("­", "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("₂", "2").replace(" ", " ")
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "-", text)        # low-\ncarbon -> low-carbon
    text = REC_ID.sub(r"R\1-\2", text)                               # R2022-\n244 -> R2022-244
    text = re.sub(r"CO\s+2\s*e\b", "CO2e", text)
    text = re.sub(r"\bMt\s+CO2", "MtCO2", text)
    text = re.sub(r"\(\s*(MtCO2e?|GHG|CO2e?)\s*\)", r"(\1)", text)
    return re.sub(r"\s+", " ", text).strip()


def _read_pdf(path, max_pages=None):
    from pypdf import PdfReader
    pages = [(p.extract_text() or "") for p in PdfReader(path).pages[:max_pages]]
    # A running header or footer is one of the first or last 3 lines of a page and (ignoring digits)
    # comes back on at least 30% of the pages. Lines in the middle are never removed: an earlier
    # version did that and deleted the recommendation IDs in the government replies.
    key = lambda line: re.sub(r"\d+", "#", line).strip().lower()
    lines = [[l for l in t.splitlines() if l.strip()] for t in pages]
    edge = lambda ls: ls[:3] + (ls[-3:] if len(ls) > 6 else [])
    seen = Counter(k for ls in lines for k in {key(l) for l in edge(ls)})
    limit = max(4, 0.3 * len(pages))
    is_header = lambda l: seen[key(l)] >= limit and not re.match(r"\s*R20\d\d", l)
    out = []
    for i, ls in enumerate(lines, 1):
        n = len(ls)
        body = "\n".join(l for j, l in enumerate(ls) if not ((j < 3 or j >= n - 3) and is_header(l)))
        if body.strip():
            out.append((f"p. {i}", clean(body)))
    return out


def _read_html(path):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(Path(path).read_text(encoding="utf-8", errors="replace"), "html.parser")
    for t in soup(["script", "style", "nav"]):
        t.decompose()
    out, head, buf = [], "start", []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr"]):
        if el.name in ("h1", "h2", "h3"):
            if buf: out.append((f"section '{head}'", clean(" ".join(buf))))
            head, buf = clean(el.get_text(" "))[:80], []
        elif el.name in ("h4", "h5", "h6"):                           # small headings stay in the text
            buf.append(clean(el.get_text(" ")))
        elif el.name == "p" and el.find_parent(["li", "tr"]):
            continue                                                  # would be read twice
        elif el.name == "li" and el.find_parent("li"):
            continue
        else:
            t = clean(el.get_text(" "))
            if t: buf.append(t if t[-1] in ".:;!?" else t + ".")
    if buf: out.append((f"section '{head}'", clean(" ".join(buf))))
    return out


def _read_xlsx(path):
    """One block per table row. 'Year' tables become a sentence with year: value pairs."""
    from openpyxl import load_workbook
    out = []
    for ws in load_workbook(path, read_only=True, data_only=True).worksheets:
        if (ws.max_row or 0) > MAX_SHEET_ROWS:                         # lookup lists; noted, not silently dropped
            out.append((f"sheet {ws.title}", f"Sheet {ws.title} has {ws.max_row} rows and was not indexed row by row."))
            continue
        title, header, years, labels, part = ws.title, None, {}, [], ""
        for n, row in enumerate(ws.iter_rows(values_only=True), 1):
            cells = [None if c is None or str(c).strip() == "" else c for c in row]
            full = [c for c in cells if c is not None]
            if not full: continue
            if header is None:
                yrs = {i: int(m.group(0)) for i, c in enumerate(cells) if c is not None and (m := re.match(r"(19|20)\d\d", str(c))) and len(str(c)) < 12}
                if len(yrs) >= 5 or (len(full) >= 4 and all(isinstance(c, str) and len(c) < 60 for c in full)):
                    header, years = [None if c is None else str(c).strip() for c in cells], yrs
                    labels = [""] * (min(yrs) if yrs else 0)
                elif n == 1:
                    title = clean(str(full[0]))
                elif len(str(full[0])) > 60:
                    out.append((f"sheet {ws.title} row {n}", clean(" ".join(map(str, full)))))
                continue
            if years:
                again = [c for c in cells if c is not None and re.fullmatch(r"(19|20)\d\d(\.0)?", str(c))]
                if len(full) == 1 or len(again) >= 5:                  # a heading inside the table, e.g. 'Temperature adjusted'
                    if isinstance(full[0], str): part = clean(full[0])[:120].rstrip(' :')
                    continue
                first = min(years)
                new = [clean(str(c)) if c is not None else "" for c in cells[:first]]
                for i, v in enumerate(new):                            # merged cells: repeat the label above
                    if v: labels[i:] = [v] + [""] * (len(labels) - i - 1)
                values = [(y, cells[i]) for i, y in years.items() if i < len(cells) and isinstance(cells[i], (int, float))]
                name = " / ".join(l for l in labels if l)
                if values and name and len([l for l in labels if l]) <= 2:
                    out.append((f"sheet {ws.title} row {n}", f"{title}. {part + ' - ' if part else ''}{name}: " + "; ".join(f"{y}: {v:.1f}" for y, v in values) + "."))
            else:
                pairs = [f"{h}: {clean(str(c))}" for h, c in zip(header, cells) if h and c is not None]
                if len(pairs) >= 2: out.append((f"sheet {ws.title} row {n}", ". ".join(pairs) + "."))
    return out


def _read_docx(path):
    """A .docx file is a zip archive with XML inside, so no extra library is needed."""
    import zipfile
    from xml.etree import ElementTree as ET
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    root = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    paras = [clean("".join(t.text or "" for t in p.iter(w + "t"))) for p in root.iter(w + "p")]
    paras = [p for p in paras if p]
    return [(f"paragraphs {i + 1}-{min(i + 10, len(paras))}", " ".join(paras[i:i + 10])) for i in range(0, len(paras), 10)]


READERS = {".pdf": _read_pdf, ".html": _read_html, ".htm": _read_html, ".xlsx": _read_xlsx, ".docx": _read_docx,
           ".txt": lambda p: [("text", clean(Path(p).read_text(encoding="utf-8", errors="replace")))]}


def read_blocks(path, max_pages=None):
    path = Path(path)
    if path.suffix.lower() not in READERS:
        raise ValueError(f"unsupported format {path.suffix}; supported: {', '.join(READERS)}")
    blocks = [(loc, t) for loc, t in (_read_pdf(path, max_pages) if path.suffix.lower() == ".pdf" else READERS[path.suffix.lower()](path)) if t]
    if not blocks:
        raise ValueError("no text found (a scanned PDF would need OCR, which this system does not do)")
    return blocks
