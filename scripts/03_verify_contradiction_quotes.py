"""Check that every quote in the contradiction checklist is word-for-word on the stated page,
then write data/contradiction_checklist.csv. Page = page number in the PDF viewer (first page = 1).
'proposed_label' is a proposal made with AI help. Only 'my_label' (filled in by hand) counts."""
import csv, re, sys
from pathlib import Path
from pypdf import PdfReader
from openpyxl import load_workbook
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
_c = {}
def clean(s):
    s = s.replace("’", "'").replace("‘", "'").replace("–", "-").replace("“", '"').replace("”", '"').replace("₂", "2")
    return re.sub(r"\s+", "", s).lower()
def page(doc, p):
    if doc not in _c: _c[doc] = PdfReader(RAW / f"{doc}.pdf").pages
    return clean(_c[doc][p - 1].extract_text() or "")
# id, proposed label, topic, (doc, page, quote) A, (doc, page, quote) B, why
I = [
 ("C01","genuine","Climate Change Agreements and electrification",("ccc_progress_2022",212,"Climate Change Agreements are disincentivising electrification"),("govresponse_2023",111,"The Government do not agree that the design of the Climate Change Agreements scheme causes a distortive disincentive against electrification"),"Factual claim; government directly denies it. Note: published about 16 months apart."),
 ("C02","genuine","UK global climate leadership",("ccc_progress_2023",13,"The UK has lost its clear global leadership position on climate action"),("govresponse_2023",9,"This Government will ensure the UK maintains its global leadership on tackling climate change"),"Same year, same country: 'has lost' against 'maintains'. Partly a judgement, not a measurement."),
 ("C03","genuine","Will the UK meet its future targets?",("ccc_progress_2023",13,"our confidence in the UK meeting its medium-term targets has decreased in the past year"),("govresponse_2023",9,"confident that we will meet our carbon budget targets and achieve net zero by 2050"),"Opposite assessments of the same targets. Weaker: decreased confidence is not the same as 'will fail'."),
 ("C04","genuine","Airport expansion",("ccc_progress_2023",15,"No airport expansions should proceed until a UK-wide capacity management framework is in place"),("govresponse_2023",43,"We remain of the view that our existing policy frameworks for airport planning"),"Policy position: new framework needed against existing framework is enough."),
 ("C05","genuine","New oil and gas fields",("ccc_progress_2023",15,"Expansion of fossil fuel production is not in line with Net Zero"),("govresponse_2023",17,"This Government will not ban new oil and gas in the North Sea"),"Policy position. Read the paragraph around both quotes before you confirm."),
 ("C06","genuine","Minister-led infrastructure delivery group",("ccc_progress_2023",35,"Create a Minister-led infrastructure delivery group"),("govresponse_2023",54,"we do not believe a wider minister-led infrastructure delivery group is necessary at this time"),"Policy position, explicit rejection."),
 ("C07","genuine","Urban freight pilot schemes",("ccc_progress_2022",575,"Work with the freight industry to design and implement pilot schemes"),("govresponse_2023",124,"We do not believe that pilot schemes are necessary at this stage"),"Policy position, explicit rejection."),
 ("C08","genuine","Climate envoy",("ccc_progress_2023",33,"Announce a Secretary of State-level Climate Envoy"),("govresponse_2023",50,"there are no plans to appoint a climate envoy"),"Policy position, explicit rejection."),
 ("C09","genuine","Eating less meat",("ccc_progress_2022",559,"encourage a 20% shift away from all meat by 2030"),("govresponse_2023",74,"this government does not intend to tell people to not eat meat or dairy"),"Policy position. Borderline: 'encourage' is not the same as 'tell people'."),
 ("N01","revision","UK total emissions 2021",("provisional_2021",1,"424.5 million tonnes carbon dioxide equivalent"),("final_2021",1,"426.5 million tonnes carbon dioxide equivalent"),"Provisional estimate, later replaced by the final figure."),
 ("N02","revision","UK total emissions 2022",("provisional_2022",1,"417.1 million tonnes carbon dioxide equivalent"),("provisional_2023",1,"2022 figure of 406.2 MtCO2e"),"Same year, later release. Check the methodology note for the reason."),
 ("N03","different_scope","UK emissions 2025",("ccc_progress_2026",26,"Provisional emissions for 2025 were 407 MtCO2e, including IAS"),("ccc_progress_2026",26,"Excluding IAS, emissions were 366.6 MtCO2e"),"With and without international aviation and shipping (IAS)."),
 ("N04","different_period","UK total emissions, two years",("final_2021",1,"426.5 million tonnes carbon dioxide equivalent"),("final_2021",1,"2020 figure of 406.3 million tonnes"),"2021 against 2020."),
]
rows, bad = [], 0
for cid, label, topic, a, b, why in I:
    ok = []
    for d, p, q in (a, b):
        hit = clean(q) in page(d, p)
        if not hit:
            near = [i for i in range(1, len(_c[d]) + 1) if clean(q) in page(d, i)]
            print(f"  NOT FOUND {cid} {d} p{p}: {q[:60]}... | found on pages {near[:5]}")
        ok.append(hit)
    bad += not all(ok)
    print(cid, label, "quotes verified" if all(ok) else "CHECK")
    if all(ok):
        rows.append(dict(id=cid, topic=topic, proposed_label=label, doc_a=a[0], page_a=a[1], quote_a=a[2], doc_b=b[0], page_b=b[1], quote_b=b[2], note=why, my_label="", my_comment=""))
with open(ROOT / "data" / "contradiction_checklist.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "verified rows written,", bad, "problems")
