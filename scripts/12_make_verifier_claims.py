"""Claims for testing the verifier. Written by the AI assistant from randomly drawn passages, BEFORE the verifier was written.

Per passage: one correct claim in other words, one claim with a planted error, one plausible claim that the passage does not state.
Passages (not claims) are split into 9 for tuning and 19 for testing. 'claim_ok (yes/no)' in the csv is for the human check.
"""
import csv, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from investigator.config import DATA
from investigator.store import Store

# chunk id: (correct, false, kind of error, not stated)
C = {
171: ("The provisional estimates leave out emissions from international aviation and shipping.", "The estimates include emissions embedded in goods imported into the UK.", "negation", "The uncertainty of the estimates is largest for carbon dioxide."),
302: ("Measured on a territorial basis, the UK produces roughly 1% of the world's emissions.", "Measured on a territorial basis, the UK produces roughly 10% of the world's emissions.", "number", "The UK's share of global emissions has halved since 1990."),
367: ("Four of the seven gases covered are grouped under the name F gases.", "The consumption estimates cover only carbon dioxide and methane.", "negation", "Carbon dioxide makes up most of the consumption emissions."),
159: ("The energy statistics come from BEIS, while the carbon footprint comes from Defra.", "The UK's carbon footprint is published by the Met Office.", "entity", "The carbon footprint statistics are published every month."),
23: ("The residential sector was responsible for 19% of carbon dioxide emissions in 2019.", "In 2019, the public sector emitted 18.0 MtCO2.", "number", "Residential emissions were lower in 2019 than in 2018."),
122: ("Transport emissions dropped by 23.1% in the first quarter of 2021 compared with the same quarter of 2020.", "Carbon dioxide emissions rose by 4.4% in the first quarter of 2021.", "direction", "Emissions from public buildings rose in the first quarter of 2021."),
933: ("Net emissions from land use fell from 13.1 MtCO2e in 1990 to 3.7 MtCO2e in 2020.", "Forest land is the largest source of carbon dioxide emissions and cropland is the main sink.", "entity", "The Government expects the LULUCF sector to become a net sink by 2030."),
860: ("The territorial estimates are the basis for the UK's emissions targets at home and abroad.", "The UK reports these estimates to the UNFCCC every five years.", "number", "Most media reports quote the provisional statistics."),
1221: ("Every new edition recalculates the whole series back to 1990 with one method.", "The time series published in different years can be compared directly with each other.", "negation", "The method changes made this year increased the estimated emissions."),
1299: ("Road traffic went up by 2% in 2023, but road transport emissions went down by 1%.", "The 21% fall in traffic happened between 2007 and 2010.", "year", "Electric cars were the main reason for lower road transport emissions in 2023."),
1047: ("Transport has been the sector with the highest emissions since 2016.", "Energy supply has been the sector with the highest emissions since 2016.", "entity", "Transport emissions were higher in 2021 than in 1990."),
4453: ("Many more offshore wind and solar projects must start construction each year in the 2020s to reach the Government's goals.", "The indicator for onshore wind follows the Energy Security Strategy and not the Balanced Pathway.", "entity", "Getting consent for an offshore wind farm takes four years."),
6995: ("The Government has chosen to close the cross-government climate statistics portal.", "Since the Net Zero Strategy, the Government has made good progress on showing progress against key targets to the public.", "negation", "The statistics portal was closed because it had few visitors."),
7594: ("A record 2 GW of new battery storage is estimated to have been connected to the grid in 2025.", "AR7 contracted 9.4 GW of large-scale solar.", "number", "Rooftop solar is cheaper than large-scale solar."),
6392: ("The Government is asked to open public loans and grants to small and medium-sized businesses.", "The Advisory Group on Business was convened by HM Treasury.", "entity", "Businesses invested more in low-carbon solutions in 2023 than in 2022."),
7193: ("In 2024, the world invested about twice as much in clean energy technologies as in fossil fuel technologies.", "Global investment in clean energy technologies in 2024 was around $1 trillion.", "number", "China accounted for the largest share of clean energy investment."),
7027: ("The Government should set an example by making low-carbon choices itself.", "R2023-162 asks the Government to support people without using regulation or incentives.", "negation", "R2023-162 must be implemented by the end of 2025."),
4047: ("Credible plans cover 39% of the emissions reduction that the Sixth Carbon Budget needs.", "Credible plans cover 24% of the emissions reduction that the Sixth Carbon Budget needs.", "number", "The share covered by credible plans is higher than in the previous report."),
5853: ("The Government needs standards for energy planning and a clear framework for who plans at local, regional and national level.", "The UK has a clear and consistent process for energy planning at all levels.", "negation", "Local authorities lack the staff for energy planning."),
6951: ("The current price in the UK ETS is too low to electrify industry on its own.", "The UK ETS alone is sufficient to drive electrification in industry.", "negation", "The budget of the next offshore wind allocation round will be doubled."),
4108: ("The targets for vans are planned to rise more slowly than the targets for cars.", "Sales of new petrol and diesel vehicles will end by 2040.", "year", "DfT received more than a thousand replies to the consultation."),
7898: ("The 2035 NDC is aligned with the Sixth Carbon Budget.", "After the adjustments to the latest emissions inventory, the 2035 NDC is comfortably met.", "negation", "The 2035 NDC will be updated in 2027."),
5187: ("DfT has the primary responsibility for reforming the Transport Appraisal Guidance.", "HMT has the primary responsibility for reforming the Transport Appraisal Guidance.", "entity", "Public charging costs three times as much as charging at home."),
2253: ("The Fourth Climate Change Risk Assessment is meant to get a bigger research budget.", "The Fourth Climate Change Risk Assessment will rely only on a synthesis of available evidence.", "negation", "The Fourth Climate Change Risk Assessment will be published in 2026."),
3633: ("Drax will be supported to run at a load factor of no more than 27%.", "Under the new arrangement, Drax will run more often than it does now.", "direction", "Drax employs fewer people under the new arrangement."),
3315: ("A taskforce was set up to find out what holds back onshore wind developers and how to solve it.", "The consultation on the National Planning Policy Framework was launched in July 2023.", "year", "The Onshore Wind Industry Taskforce has 20 members."),
2790: ("DESNZ is the lead department for helping people to make green choices.", "The 'It All Adds Up' campaign was launched in 2020.", "year", "The 'It All Adds Up' campaign reached more than ten million households."),
3787: ("The 2026 update uses a newer version of the FIGARO database for trade data.", "The estimates for England are a fixed share of the UK total.", "negation", "The change of database raised the estimate of the UK's carbon footprint."),
}
if __name__ == "__main__":
    s, ids = Store(), sorted(C); random.Random(2026).shuffle(ids); tune, rows = set(ids[:9]), []
    for cid in ids:
        ch = s.chunk(cid); good, false, kind, open_ = C[cid]
        for claim, label, err in ((good, "supported", ""), (false, "contradicted", kind), (open_, "not_stated", "")):
            rows.append({"id": f"V{len(rows) + 1:02d}", "split": "tune" if cid in tune else "test", "chunk_id": cid, "doc_id": ch["doc_id"], "place": ch["locator"], "passage": ch["text"], "claim": claim, "label": label, "planted_error": err, "claim_ok (yes/no)": "", "comment": ""})
    out = DATA / "eval" / "verifier_claims.csv"
    if out.exists(): sys.exit("verifier_claims.csv exists already; it is not overwritten, because it may contain human checks")
    with open(out, "w", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(C), "passages,", len(rows), "claims,", sum(r["split"] == "test" for r in rows), "for the test")
