"""24 TUNING questions (never part of the test set) to compare retrieval strategies while building.

Gold evidence = (document, pattern). A hit is correct if it comes from that document AND its text
contains the pattern. This does not depend on chunk borders, so chunk sizes can be compared later.
"""
import json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from investigator import config
from investigator.config import DATA, ROOT
from investigator.retrieval import Retriever, route

G = [  # type, question, [(doc, regex)] - any one of them is enough
 ("exact", "What does recommendation R2025-083 ask for?", [("ccc_progress_2025", "common sustainability framework for biomass"), ("govresponse_2025", "common sustainability framework for biomass"), ("ccc_scores_2025", "common sustainability framework for biomass")]),
 ("exact", "What is recommendation R2023-191 about?", [("ccc_progress_2023", "licence for burning management"), ("govresponse_2023", "licence for burning management")]),
 ("exact", "What did the government say about R2023-174?", [("govresponse_2023", "carbon impact assessment")]),
 ("exact", "Which document gives a value of 984 MtCO2e?", [("carbon_footprint", r"\b984\b")]),
 ("exact", "Which release reports 454.8 million tonnes?", [("final_2019", r"454\.8")]),
 ("exact", "What is said about the Muirburn Code?", [("govresponse_2023", "Muirburn Code"), ("ccc_progress_2023", "Muirburn Code")]),
 ("semantic", "Why does cold weather push emissions up?", [(d, "cold winter|higher demand for fuel for space heating") for d in ("methodology_2025", "methodology_2023", "provisional_2019", "provisional_2020", "provisional_2021", "provisional_2022", "provisional_2023", "provisional_2024", "provisional_2025")]),
 ("semantic", "How are pollution effects of goods made overseas but used at home counted?", [("carbon_footprint", "Multi-Regional|produced overseas|embedded in overseas|imported goods")]),
 ("semantic", "How trustworthy are the early estimates compared with the later ones?", [("methodology_2025", "within one percentage point|reliability"), ("methodology_2023", "percentage point|reliability")]),
 ("semantic", "Which gases are counted as warming the planet?", [(d, "sulphur hexafluoride") for d in ("carbon_footprint", "final_2019", "final_2020", "final_2021", "final_2022", "final_2023", "final_2024", "final_2024_tables", "provisional_2020", "provisional_2021", "provisional_2022", "provisional_2023", "provisional_2024", "provisional_2025")]),
 ("semantic", "Support for workers who lose their jobs because of the move away from fossil fuels", [("ccc_scores_2024", "workers and communities"), ("ccc_progress_2023", "workers and communities"), ("govresponse_2024", "workers and communities"), ("govresponse_2023", "workers and communities"), ("ccc_progress_2024", "workers and communities"), ("ccc_scores_2023", "workers and communities")]),
 ("semantic", "Why is flying left out of the national total?", [("methodology_2025", "not included in UK emissions totals|not included in the UK"), ("methodology_2023", "not included"), ("final_2024", "aviation and shipping.{0,200}not included|not included.{0,200}aviation"), ("final_2023", "aviation and shipping.{0,200}not included|not included.{0,200}aviation")]),
 ("temporal", "What were total UK greenhouse gas emissions in 2019 according to the final figures?", [("final_2019", r"454\.8")]),
 ("temporal", "How much carbon dioxide did the UK emit in 2019 in the provisional release?", [("provisional_2019", r"351\.5")]),
 ("temporal", "What was the UK total for 2020 in the provisional statistics?", [("provisional_2020", r"414\.1")]),
 ("temporal", "What is the latest carbon footprint of the UK?", [("carbon_footprint", r"\b699\b")]),
 ("temporal", "What did the CCC report as UK emissions in 2023 in its 2024 progress report?", [("ccc_progress_2024", r"423\.3")]),
 ("temporal", "UK net greenhouse gas emissions in 2023, final figures", [("final_2023", r"\b385(?:\.0)?\b"), ("final_2024_tables", r"2023: 383\.9")]),
 ("relationship", "Who is responsible for R2022-319?", [("ccc_scores_2022", "Defra"), ("ccc_progress_2022", "Defra"), ("ccc_scores_2023", "Defra")]),
 ("relationship", "Which department is responsible for clearer planning guidance on assessing carbon impacts?", [("govresponse_2023", "(?s)carbon impacts.*DLUHC"), ("ccc_progress_2023", "(?s)carbon impacts.*DLUHC")]),
 ("relationship", "How did the CCC score progress on R2025-074?", [("ccc_scores_2025", "Good progress")]),
 ("relationship", "What score did the CCC give to limiting the expansion of fossil fuel production?", [("ccc_scores_2024", "(?s)Limit expansion of fossil fuel.*Score")]),
 ("relationship", "What did the CCC recommend about local authorities and public transport, walking and cycling?", [("ccc_progress_2025", "public transport, walking, and cycling"), ("govresponse_2025", "public transport, walking, and cycling"), ("ccc_scores_2025", "public transport, walking, and cycling")]),
 ("relationship", "How did the government respond to the recommendation on large-scale biomass power plants after 2027?", [("govresponse_2025", "(?s)biomass.*10 February 2025|transitional support for large.scale biomass")]),
]
if __name__ == "__main__":
    qs = [dict(id=f"T{i:02}", type=t, question=q, evidence=[dict(doc=d, pattern=p) for d, p in e]) for i, (t, q, e) in enumerate(G, 1)]
    (DATA / "eval" / "tuning_queries.json").write_text(json.dumps(qs, indent=1, ensure_ascii=False), encoding="utf-8")
    r = Retriever(); ok = lambda h, e: h["doc_id"] == e["doc"] and re.search(e["pattern"], h["text"], re.I)
    for q in qs:                                                      # gold evidence must really exist
        for e in q["evidence"]:
            e["n"] = sum(bool(re.search(e["pattern"], x[0], re.I)) for x in r.store.db.execute("SELECT text FROM chunks WHERE doc_id=?", (e["doc"],)))
        if not any(e["n"] for e in q["evidence"]): print("NO EVIDENCE IN INDEX:", q["id"], q["question"])
    r.dense("warm up")
    out = {}
    print(f"{'mode':14}{'MRR':>6}{'hit@1':>7}{'hit@3':>7}{'hit@8':>7}{'ms':>6}   MRR per type")
    r.search("warm up", 8, "bm25", rerank=True)
    for mode in ("bm25", "dense", "hybrid", "auto w1", "auto", "hybrid+rerank", "auto+rerank"):
        config.STRUCTURED_WEIGHT = 1 if mode == "auto w1" else 2
        rr, types, t = [], {}, time.time()
        for q in qs:
            _, hits = r.search(q["question"], 8, mode.split("+")[0].split()[0], rerank="rerank" in mode)
            rank = next((i for i, h in enumerate(hits, 1) if any(ok(h, e) for e in q["evidence"])), None)
            q[mode] = rank; rr.append(1 / rank if rank else 0); types.setdefault(q["type"], []).append(rr[-1])
        ms = (time.time() - t) / len(qs) * 1000
        out[mode] = dict(mrr=sum(rr) / len(rr), hit1=sum(q[mode] == 1 for q in qs) / len(qs), hit3=sum((q[mode] or 99) <= 3 for q in qs) / len(qs), hit8=sum(q[mode] is not None for q in qs) / len(qs), ms=ms, by_type={a: sum(b) / len(b) for a, b in types.items()})
        o = out[mode]; print(f"{mode:14}{o['mrr']:6.2f}{o['hit1']:7.2f}{o['hit3']:7.2f}{o['hit8']:7.2f}{ms:6.0f}   " + "  ".join(f"{a} {b:.2f}" for a, b in o["by_type"].items()))
    print("\nranks (same order as the table) and router choice")
    for q in qs: print(q["id"], q["type"][:8].ljust(8), [q[m] for m in out], route(q["question"]).types, q["question"][:70])
    json.dump(out, open(ROOT / "results" / "tuning_retrieval.json", "w"), indent=1)
