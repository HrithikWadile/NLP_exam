"""Fast checks of the parts written from scratch. Run: python tests/test_core.py"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from investigator import config
from investigator.duplicates import estimated_jaccard, exact_jaccard, signature
from investigator.extract import number_facts
from investigator.retrieval import Retriever, route
from investigator.store import Store
from investigator.textutil import tokens

tmp = Path(tempfile.mkdtemp())
RAW = config.RAW
A, B, C = RAW / "provisional_2022.pdf", RAW / "final_2022.pdf", RAW / "carbon_footprint.html"


def build(name, files):
    s = Store(tmp / name)
    for f in files: s.add_document(f)
    return s


def test_bm25_equals_hand_calculation():
    """Same formula computed the slow and obvious way, chunk by chunk."""
    r = Retriever(one); q = "provisional carbon dioxide emissions in 2022"
    docs = [tokens(c["title"] + " " + c["text"]) for c in one.db.execute("SELECT c.text, d.title FROM chunks c JOIN docs d USING(doc_id) ORDER BY c.id")]
    N, avg, slow = len(docs), np.mean([len(d) for d in docs]), np.zeros(len(docs))
    for t in set(tokens(q)):
        df = sum(t in d for d in docs); idf = np.log(1 + (N - df + .5) / (df + .5))
        for i, d in enumerate(docs): slow[i] += idf * d.count(t) * 2.5 / (d.count(t) + 1.5 * (.25 + .75 * len(d) / avg))
    for cid, v in r.bm25(q).items(): assert abs(slow[cid - 1] - v) < 1e-3, (cid, v, slow[cid - 1])


def test_bm25_order_close_to_library():
    from rank_bm25 import BM25Plus
    r = Retriever(one); q = "provisional carbon dioxide emissions in 2022"
    docs = [tokens(c["title"] + " " + c["text"]) for c in one.db.execute("SELECT c.text, d.title FROM chunks c JOIN docs d USING(doc_id) ORDER BY c.id")]
    lib = {i + 1 for i in np.argsort(-BM25Plus(docs, k1=1.5, b=.75, delta=0).get_scores(list(set(tokens(q)))))[:10]}
    assert len(lib & set(list(r.bm25(q))[:10])) >= 8


def test_incremental_equals_full_build():
    two = build("inc.sqlite", [A, B]); before = two.db.execute("SELECT COUNT(*), SUM(id) FROM chunks").fetchone()[:]
    two.add_document(C)
    assert two.db.execute("SELECT COUNT(*), SUM(id) FROM chunks WHERE doc_id NOT LIKE '%carbon%'").fetchone()[:] == before
    for q in ("consumption footprint 2023", "net emissions in 2022"):
        x, y = Retriever(two).bm25(q), Retriever(one).bm25(q)
        assert x.keys() == y.keys() and all(abs(x[k] - y[k]) < 1e-9 for k in x)


def test_exact_duplicate_is_refused():
    n = one.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    assert one.add_document(A)["status"] == "exact duplicate" and n == one.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


def test_minhash():
    a = " ".join(f"word{i}" for i in range(1000)); b = " ".join(f"word{i}" for i in range(300, 1300))
    assert abs(estimated_jaccard(signature(a), signature(b)) - exact_jaccard(a, b)) < 0.13          # 3 standard errors


def test_number_facts():
    f = number_facts("In 2021, UK greenhouse gas emissions were 426.5 million tonnes carbon dioxide equivalent. Emissions fell by 7.7 MtCO2e in 2021.", "final_statistics")
    assert [(x["year"], x["value"], x["metric"], x["scope"]) for x in f] == [(2021, 426.5, "total", "territorial")]
    assert number_facts("This was lower than the 2018 figure of 351.9 Mt.", "final_statistics") == []         # gas unknown: not guessed


def test_router():
    for q, t in (("What does R2022-244 say?", ["exact"]), ("Which report mentions 406.2?", ["exact"]), ("Why are heat pumps slow to spread?", ["semantic"]),
                 ("UK emissions in 2021", ["temporal"]), ("Who is responsible for R2023-037?", ["exact", "relationship"])):
        assert route(q).types == t, (q, route(q).types)


if __name__ == "__main__":
    one = build("one.sqlite", [A, B, C]); bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try: f(); print("ok    ", name)
            except Exception as e: bad += 1; print("FAILED", name, type(e).__name__, str(e)[:300])
    sys.exit(bad)
