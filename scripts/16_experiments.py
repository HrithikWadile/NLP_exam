"""Experiments that justify the final settings. Usage: python scripts/16_experiments.py depth | index | chunks | embedding | generator | all

Only tuning material is used here, never the test questions:
  - 24 tuning questions with known evidence (scripts/07),
  - 120 automatic questions: a random sentence of the documents with half of its words removed; the passage with that sentence must be found.
    These are easier for word search than real questions, so they are only used to compare settings WITHIN one method,
  - 12 questions with key words of the answer for the answer model (below, written by the AI assistant).
Nothing here writes to data/index.sqlite. Results: results/experiments.json
"""
import json, random, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from investigator import config, retrieval
from investigator.chunking import sentences
from investigator.config import DATA, ROOT
from investigator.retrieval import Retriever
from investigator.store import Store, embed

OUT, TMP = ROOT / "results" / "experiments.json", DATA / "experiments"
QS = json.loads((DATA / "eval" / "tuning_queries.json").read_text(encoding="utf-8"))
flat = lambda t: re.sub(r"\W+", " ", t).lower()


def save(name, value):
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d[name] = value; OUT.write_text(json.dumps(d, indent=1)); print("saved", name, flush=True)


def auto_questions(store, n=120, seed=5):
    rng, out = random.Random(seed), []
    rows = store.db.execute("SELECT c.text FROM chunks c JOIN docs d USING(doc_id) WHERE d.format!='xlsx' ORDER BY c.id").fetchall()
    while len(out) < n:
        s = [x for x in sentences(rng.choice(rows)["text"]) if 14 <= len(x.split()) <= 35 and len(re.findall(r"\d", x)) < 8]
        if not s: continue
        s = rng.choice(s); w = s.split(); keep = sorted(rng.sample(range(len(w)), len(w) // 2)); out.append((" ".join(w[i] for i in keep), flat(s)))
    return out


AUTO = auto_questions(Store())


def evaluate(r, mode, k):
    """MRR and hit@k on both question sets, and the time per question."""
    r.search("warm up", 3, mode); t = time.time(); a, b = [], []
    for q in QS:
        _, h = r.search(q["question"], k, mode)
        a.append(next((i for i, x in enumerate(h, 1) if any(x["doc_id"] == e["doc"] and re.search(e["pattern"], x["text"], re.I) for e in q["evidence"])), None))
    for q, s in AUTO:
        _, h = r.search(q, k, mode); b.append(next((i for i, x in enumerate(h, 1) if s in flat(x["text"])), None))
    m = lambda x: dict(mrr=round(float(np.mean([1 / i if i else 0 for i in x])), 3), hit=round(float(np.mean([i is not None for i in x])), 3))
    return dict(tuning=m(a), automatic=m(b), ms=round(1000 * (time.time() - t) / (len(QS) + len(AUTO))))


def depth():
    """How many passages should be retrieved?"""
    r, out = Retriever(), []
    for k in (1, 3, 5, 8, 12, 20):
        out.append(dict(k=k, words_to_read=k * config.CHUNK_WORDS, **{m: evaluate(r, m, k) for m in ("auto", "hybrid")})); print(out[-1], flush=True)
    save("retrieval_depth", out)


def index():
    """Exact search against approximate search (HNSW graph, in Chroma) on the same vectors."""
    import chromadb
    a = Store().arrays(); V, ids = a["vectors"], [str(i) for i in a["ids"]]; Q = embed([q["question"] for q in QS] + [q for q, _ in AUTO]); out = []
    def timed(f, n=3):
        t = time.perf_counter()
        for _ in range(n): res = f()
        return res, round(1000 * (time.perf_counter() - t) / n / len(Q), 3)
    exact, ms = timed(lambda: [np.argsort(-(V @ q), kind="stable")[:50] for q in Q]); out.append(dict(index="exact (numpy)", vectors=len(V), build_s=0, ms=ms, recall_at_8=1.0, recall_at_50=1.0))
    for M, ef in ((16, 10), (16, 50), (16, 100), (16, 200), (32, 100)):
        c = chromadb.EphemeralClient(); name = f"m{M}ef{ef}"; t = time.time()
        col = c.create_collection(name, configuration={"hnsw": {"space": "cosine", "max_neighbors": M, "ef_construction": 100, "ef_search": ef}})
        for i in range(0, len(V), 2000): col.add(ids=ids[i:i + 2000], embeddings=V[i:i + 2000])
        build = time.time() - t; pos = {d: i for i, d in enumerate(ids)}
        found8, ms8 = timed(lambda: [[pos[x] for x in col.query(query_embeddings=[q], n_results=8, include=[])["ids"][0]] for q in Q], 1)
        found, _ = timed(lambda: [[pos[x] for x in col.query(query_embeddings=[q], n_results=50, include=[])["ids"][0]] for q in Q], 1)
        rec = lambda F, k: round(float(np.mean([len(set(f[:k]) & set(e[:k])) / k for f, e in zip(F, exact)])), 4)
        out.append(dict(index=f"HNSW M={M} ef={ef}", vectors=len(V), build_s=round(build, 1), ms=ms8, recall_at_8=rec(found8, 8), recall_at_50=rec(found, 50))); c.delete_collection(name)
        print(out[-1], flush=True)
    print(out[0]); save("exact_vs_approximate", out)


def chunks():
    """Each chunk size gets its own index, built without entity and relation extraction. k is chosen so that the reader always gets about 1,280 words."""
    out = []
    for size, overlap, k in ((80, 1, 16), (160, 0, 8), (160, 1, 8), (320, 1, 4)):
        f = TMP / f"chunks_{size}_{overlap}.sqlite"; t = time.time(); s = Store(f); s.add_manifest(DATA / "manifest.csv", report=lambda *_: None, size=size, overlap=overlap, extract=False); built = time.time() - t
        r = Retriever(s); row = dict(words=size, overlap=overlap, k=k, chunks=len(s.arrays()["ids"]), build_s=round(built), mb=round(f.stat().st_size / 1e6, 1), **{m: evaluate(r, m, k) for m in ("bm25", "dense", "hybrid")}); out.append(row); print(row, flush=True); save("chunk_size", out)


def embedding():
    """MiniLM against a newer and larger model, same passages."""
    out, base = [], Store(); texts = [f"{r['title']}. {r['text']}" for r in base.db.execute("SELECT d.title, c.text FROM chunks c JOIN docs d USING(doc_id) ORDER BY c.id")]; keep = retrieval.embed
    for name, prefix in (("sentence-transformers/all-MiniLM-L6-v2", ""), ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ")):
        f = TMP / f"vectors_{name.split('/')[-1]}.npy"; s = Store(); a = s.arrays(); per = None
        if not f.exists():
            t = time.time(); v = embed(texts, name); per = round(1000 * (time.time() - t) / len(texts), 1); np.save(f, v); (TMP / (f.stem + ".txt")).write_text(str(per))
        per = float((TMP / (f.stem + ".txt")).read_text()); a["vectors"] = np.load(f)
        retrieval.embed = lambda q, name=name, prefix=prefix: embed([prefix + x for x in q], name)
        r = Retriever(s); out.append(dict(model=name, dimensions=int(a["vectors"].shape[1]), ms_per_passage=per, **{m: evaluate(r, m, config.TOP_K) for m in ("dense", "hybrid", "auto")})); print(out[-1], flush=True); save("embedding_model", out)
    retrieval.embed = keep


GEN = [("Why did UK greenhouse gas emissions fall in 2023?", r"gas demand|reduction in gas|electricity"), ("Why did transport emissions fall in the first quarter of 2021?", r"restrict|stay at home|road transport|pandemic|COVID"), ("Which sector has had the highest emissions since 2016?", r"transport"),
       ("What is the main source of emissions in the residential sector?", r"natural gas|heating"), ("What does it mean that emissions are measured on a territorial basis?", r"within (the )?UK|borders"), ("Why can the emissions time series of different editions not be compared directly?", r"method|consistent|1990"),
       ("What does the ZEV mandate do?", r"electric|zero.emission|sales"), ("What is the new maximum load factor for Drax?", r"27"), ("What is the purpose of the Onshore Wind Industry Taskforce?", r"barrier"),
       ("Why were road transport emissions lower in 2023 although traffic increased?", r"diesel"), ("Which gases are called F gases?", r"hydrofluorocarbon|HFC|sulphur hexafluoride|perfluoro"), ("What is the largest sink of carbon dioxide in land use?", r"forest")]


def generator():
    """Size of the answer model and amount of text it gets. Every sentence is checked by the verifier."""
    import gc
    from investigator.generate import Writer
    from investigator.investigate import Investigator
    from investigator.verify import verify_claim
    I = Investigator(); hits = {}
    for q, rx in GEN: _, h = I.r.search(q, 8); hits[q] = I._rank(q, h)[:6]
    out = []
    for name, sizes in (("HuggingFaceTB/SmolLM2-135M-Instruct", (3,)), ("HuggingFaceTB/SmolLM2-360M-Instruct", (3,)), ("Qwen/Qwen2.5-0.5B-Instruct", (1, 3, 6))):
        w = Writer(name)
        for n in sizes:
            w.passages = n; rows = []
            for q, rx in GEN:
                t = time.time(); s = w(q, hits[q]); sec = time.time() - t; ok = [verify_claim(x, hits[q][:n])["verdict"] == "supported" for x in s]
                rows.append(dict(question=q, answer=w.last["text"], seconds=round(sec, 1), tokens_in=w.last["tokens_in"], tokens_out=w.last["tokens_out"], key_word=bool(re.search(rx, " ".join(s), re.I)), sentences=len(s), supported=sum(ok), key_word_after_check=bool(re.search(rx, " ".join(x for x, o in zip(s, ok) if o), re.I)), key_word_in_passages=any(re.search(rx, h["text"], re.I) for h in hits[q][:n])))
            S = sum(r["sentences"] for r in rows)
            out.append(dict(model=name, parameters=sum(p.numel() for p in w.model.parameters()), passages=n, tokens_in=round(np.mean([r["tokens_in"] for r in rows])), seconds=round(float(np.mean([r["seconds"] for r in rows])), 1), key_word=round(float(np.mean([r["key_word"] for r in rows])), 3), sentences=S,
                            sentences_supported=round(sum(r["supported"] for r in rows) / max(1, S), 3), key_word_after_check=round(float(np.mean([r["key_word_after_check"] for r in rows])), 3), key_word_in_passages=round(float(np.mean([r["key_word_in_passages"] for r in rows])), 3), answers=rows))
            print({k: v for k, v in out[-1].items() if k != "answers"}, flush=True); save("answer_model", out)
        del w; gc.collect()


if __name__ == "__main__":
    for name in (["depth", "index", "generator", "embedding", "chunks"] if sys.argv[1] == "all" else sys.argv[1:]):
        t = time.time(); print("##", name, time.strftime("%H:%M"), flush=True); globals()[name](); print(name, "took", round(time.time() - t), "s", flush=True)
