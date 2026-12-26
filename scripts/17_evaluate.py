"""Final evaluation on the human-checked test questions. Usage: python scripts/17_evaluate.py retrieval | answers | language_model | all

It refuses to run until at least 50 questions are marked 'yes' in data/eval/test_questions.csv. Questions marked 'no' are left out.

An answer counts as correct if (1) every required fact (patterns in 'must') stands in the supported facts or inferences, and
(2) for conflict questions the difference is explained in the right way. Unanswerable questions are correct if the system refuses.
All answers are written to results/test_answers.csv, so that a human can check this automatic scoring.
"""
import csv, json, re, sys, time
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import f1_score
from investigator.config import DATA, ROOT, TOP_K
from investigator.investigate import Investigator, to_text

OUT = ROOT / "results" / "test_results.json"
checked = {r["id"]: r["answer_ok (yes/no)"].strip().lower() for r in csv.DictReader(open(DATA / "eval" / "test_questions.csv", encoding="utf-8-sig"))}
if sum(v.startswith("y") for v in checked.values()) < 50: sys.exit(f"Only {sum(v.startswith('y') for v in checked.values())} questions are marked 'yes'. At least 50 are needed; nothing was run.")
QS = [q for q in json.loads((DATA / "eval" / "test_questions.json").read_text(encoding="utf-8")) if checked[q["id"]].startswith("y")]
ANS = [q for q in QS if q["answerable"]]
I = Investigator(); I.ask("What were UK emissions in 2016?"); I.ask("Why do people use heat pumps?")      # load all models before the clock starts


def save(name, value):
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d[name] = value; OUT.write_text(json.dumps(d, indent=1, ensure_ascii=False)); print("saved", name, flush=True)


ok = lambda chunk, e: chunk["doc_id"] in e["doc"].split("|") and re.search(e["pattern"], chunk["text"])


def interval(x, n=5000):
    """95% bootstrap interval of a mean: how much could it change with other questions of the same kind?"""
    x, rng = np.array(x, float), np.random.default_rng(0); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])]


def retrieval():
    """One search with the original question, for every search method."""
    out = {}
    for mode in ("bm25", "dense", "hybrid", "auto"):
        rows, t = [], time.time()
        for q in ANS:
            _, h = I.r.search(q["question"], TOP_K, mode); first = [next((i for i, x in enumerate(h, 1) if ok(x, e)), None) for e in q["evidence"]]
            gain = sum(1 / np.log2(1 + i) for i, x in enumerate(h, 1) if any(ok(x, e) for e in q["evidence"])); n_good = sum(any(ok(x, e) for e in q["evidence"]) for x in h)
            rows.append(dict(type=q["type"], mrr=max([1 / f for f in first if f], default=0), hit=any(first), recall=np.mean([f is not None for f in first]), all=all(first), precision=n_good / TOP_K, ndcg=gain / sum(1 / np.log2(1 + i) for i in range(1, max(1, n_good) + 1)) if n_good else 0))
        m = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in ("mrr", "hit", "recall", "all", "precision", "ndcg")}; by = defaultdict(list); [by[r["type"]].append(r["recall"]) for r in rows]
        out[mode] = dict(**m, mrr_interval=interval([r["mrr"] for r in rows]), recall_interval=interval([r["recall"] for r in rows]), recall_by_type={k: [round(float(np.mean(v)), 3), len(v)] for k, v in by.items()}, ms=round(1000 * (time.time() - t) / len(ANS)), per_question=[round(float(r["recall"]), 2) for r in rows])
        print(mode, {k: v for k, v in out[mode].items() if k != "per_question"}, flush=True)
    save("retrieval", out)


def judge(q, res):
    text = " ".join([x["claim"] for x in res["supported"]] + [x["text"] for x in res["inferences"]]); verdicts = {x["verdict"] for x in res["conflicts"]}
    if not q["answerable"]: return dict(correct=res["decision"] == "abstain", facts=None, verdict=None, evidence=None)
    facts = [bool(re.search(p, text)) for p in q["must"]]; want = set(q["verdict"].split("+")) if q["verdict"] else set()
    right = not want or (want <= verdicts and ("genuine" in want or "genuine" not in verdicts))
    cited = [I.store.chunk(s["chunk_id"]) for x in res["supported"] + res["conflicts"] for s in x["sources"] if s.get("chunk_id")]; seen = [h for s in res["steps"] for h in s["hits"]]
    return dict(correct=all(facts) and right and res["decision"] != "abstain", facts=float(np.mean(facts)), verdict=right if want else None, evidence=float(np.mean([any(ok(c, e) for c in cited) for e in q["evidence"]])), retrieved=float(np.mean([any(ok(c, e) for c in seen) for e in q["evidence"]])))


SYSTEMS = {"full system": {}, "without splitting the question": dict(decompose=False), "without searching again": dict(again=False), "word search only": dict(mode="bm25"), "meaning search only": dict(mode="dense"), "hybrid, no router": dict(mode="hybrid"),
           "basic RAG (one hybrid search, quote best sentences)": dict(mode="hybrid", decompose=False, again=False, force_intent="explain")}


def run(name, kw):
    rows, table = [], []
    for q in QS:
        res = I.ask(q["question"], **kw); j = judge(q, res); rows.append(dict(id=q["id"], intent=q["intent"], type=q["type"], got_intent=res["intent"], decision=res["decision"], seconds=res["seconds"], claims=len(res["supported"]), rejected=len(res["rejected"]), again=res["searched_again"], multi=len(q["evidence"]) > 1, **j)); table.append((q, res, j))
    A = [r for r in rows if r["evidence"] is not None]; N = [r for r in rows if r["evidence"] is None]; by = defaultdict(list); [by[r["intent"] if r in A else "not in the documents"].append(r["correct"]) for r in rows]; mean = lambda k, R: round(float(np.mean([r[k] for r in R])), 3) if R else None
    out = dict(questions=len(rows), correct=mean("correct", rows), correct_interval=interval([r["correct"] for r in rows]), correct_answerable=mean("correct", A), correctly_refused=mean("correct", N), wrongly_refused=round(float(np.mean([r["decision"] == "abstain" for r in A])), 3),
               required_facts_found=mean("facts", A), evidence_retrieved=mean("retrieved", A), evidence_cited=mean("evidence", A), several_passages=mean("correct", [r for r in A if r["multi"]]), one_passage=mean("correct", [r for r in A if not r["multi"]]),
               verdict_right=mean("verdict", [r for r in A if r["verdict"] is not None]), by_kind={k: [round(float(np.mean(v)), 3), len(v)] for k, v in by.items()}, median_seconds=round(float(np.median([r["seconds"] for r in rows])), 2), p95_seconds=round(float(np.percentile([r["seconds"] for r in rows], 95)), 2), rows=rows)
    print(name, {k: v for k, v in out.items() if k != "rows"}, flush=True); return out, table


def answers():
    out = {}
    for name, kw in SYSTEMS.items():
        out[name], table = run(name, kw); save("answers", out)
        if name != "full system": continue
        with open(ROOT / "results" / "test_answers.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["id", "question", "reference_answer", "system_answer", "automatic_score", "human_score (yes/no)", "comment"])
            for q, res, j in table: w.writerow([q["id"], q["question"], q["reference"], to_text(res), "correct" if j["correct"] else "wrong", "", ""])
        r = out[name]["rows"]; gold, got = [x["intent"] for x in r if x["evidence"] is not None], [x["got_intent"] for x in r if x["evidence"] is not None]
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        from investigator import intent
        base = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), intent.new_model()).fit(intent.X, intent.Y).predict([q["question"] for q in ANS])
        out_i = {n: dict(accuracy=round(float(np.mean([a == b for a, b in zip(gold, p)])), 3), macro_f1=round(f1_score(gold, p, average="macro"), 3)) for n, p in (("MiniLM + cues", got), ("TF-IDF baseline", list(base)))}; print(out_i); save("intent", out_i)
        # does the answer really depend on several passages? Is there ONE passage in the whole index that contains all required facts?
        texts = [r[0] for r in I.store.db.execute("SELECT text FROM chunks")]; single = {q["id"]: any(all(re.search(p, t) for p in q["must"]) for t in texts) for q in ANS if len(q["must"]) > 1}
        save("one_passage_is_enough", dict(questions=len(single), one_passage_enough=sum(single.values()), not_enough=sum(not v for v in single.values()), correct_when_not_enough=round(float(np.mean([x["correct"] for x in r if x["id"] in single and not single[x["id"]]])), 3), per_question=single))


def language_model():
    """Baseline: usual RAG. One hybrid search, the language model writes the answer, nothing is checked. And: the same text after our verifier."""
    from investigator.generate import Writer
    from investigator.verify import verify_claim
    w, rows = Writer(), []
    for q in QS:
        t = time.time(); _, h = I.r.search(q["question"], 3, "hybrid"); s = w(q["question"], h); sec = time.time() - t; good = [x for x in s if verify_claim(x, h)["verdict"] == "supported"]
        full = lambda S: bool(S) and all(re.search(p, " ".join(S)) for p in q["must"]) if q["answerable"] else not S
        rows.append(dict(id=q["id"], intent=q["intent"], answerable=q["answerable"], answer=w.last["text"], sentences=len(s), supported=len(good), correct=bool(full(s)), correct_after_check=bool(full(good)), seconds=round(sec, 1))); print(rows[-1], flush=True)
    A, N = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]; m = lambda k, R: round(float(np.mean([r[k] for r in R])), 3)
    save("language_model_rag", dict(correct=m("correct", rows), correct_answerable=m("correct", A), correctly_refused=m("correct", N), correctly_refused_after_check=m("correct_after_check", N), sentences_backed_by_source=round(sum(r["supported"] for r in rows) / max(1, sum(r["sentences"] for r in rows)), 3), median_seconds=float(np.median([r["seconds"] for r in rows])), note="verdict of conflict questions is not scored here, only the required facts", rows=rows))


if __name__ == "__main__":
    for name in (["retrieval", "answers", "language_model"] if sys.argv[1] == "all" else sys.argv[1:]): globals()[name]()
