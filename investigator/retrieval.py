"""Six retrievers, a router that picks them from the question, and rank fusion.

BM25 (written from scratch). For a question Q and a chunk D:

    score(D, Q) = sum over terms t in Q of   idf(t) * tf(t, D) * (k1 + 1) / ( tf(t, D) + k1 * (1 - b + b * |D| / avgdl) )
    idf(t)      = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )

  tf(t, D)  how often t is in D. The fraction grows with tf but never above k1 + 1 (saturation): the tenth
            repetition of a word adds almost nothing.
  idf(t)    rare words count more. N = number of chunks, df = chunks that contain t. The '1 +' keeps it positive.
  |D|/avgdl length correction: a long chunk contains more words by chance, so it is divided by more. b = 0 switches it off.

Dense: cosine similarity of MiniLM sentence vectors (they have length 1, so cosine = dot product).
Exact: the chunk must literally contain the ID, number or quoted phrase of the question.
Temporal: BM25, but only in chunks whose document or text belongs to the period of the question.
Relation: searches the extracted triples (subject, relation, object) instead of the text.
Fact: looks up the extracted number facts (entity, metric, gas, year, scope) when a quantity is asked.
Fusion: RRF(D) = sum over the chosen retrievers of w / (60 + rank). Only ranks are used, because a BM25
score of 18 and a cosine of 0.6 are not on the same scale. w = config.STRUCTURED_WEIGHT for the retrievers that
check a condition (exact, relation, fact), 1 for all others. Word search and dense search always take part.
Rerank (optional): a cross-encoder transformer reads question and chunk TOGETHER and reorders the best chunks.
It is more exact than the dense search, which must turn each text into one vector without seeing the other,
but too slow for all chunks.
"""
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import config
from .extract import SECTORS
from .readers import REC_ID
from .store import Store, embed
from .textutil import tokens


@lru_cache(maxsize=2)
def cross_encoder(name):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name, device="cpu", max_length=384)


YEAR = re.compile(r"\b(?:1[89]\d\d|20\d\d)\b")          # also years without data: 1965 must be noticed, so that the question can be refused
_KIND = {"provisional_statistics": r"\bprovisional", "final_statistics": r"\bfinal\b(?! energy)", "ccc_progress_report": r"\bprogress report|report to parliament|\b(?:CCC|committee)\b.{0,25}\breport",
         "government_response": r"\b(?:government|official)(?:'s)? (?:response|reply|answer)|\brepl(?:y|ied)\b|\brespon(?:d|se)\b", "ccc_scorecard": r"\bscor(?:e|ed|ecard|ing)\b",
         "data_tables": r"\b(?:data )?tables?\b|spreadsheet", "methodology": r"\bmethodolog|\bhow (?:is|are|was|were) .{0,60}(?:calculated|estimated|compiled)", "consumption_statistics": r"\bfootprint|consumption"}
_REL = {"SCORED": r"\bscor(?:e|ed|ing)\b|\brated?\b|\bprogress on R20", "RECOMMENDS": r"\brecommend", "RESPONSIBLE_FOR": r"\bresponsib|\bin charge\b|\bwhich department\b|\baccountable\b",
        "REPLIES_TO": r"\brepl(?:y|ied|ies)\b|\brespon(?:d|ded|se)\b", "REJECTS": r"\breject|\bdisagree|\brefus|\bnot (?:accept|agree)", "PUBLISHED": r"\bwho published|\bpublish(?:ed|es)? by\b",
        "ANNOUNCED": r"\bannounce", "INTRODUCED": r"\bwho introduced|\bintroduced by\b", "COMMITTED_TO": r"\bcommit(?:ted)? to\b", "CONSULTED_ON": r"\bconsult", "FUNDS": r"\bwho fund|\bfunded by\b", "DELAYED": r"\bdelay"}
_TEMPORAL = re.compile(r"\b(latest|newest|most recent|currently|changed?|trend|since|before|after|until|between|earlier|later|over time|revised|revision|previous|as of|history|first|last year)\b", re.I)
_LATEST = re.compile(r"\b(latest|newest|most recent|currently|current)\b", re.I)

_DOCWORD = r"(?:progress|provisional|final|release|report|statistics|publication|scorecard|scores?|response|reply|edition|data tables?)"
_RELEASE = re.compile(rf"\b(20\d\d)(?:'s)? {_DOCWORD}|\b(?:published|released|issued) (?:in )?(20\d\d)|\b{_DOCWORD} (?:of|from|published in) (20\d\d)", re.I)
_MONTHS = "january february march april may june july august september october november december".split()
# 'published in (February) 2022', 'the statistics of February 2022', 'the February 2022 release': the day of publication, not the year of the numbers
_DATES = [re.compile(x, re.I) for x in (rf"\b(?:published|released|issued) (?:in |on )?(?:\d{{1,2}} )?(?:({'|'.join(_MONTHS)}) )?(20\d\d)\b", rf"\b{_DOCWORD} (?:of|from) (?:\d{{1,2}} )?({'|'.join(_MONTHS)}) (20\d\d)\b",
                                        rf"\b({'|'.join(_MONTHS)}) (20\d\d)(?:'s)? (?:(?:final|provisional|official|progress) )?{_DOCWORD}")]
_QUANTITY = re.compile(r"\b(emi(?:t|ts|tted|ssions?)|footprint|MtCO2e?|million tonnes|total)\b", re.I)


@dataclass
class Plan:
    """What the router decided, kept so that the app can show it."""
    types: list
    retrievers: list
    reasons: list
    ids: list = field(default_factory=list)
    phrases: list = field(default_factory=list)
    years: list = field(default_factory=list)
    kinds: list = field(default_factory=list)
    relations: list = field(default_factory=list)
    latest: bool = False
    release_years: list = field(default_factory=list)       # 'the 2024 progress report': year of the document
    data_years: list = field(default_factory=list)          # 'emissions in 2023': year the number is about
    dates: list = field(default_factory=list)               # publication: 'of February 2022' -> '2022-02', 'published in 2022' -> '2022'


def route(query):
    """Reads visible features of the question. A question can have more than one type."""
    ids = [f"R{a}-{b}" for a, b in REC_ID.findall(query)]
    bare = REC_ID.sub(" ", query)
    phrases = [p for g in re.findall(r"\"([^\"]{3,80})\"|“([^”]{3,80})”", query) for p in g if p] + re.findall(r"(?<![\d.])\d+\.\d+(?![\d.])", bare)
    years = sorted({int(y) for y in YEAR.findall(bare)})
    dates = sorted({f"{y}-{_MONTHS.index(m.lower()) + 1:02}" if m else y for rx in _DATES for m, y in rx.findall(bare)})
    release = sorted({int(y) for g in _RELEASE.findall(bare) for y in g if y} | {int(d[:4]) for d in dates})
    data_years = [y for y in years if y not in release] or years
    kinds = [k for k, rx in _KIND.items() if re.search(rx, query, re.I)]
    rels = [r for r, rx in _REL.items() if re.search(rx, query, re.I)]
    latest = bool(_LATEST.search(query))
    types, use, why = [], [], []
    if ids or phrases:
        types.append("exact"); use += ["exact", "bm25"]; why.append(f"contains the exact term(s) {', '.join(ids + phrases)}")
    if years or _TEMPORAL.search(bare):
        types.append("temporal"); use += ["bm25", "dense"] + (["temporal"] if years or latest else []) + (["fact"] if (years or latest) and _QUANTITY.search(bare) else [])
        why.append("mentions " + (", ".join(map(str, years)) if years else f"the time word '{_TEMPORAL.search(bare).group(0)}'"))
    if rels:
        types.append("relationship"); use += ["relation", "bm25"]; why.append("asks about the relation " + ", ".join(rels))
    if not types:
        types.append("semantic"); use += ["bm25", "dense"]; why.append("no ID, number, year or relation word: meaning search plus keywords")
    use += ["bm25", "dense"]          # always on: one word such as 'recommend' must not switch the meaning search off (experiment: 8% of such passages were found before)
    return Plan(types, list(dict.fromkeys(use)), why, ids, phrases, years, kinds, rels, latest, release, data_years, dates)


class Retriever:
    MODES = ("auto", "bm25", "dense", "hybrid", "exact", "temporal", "relation", "fact")

    def __init__(self, store=None):
        self.store = store or Store()

    # ------------------------------------------------------------ single retrievers: each returns {chunk id: score}
    def bm25(self, query, k1=None, b=None, allowed=None):
        k1, b = config.BM25_K1 if k1 is None else k1, config.BM25_B if b is None else b
        a = self.store.arrays(); N = len(a["ids"])
        if not N: return {}
        score, norm = np.zeros(N, np.float64), k1 * (1 - b + b * a["length"] / a["length"].mean())
        for term in set(tokens(query)):
            rows = self.store.db.execute("SELECT chunk_id, tf FROM postings WHERE term=?", (term,)).fetchall()
            if not rows: continue
            pos = np.searchsorted(a["ids"], [r[0] for r in rows]); tf = np.array([r[1] for r in rows], np.float64)
            idf = np.log(1 + (N - len(rows) + 0.5) / (len(rows) + 0.5))
            score[pos] += idf * tf * (k1 + 1) / (tf + norm[pos])
        return self._top(score, allowed, positive=True)

    def dense(self, query, allowed=None):
        a = self.store.arrays()
        return self._top(a["vectors"] @ embed([query])[0], allowed) if len(a["ids"]) else {}

    def exact(self, query, plan):
        ids = None
        for needle in plan.ids + plan.phrases:
            rx = re.compile(r"(?<![\d.])" + re.escape(needle) + r"(?!\d|\.\d)", re.I)
            found = {r[0] for r in self.store.db.execute("SELECT id, text FROM chunks WHERE rec_id=? OR text LIKE ?", (needle, f"%{needle}%")) if needle in plan.ids or rx.search(r[1])}
            ids = found if ids is None else (ids & found or ids | found)      # all needles if possible, otherwise any
        if not ids: return {}
        s = self.bm25(query, allowed=np.isin(self.store.arrays()["ids"], list(ids)))
        # chunks that carry the ID only as a label (the rest of a long reply) come after those that score
        return {**s, **{i: 0.0 for i in sorted(ids)[:config.CANDIDATES] if i not in s}}

    def temporal(self, query, plan):
        a, docs = self.store.arrays(), self.store.docs()
        weight = {}
        for d, r in docs.items():
            w = 0.0
            if r["reference_year"] in plan.years: w = 1.0
            elif r["published"] and int(r["published"][:4]) in plan.years: w = 0.7
            if plan.latest and r["published"]:
                newest = max((x["published"] for x in docs.values() if x["family"] == r["family"] and x["published"]), default="")
                if r["published"] == newest: w += 0.7
            if w and r["family"] in plan.kinds: w += 0.7
            weight[d] = w
        w = np.array([weight[d] for d in a["doc"]])
        if plan.years:                                                # text of another release that names the year, e.g. a later revision
            q = " OR ".join("text LIKE ?" for _ in plan.years)
            named = {r[0] for r in self.store.db.execute(f"SELECT id FROM chunks WHERE {q}", [f"%{y}%" for y in plan.years])}
            w = np.maximum(w, np.where(np.isin(a["ids"], list(named)), 0.5, 0.0))
        base = np.zeros(len(w)); s = self.bm25(query, allowed=w > 0)
        for cid, v in s.items(): base[np.searchsorted(a["ids"], cid)] = v
        return self._top(base * w, None, positive=True)

    def relation(self, query, plan):
        """idf-weighted share of the question words that occur in the triple."""
        words = set(tokens(query)); N = max(1, len(self.store.arrays()["ids"])); out = {}
        idf = {w: np.log(1 + N / (1 + self.store.db.execute("SELECT COUNT(*) FROM postings WHERE term=?", (w,)).fetchone()[0])) for w in words}
        total = sum(idf.values()) or 1
        marks = ",".join("?" * len(plan.relations))
        sql, args = f"SELECT r.chunk_id, r.subject, r.relation, r.object, c.text FROM relations r JOIN chunks c ON c.id=r.chunk_id WHERE r.relation IN ({marks})", list(plan.relations)
        if plan.ids: sql += f" AND c.rec_id IN ({','.join('?' * len(plan.ids))})"; args += plan.ids
        for cid, s, r, o, text in self.store.db.execute(sql, args):
            # these triples only hold an ID as object; what the recommendation is about stands in the text
            if r in ("SCORED", "RESPONSIBLE_FOR", "REPLIES_TO"): o += " " + text
            v = sum(idf[w] for w in words & set(tokens(f"{s} {o}"))) / total
            if v > out.get(cid, 0.05): out[cid] = v
        return dict(sorted(out.items(), key=lambda x: -x[1])[:config.CANDIDATES])

    def fact(self, query, plan):
        """Scores every number fact by how many conditions of the question it meets."""
        q = query.lower(); docs = self.store.docs()
        sector = max((n for n, rx in SECTORS.items() if re.search(r"\b(?:" + rx + r")\b", q, re.I)), key=len, default="total")
        gas = "CO2" if re.search(r"carbon dioxide(?! equivalent)|\bco2\b", q) else "GHG"
        place = next((p for p in ("Scotland", "Wales", "Northern Ireland", "England") if p.lower() in q), "UK")
        scope = "consumption" if re.search(r"footprint|consumption", q) else "including aviation and shipping" if re.search(r"includ\w* [^.]*(aviation|shipping)", q) else None
        out = {}
        sql = "SELECT * FROM facts WHERE metric=?" + (f" AND year IN ({','.join('?' * len(plan.data_years))})" if plan.data_years else "")
        rows = [dict(r) for r in self.store.db.execute(sql, [sector, *plan.data_years])]
        if not plan.data_years and rows:                              # 'latest': the newest year for which this scope has a number
            rows = [f for f in rows if (f["scope"] == scope if scope else f["scope"] != "consumption")]
            newest = max((f["year"] for f in rows), default=0); rows = [f for f in rows if f["year"] == newest]
        for f in rows:
            d = docs[f["doc_id"]]
            if f["entity"] != place or (scope == "consumption") != (f["scope"] == "consumption"): continue
            v = 1 + (f["gas"] == gas) + (f["scope"] == scope) + 2 * (d["family"] in plan.kinds)
            v += 2 * bool(plan.release_years and (d["reference_year"] in plan.release_years or int((d["published"] or "0")[:4]) in plan.release_years))
            v += 0.5 * (d["reference_year"] == f["year"])
            if v > out.get(f["chunk_id"], (0,))[0]: out[f["chunk_id"]] = (v, d["published"] or "")
        best = sorted(out.items(), key=lambda x: (x[1][0], x[1][1]), reverse=True)[:config.CANDIDATES]
        return {cid: v for cid, (v, _) in best}

    def rerank(self, query, hits):
        s = cross_encoder(config.RERANK_MODEL).predict([(query, f"{h['title']}. {h['text']}") for h in hits], batch_size=16, show_progress_bar=False)
        for h, v in zip(hits, s): h["rerank"] = float(v)
        return sorted(hits, key=lambda h: -h["rerank"])

    def _top(self, score, allowed=None, positive=False):
        if allowed is not None: score = np.where(allowed, score, -np.inf)
        n = min(config.CANDIDATES, len(score))
        best = np.argpartition(-score, n - 1)[:n]; best = best[np.argsort(-score[best], kind="stable")]
        ids = self.store.arrays()["ids"]
        return {int(ids[i]): float(score[i]) for i in best if np.isfinite(score[i]) and (not positive or score[i] > 0)}

    # ------------------------------------------------------------ fusion
    def rankings(self, query, mode="auto"):
        plan = route(query)
        use = {"auto": plan.retrievers, "hybrid": ["bm25", "dense"]}.get(mode, [mode])
        run = {"bm25": lambda: self.bm25(query), "dense": lambda: self.dense(query), "exact": lambda: self.exact(query, plan),
               "temporal": lambda: self.temporal(query, plan), "relation": lambda: self.relation(query, plan) if plan.relations else {}, "fact": lambda: self.fact(query, plan)}
        return plan, {name: run[name]() for name in use}

    def search(self, query, k=None, mode="auto", collapse=True, rerank=False):
        """Returns (plan, hits). Every hit says which retriever found it and at which rank."""
        k = k or config.TOP_K
        want = max(k, config.RERANK_DEPTH) if rerank else k
        plan, lists = self.rankings(query, mode)
        fused, ranks = {}, {}
        weight = {n: config.STRUCTURED_WEIGHT for n in ("exact", "relation", "fact")}
        for name, scores in lists.items():
            for rank, (cid, v) in enumerate(scores.items(), 1):
                fused[cid] = fused.get(cid, 0) + weight.get(name, 1) / (config.RRF_K + rank); ranks.setdefault(cid, {})[name] = rank
        hits, seen = [], []
        for cid, s in sorted(fused.items(), key=lambda x: (-x[1], x[0])):
            c = self.store.chunk(cid)
            if collapse:
                w, n = set(tokens(c["text"])), sorted(re.findall(r"\d+(?:\.\d+)?", c["text"]))
                # The same passage in two files is shown once. If one NUMBER differs, both stay: that may be a contradiction.
                same = next((h for h, w2, n2 in seen if n == n2 and len(w & w2) >= 0.9 * len(w | w2)), None)
                if same: same["also_in"].append((c["doc_id"], c["locator"])); continue
            hit = {**c, "score": s, "ranks": ranks[cid], "also_in": []}
            hits.append(hit)
            if collapse: seen.append((hit, w, n))
            if len(hits) == want: break
        if rerank and hits: hits = self.rerank(query, hits)[:k]
        return plan, hits
