"""The investigation: question -> intent -> smaller questions -> evidence for each -> combine -> verify -> answer, search again, or abstain.

Why several steps: 'How much did emissions change between 2020 and 2023?' is answered by no single passage. Each year is looked up on its own,
and the change is calculated from both results. 'What did the CCC recommend and how did the government reply?' needs the result of step 1
(the recommendation ID) to be able to search for step 2.

The answer keeps five things apart: supported facts, conflicting evidence, inferences (our own calculations), missing information, uncertainty.
Every supported fact has a source, and was checked by investigator/verify.py against the text of that source.
"""
import re
import time
from itertools import combinations

import numpy as np

from . import config, intent
from .chunking import sentences
from .contradictions import STATISTICS, compare_numbers, compare_texts, facts_for, number_report, same_value
from .extract import SECTORS
from .retrieval import YEAR, Retriever, cross_encoder, route
from .store import embed
from .textutil import tokens
from .verify import numbers, verify_claim

RELEVANT = -2.5              # cross-encoder score from which a passage counts as an answer to the question (chosen on tuning questions, scripts/14)
MAX_STEPS = 6
_ORDER = {"genuine": 0, "unsure": 1, "revision": 2, "different_scope": 3}
IAS = "including aviation and shipping"
_PLACES = ("Northern Ireland", "Scotland", "Wales", "England")
_REC = re.compile(r"R20\d\d-\d{3}")
_NAME = re.compile(r"(?<![.?!]\s)(?<!^)\b[A-Z][a-z]{3,}(?:\s[A-Z][a-z]+)*\b")
_COMMON = {"committee", "climate", "change", "government", "report", "progress", "january", "february", "march", "april", "june", "july", "august", "september", "october", "november", "december", "parliament", "kingdom", "united"}


# ---------------------------------------------------------------- understanding the question
def slots(question):
    """The conditions a number must meet. None = the question does not say it."""
    q, plan = question, route(question)
    sector = max((n for n, rx in SECTORS.items() if re.search(r"\b(?:" + rx + r")\b", re.sub(r"(international )?aviation and shipping", "", q, flags=re.I), re.I)), key=len, default="total")
    inc, exc = re.search(r"(?:including|includ\w*|\bwith\b)[^.?]{0,30}(?:aviation|IAS)", q, re.I), re.search(r"(?:exclud\w*|\bwithout\b|territorial)", q, re.I)
    scope = "consumption" if re.search(r"footprint|consumption.based", q, re.I) else IAS if inc and not exc else "territorial" if exc and not inc else None
    return dict(metric=sector, gas="CO2" if re.search(r"carbon dioxide(?! equivalent)|\bco2\b", q, re.I) else "GHG", entity=next((p for p in _PLACES if p.lower() in q.lower()), "UK"), scope=scope,
                years=plan.data_years if not plan.release_years or set(plan.data_years) != set(plan.release_years) else [], kinds=[k for k in plan.kinds if k != "consumption_statistics"], release=plan.release_years, dates=plan.dates, latest=plan.latest or not plan.years)


def describe(s):
    return " ".join(str(x) for x in (s["entity"], s["metric"] if s["metric"] != "total" else "total", "carbon dioxide" if s["gas"] == "CO2" else "greenhouse gas", "carbon footprint" if s["scope"] == "consumption" else "emissions",
                                    f"in {s['year']}" if s.get("year") else "latest", f"({s['scope']})" if s["scope"] else "", " ".join(k.replace("_", " ") for k in s["kinds"]), f"{s['release'][0]} release" if s["release"] else "") if x)


def decompose_numbers(question):
    """One small question per year, per release type, per definition, per place and per sector that the question names."""
    s = slots(question); years = s["years"] or [None]
    if len(years) == 1 and years[0] and re.search(r"\bsince\b", question, re.I): years = [years[0], None]
    both = re.search(r"\b(with and without|including and excluding|excluding and including)\b|includ\w*.{0,60}\b(?:and|or|from|than|versus)\b.{0,40}exclud|exclud.{0,60}\b(?:and|or|from|than|versus)\b.{0,40}includ", question, re.I)
    if re.search(r"footprint|consumption.based", question, re.I) and re.search(r"territorial", question, re.I): scopes = ["consumption", "territorial"]
    else: scopes = ["territorial", IAS] if both else [s["scope"]]
    places = [p for p in (*_PLACES, "UK") if re.search(rf"\b{p}\b", question)] if len([p for p in _PLACES if p in question]) else [s["entity"]]
    named = [n for n, rx in SECTORS.items() if re.search(r"\b(?:" + rx + r")\b", question, re.I) and n not in ("aviation", "shipping", "international aviation", "international shipping")] if s["metric"] != "total" else []
    metrics = [n for n in named if not any(n != m and n in m for m in named)] or [s["metric"]]
    kinds = [[k] for k in s["kinds"]] if len(s["kinds"]) > 1 and len(years) == 1 else [s["kinds"]]
    out = [{**s, "year": y, "scope": sc, "entity": p, "metric": m, "kinds": k} for y in years for sc in scopes for p in places for m in metrics for k in kinds]
    return out[:MAX_STEPS]


def decompose_text(question):
    """'What is X and how does Y work?' -> two questions. The second one keeps the topic words of the first if it has only a pronoun."""
    parts = re.split(r",?\s+and\s+(?=(?:how|what|why|who|which|when|where|did|does|is|are|was|were)\b)|\?\s+(?=[A-Z])", question.strip().rstrip("?"))
    if len(parts) < 2: return [question]
    first = parts[0]
    return [first + "?"] + [(p[0].upper() + p[1:] + "?") if not re.search(r"\b(it|its|they|them|this|that|these|there)\b", p, re.I) and len(tokens(p)) > 2 else f"{p[0].upper() + p[1:]}? ({first})" for p in parts[1:]]


# ---------------------------------------------------------------- small helpers
def source(h):
    return dict(doc_id=h["doc_id"], title=h["title"], published=h["published"], locator=h["locator"], chunk_id=h.get("id") or h.get("chunk_id"), family=h["family"], source_page=h.get("source_page"))


def fact_sentence(f):
    what = "carbon footprint" if f["scope"] == "consumption" else f"{'carbon dioxide' if f['gas'] == 'CO2' else 'greenhouse gas'} emissions"
    part = "" if f["metric"] == "total" else f" from {f['metric']}"
    scope = {"consumption": "", "territorial": " (territorial, without international aviation and shipping)", IAS: " (including international aviation and shipping)"}.get(f["scope"], " (the source does not state the scope here)")
    return f"{f['entity']} {what}{part} in {f['year']}: {f['value']:g} Mt{'CO2' if f['gas'] == 'CO2' else 'CO2e'}{scope}."


class Investigator:
    def __init__(self, store=None):
        self.r = Retriever(store); self.store = self.r.store

    # ------------------------------------------------------------ numbers
    def _facts(self, s, hits):
        """Number facts inside the retrieved passages that meet every condition of the small question."""
        out = []
        for h in hits:
            for f in self.store.facts_of(h["id"]):
                f = {**f, "title": h["title"], "family": h["family"], "publisher": h["publisher"], "published": h["published"], "locator": h["locator"], "source_page": h["source_page"], "text": h["text"]}
                if any(f[k] != s[k] for k in ("entity", "metric", "gas")) or (s["year"] and f["year"] != s["year"]): continue
                if (s["scope"] == "consumption") != (f["scope"] == "consumption") or (s["scope"] and f["scope"] not in (s["scope"], "not stated")): continue
                if s["kinds"] and f["family"] not in s["kinds"] and not (f["family"] == "data_tables" and any(k.split("_")[0] in f["doc_id"] for k in s["kinds"])): continue
                if s["dates"] and not any((f["published"] or "").startswith(d) for d in s["dates"]): continue
                if s["release"] and not s["dates"] and not (int((f["published"] or "0")[:4]) in s["release"] or self.store.docs()[f["doc_id"]]["reference_year"] in s["release"]): continue
                out.append(f)
        if not s["year"] and out: newest = max(f["year"] for f in out); out = [f for f in out if f["year"] == newest]
        return out

    def _number_step(self, s, mode, k, again=True):
        q = describe(s); plan, hits = self.r.search(q, k, mode); found, tries = self._facts(s, hits), [f"{mode}, top {k}"]
        if not found and again:                                       # self-evaluation: nothing fits, so search wider and with the fact index
            _, more = self.r.search(q, 4 * k, "fact"); found = self._facts(s, more); tries.append(f"fact index, top {4 * k}")
            if found: hits = more
        if found and again and s["year"] and not s["kinds"] and not s["release"]:      # self-evaluation: is there a newer official release of the same number?
            scope = s["scope"] or ("territorial" if any(f["scope"] == "territorial" for f in found) else found[0]["scope"]); seen = {(f["chunk_id"], f["value"]) for f in found}
            for f in facts_for(self.store, s["entity"], s["metric"], s["year"], s["gas"]):
                if f["family"] in STATISTICS and f["scope"] == scope and (f["chunk_id"], f["value"]) not in seen: c = self.store.chunk(f["chunk_id"]); found.append({**f, "source_page": c["source_page"], "text": c["text"]})
            tries.append("newest official release")
        edition = self._edition(s)
        if edition: found = edition; tries.append("the edition that the question names")
        return dict(question=q, slots=s, plan=plan, hits=hits, facts=found, tries=tries)

    def _edition(self, s):
        """'The provisional figure for 2022' means the provisional release ABOUT 2022, not a later table that repeats the year.
        'The statistics of February 2022' means the release of that month. Looked up in all number facts, because a search may miss the edition."""
        kind = [k for k in s["kinds"] if k in STATISTICS[:2]]
        if not s["year"] or not (s["dates"] or len(kind) == 1 and not s["release"] and not s["latest"]): return []
        docs, out = self.store.docs(), []
        for f in facts_for(self.store, s["entity"], s["metric"], s["year"], s["gas"]):
            if (s["scope"] == "consumption") != (f["scope"] == "consumption") or (s["scope"] and f["scope"] not in (s["scope"], "not stated")) or s["kinds"] and f["family"] not in s["kinds"]: continue
            if s["dates"] and not any((f["published"] or "").startswith(d) for d in s["dates"]): continue
            if not s["dates"] and docs[f["doc_id"]]["reference_year"] != s["year"]: continue
            c = self.store.chunk(f["chunk_id"]); out.append({**f, "source_page": c["source_page"], "text": c["text"]})
        return out

    def _choose(self, steps):
        """One value per step. If one release answers all steps, use that one: it is calculated with one method."""
        rank = lambda f: (f["family"] in STATISTICS, f["scope"] != "not stated", f["published"] or "", f["decimals"])
        docs = [{f["doc_id"] for f in st["facts"]} for st in steps if st["facts"]]
        shared = set.intersection(*docs) if len(docs) == len(steps) > 1 else set()
        if shared:
            published = self.store.docs(); best = max(shared, key=lambda d: (published[d]["family"] in STATISTICS, published[d]["published"] or ""))
            return [max((f for f in st["facts"] if f["doc_id"] == best), key=rank) for st in steps]
        return [max(st["facts"], key=rank) if st["facts"] else None for st in steps]

    def _numbers(self, question, res, mode, k, decompose, again):
        parts = decompose_numbers(question)
        if not decompose: parts = parts[:1]
        steps = [self._number_step(s, mode, k, again) for s in parts]; chosen = self._choose(steps); done = []
        for st, f in zip(steps, chosen):
            res["steps"].append(dict(question=st["question"], tries=st["tries"], hits=st["hits"], found=bool(f)))
            if not f: res["missing"].append(f"No passage in the collection gives a value for: {st['question']}."); continue
            claim = fact_sentence(f)
            if any(x["claim"] == claim for x in res["supported"]): done.append(f); continue
            ok = self._check_number(f)
            (res["supported"] if ok["verdict"] == "supported" else res["rejected"]).append(dict(claim=claim, sources=[source(f)], quote=f["sentence"], check=ok))
            if ok["verdict"] == "supported": done.append(f)
            else: res["missing"].append(f"A value was found but not confirmed by the check: {st['question']}.")
        if len(done) >= 2: self._calculate(question, done, res)
        for f in {(f["entity"], f["metric"], f["year"], f["gas"]): f for f in done}.values(): self._number_conflicts(f, res, parts)
        return len(done), len(steps)

    def _check_number(self, f):
        """The value and the year must be in the text, and the NLI model must not say that the sentence refutes the claim. (Table rows cannot be read by NLI.)"""
        need, have = {f"{f['value']:g}", str(f["year"])}, numbers(f["sentence"]) | numbers(f["text"]); missing = sorted(need - have)
        row = f["family"] == "data_tables" or re.search(r"(?:\d{4}: ?-?[\d.]+[;.] ?){2}", f["sentence"])
        if missing: return dict(verdict="not_stated", reasons=["not in the passage: " + ", ".join(missing)])
        if row: return dict(verdict="supported", reasons=["value and year are in the table row"])
        what = "carbon footprint" if f["scope"] == "consumption" else "greenhouse gas emissions" if f["gas"] == "GHG" else "carbon dioxide emissions"
        v = verify_claim(f"In {f['year']}, {f['entity']} {what}{'' if f['metric'] == 'total' else ' from ' + f['metric']} were {f['value']:g} million tonnes.", [f["sentence"]])
        if v["refute"] >= 0.8 and v["refute"] > v["support"]: return dict(verdict="contradicted", reasons=v["reasons"])
        return dict(verdict="supported", reasons=["value and year are in the sentence"] + v["reasons"][-1:])

    def _calculate(self, question, facts, res):
        """Inferences: differences between supported values. Marked as our own calculation, never as a statement of a source."""
        for a, b in list(combinations(facts, 2))[:3]:
            if a["value"] == b["value"] and a["year"] == b["year"] and a["doc_id"] == b["doc_id"]: continue
            if a["year"] > b["year"]: a, b = b, a
            d = b["value"] - a["value"]; pct = 100 * d / a["value"]; name = lambda f: " ".join(x for x in (f["entity"] if a["entity"] != b["entity"] else "", f["metric"] if a["metric"] != b["metric"] else "", str(f["year"]) if a["year"] != b["year"] else "",
                f["scope"] if a["scope"] != b["scope"] else "", f"'{f['title']}'" if a["year"] == b["year"] and a["scope"] == b["scope"] and a["metric"] == b["metric"] and a["entity"] == b["entity"] else "") if x)
            res["inferences"].append(dict(text=f"From {name(a)} to {name(b)}: {a['value']:g} -> {b['value']:g} Mt, a difference of {d:+.1f} Mt ({pct:+.1f}%).", difference=round(d, 1), percent=round(pct, 1), uses=[source(a), source(b)],
                                           passages=len({a["chunk_id"], b["chunk_id"]})))
            if a["doc_id"] != b["doc_id"] and a["year"] != b["year"]: res["uncertainty"].append("The two values come from different releases. Each release recalculates the whole series, so part of the difference may be a change of method.")
            if a["gas"] != b["gas"]: res["uncertainty"].append("The two values are for different gases (CO2 only against all greenhouse gases).")

    def _number_conflicts(self, f, res, parts, limit=6):
        """Looks through ALL facts of the index for the same question, not only the retrieved ones."""
        groups, pairs = number_report(self.store, f["entity"], f["metric"], f["year"], f["gas"]); shown = 0
        mine = [p for p in pairs if any(x["scope"] == f["scope"] and same_value(x, f) and x["doc_id"] == f["doc_id"] or x["sources"] and any(y["chunk_id"] == f["chunk_id"] and y["value"] == f["value"] for y in x["sources"]) for x in (p["a"], p["b"]))]
        seen = set()
        for p in sorted(mine, key=lambda p: _ORDER.get(p["verdict"], 9)):
            o = p["b"] if same_value(p["a"], f) and p["a"]["scope"] == f["scope"] else p["a"]; key = (o["value"], o["scope"], p["verdict"])
            if key in seen or shown == limit: continue
            seen.add(key); shown += 1
            res["conflicts"].append(dict(verdict=p["verdict"], why=p["why"], a=fact_sentence(f), b=fact_sentence(o), sources=[source(f), source(o)]))
        if any(p["verdict"] == "unsure" for p in mine): res["uncertainty"].append("At least one other value could not be compared safely; see the conflicting evidence.")
        if f["metric"] not in ("total",) and any(p["verdict"] == "revision" for p in mine): res["uncertainty"].append("The statistics changed their sector definitions over the years, so a difference between releases may be a new definition and not only a revision.")
        if f["family"] == "provisional_statistics": res["uncertainty"].append(f"The value for {f['year']} is provisional and may be revised.")
        if f["scope"] == "not stated": res["uncertainty"].append("The source does not say whether aviation and shipping are included.")

    # ------------------------------------------------------------ text
    def _rank(self, question, hits):
        if not hits: return []
        s = cross_encoder(config.RERANK_MODEL).predict([(question, h["text"]) for h in hits], batch_size=16, show_progress_bar=False)
        return sorted(({**h, "relevance": float(v)} for h, v in zip(hits, s)), key=lambda h: -h["relevance"])

    def _absent(self, question, passages):
        """Names and years of the question that none of the passages mentions. 'Emissions of Germany' must not be answered with UK text."""
        text = " ".join(h["text"] + " " + h["title"] for h in passages).lower(); stems = set(tokens(text))
        years = [y for y in dict.fromkeys(YEAR.findall(_REC.sub(' ', question))) if y not in text] if passages else []      # 'Why did emissions fall in 1972?' must not be answered with other years
        names = [n for n in _NAME.findall(question) if n.lower() not in _COMMON and not all(w in _COMMON for w in n.lower().split())]
        return [n for n in dict.fromkeys(names) if n.lower() not in text and not set(tokens(n)) <= stems] + [i for i in _REC.findall(question) if i.lower() not in text and not any(h.get("rec_id") == i for h in passages)] + years

    def _text_step(self, question, mode, k, again=True, only=None):
        """only: list of document families, e.g. only the replies of the government."""
        def find(m, n):
            _, h = self.r.search(question, n if not only else 6 * n, m)
            h = [x for x in h if not only or x["family"] in only][:n]; return self._rank(question, h)
        hits, tries = find(mode, k), [f"{mode}, top {k}"]
        weak = lambda h: not h or h[0]["relevance"] < RELEVANT or self._absent(question, h[:4])
        if weak(hits) and again:                                      # self-evaluation: the best passage does not answer it, so look deeper and with both basic methods
            more = find("hybrid", 3 * k); tries.append(f"hybrid, top {3 * k}")
            if more and (not hits or more[0]["relevance"] > hits[0]["relevance"]): hits = more
        absent = self._absent(question, hits[:4])
        return dict(question=question, hits=hits, tries=tries, absent=absent, found=bool(hits) and hits[0]["relevance"] >= RELEVANT and not absent)

    def _best_sentences(self, question, hits, n=3):
        """The sentences that answer the question best, from passages that are relevant themselves."""
        years = set(re.findall(r"\b(?:19|20)\d\d\b(?!-)", question)); right = lambda s: not years or not (y := set(re.findall(r"\b(?:19|20)\d\d\b(?!-)", s))) or y & years
        cand = [(s, h) for h in hits[:5] if h["relevance"] >= RELEVANT for s in sentences(h["text"]) if 6 <= len(s.split()) <= 70 and not s.endswith("?") and right(s)]
        if not cand: return []
        score = cross_encoder(config.RERANK_MODEL).predict([(question, s) for s, _ in cand], batch_size=32, show_progress_bar=False) + 0.5 * np.array([h["relevance"] for _, h in cand]); out = []      # a good sentence in a good passage
        for i in np.argsort(-score):
            s, h = cand[i]; w = set(tokens(s))
            if any(len(w & set(tokens(x))) > 0.7 * min(len(w), len(set(tokens(x)))) for x, _ in out): continue
            out.append((s, h))
            if len(out) == n: break
        return out

    def _explain(self, question, res, mode, k, decompose, again, llm):
        parts = decompose_text(question) if decompose else [question]; done = 0
        for q in parts:
            st = self._text_step(q, mode, k, again); res["steps"].append(st)
            if not st["found"]:
                res["missing"].append(f"The collection has no passage that answers: {q}" + (f" (never mentioned together: {', '.join(st['absent'])})" if st["absent"] else "")); continue
            before = len(res["supported"]); good = [h for h in st["hits"] if h["relevance"] >= RELEVANT][:4]
            if llm:
                for s in llm(q, good):                                # every generated sentence must pass the verifier
                    v = verify_claim(s, good); item = dict(claim=s, sources=[source(good[v["passage"]])] if v["passage"] is not None else [], check=v, quote=good[v["passage"]]["text"] if v["passage"] is not None else "")
                    (res["supported"] if v["verdict"] == "supported" else res["rejected"]).append(item)
            if len(res["supported"]) == before:                       # no model, or nothing it wrote survived: quote the sources
                for s, h in self._best_sentences(q, st["hits"]):
                    res["supported"].append(dict(claim=s, sources=[source(h)], quote=s, check=dict(verdict="supported", reasons=["quoted word for word"])))
            done += len(res["supported"]) > before
        return done, len(parts)

    def _relation(self, question, res, mode, k, again):
        """Triples (subject, relation, object) of the retrieved passages."""
        plan = route(question); asked = [r for r in plan.relations if r in ("RESPONSIBLE_FOR", "SCORED")]      # 'responsible for recommendation X' asks for the department, not for the text of X
        if asked: plan.relations = asked
        st = self._text_step(question, mode, k, again); res["steps"].append(st); rows, order = [], {h["id"]: i for i, h in enumerate(st["hits"]) if plan.ids or h["relevance"] >= RELEVANT}      # only passages about the question: the 'BLEU score' of a paper is not a CCC score
        if plan.relations and order and not st["absent"]:
            rows = [dict(r) for r in self.store.db.execute(f"SELECT * FROM relations WHERE relation IN ({','.join('?' * len(plan.relations))}) AND chunk_id IN ({','.join('?' * len(order))})", [*plan.relations, *order])]
        rows = [r for r in rows if not plan.ids or any(i in r["object"] or self.store.chunk(r["chunk_id"])["rec_id"] == i for i in plan.ids)]
        named = re.findall(r"\b(DESNZ|BEIS|Defra|DfT|DLUHC|MHCLG|HMT|DBT|DfE|DAERA|Welsh Government|Scottish Government)\b", question)
        if named: rows = [r for r in rows if any(n in r["subject"] for n in named)]
        n = 0
        for r in sorted(rows, key=lambda r: order[r["chunk_id"]]):
            if n == (6 if named else 3): break
            h = next(h for h in st["hits"] if h["id"] == r["chunk_id"]); rel = r["relation"].replace("_", " ").lower()
            claim = f"{r['subject']} {'is responsible for' if rel == 'responsible for' else rel} {r['object']}".rstrip(".") + "."
            if rel == "responsible for" and not plan.ids: claim = claim[:-1] + f" ({re.sub(_REC.pattern + r'[ :.]*', '', h['text'])[:140].strip()} ...)."
            if any(x["claim"] == claim for x in res["supported"]): continue
            res["supported"].append(dict(claim=claim, sources=[source(h)], quote=h["text"][:600], check=dict(verdict="supported", reasons=["extracted from a fixed pattern in the passage"]))); n += 1
        if n: return 1, 1
        for s, h in self._best_sentences(question, st["hits"], 2) if st["found"] else []:
            res["supported"].append(dict(claim=s, sources=[source(h)], quote=s, check=dict(verdict="supported", reasons=["quoted word for word"]))); n += 1
        if not n: res["missing"].append("The collection has no passage that answers this." + (f" Not mentioned: {', '.join(st['absent'])}." if st["absent"] else ""))
        return int(n > 0), 1

    # ------------------------------------------------------------ recommendation -> reply -> score
    def _chain(self, question, res, mode, k, again):
        ccc = ["ccc_progress_report", "ccc_scorecard"]; ids = _REC.findall(question)
        topic = question if ids else re.sub(r"\b(and )?(how|what) (did|was|is|has) the (government|reply|response)\b.*$", "", question, flags=re.I).strip(" ,?") or question
        st = self._text_step(topic, mode, k, again, only=None if ids else ccc + ["government_response"]); st["question"] = "Step 1, which recommendation? " + topic; res["steps"].append(st)
        if not ids and st["found"]: ids = list(dict.fromkeys(m for h in st["hits"][:5] if h["relevance"] >= RELEVANT for m in ([h["rec_id"]] if h["rec_id"] else _REC.findall(h["text"])[:1])))[:2]
        if not ids or st["absent"]: res["missing"].append("No recommendation on this topic was found in the progress reports." + (f" Not mentioned: {', '.join(st['absent'])}." if st["absent"] else "")); return 0, 2
        done = 0
        for rid in ids[:1] if not _REC.findall(question) else ids:
            rows = [self.store.chunk(r[0]) for r in self.store.db.execute("SELECT id FROM chunks WHERE rec_id=? OR text LIKE ? ORDER BY id", (rid, f"%{rid}%"))]
            rec = next((h for h in rows if h["family"] == "ccc_progress_report" and h["text"].startswith(rid)), None) or next((h for h in rows if rid in h["text"]), None)
            reply = [h for h in rows if h["family"] == "government_response"]; score = [h for h in rows if h["family"] == "ccc_scorecard"]
            res["steps"].append(dict(question=f"Step 2, use the result of step 1: what do the documents say about {rid}?", tries=["exact ID in the whole index"], hits=reply[:2] + score[:1], found=bool(reply)))
            asked = ""
            if rec:
                asked = re.split(r"(?:Primary )?[Rr]esponsibility|Priority:|Supporting actors", rec["text"][rec["text"].find(rid) + len(rid):])[0].strip(" :.")[:420]
                res["supported"].append(dict(claim=f"The Climate Change Committee recommends ({rid}): {asked}.", sources=[source(rec)], quote=rec["text"][:700], check=dict(verdict="supported", reasons=["quoted from the recommendation"]))); done += 1
            else: res["missing"].append(f"The text of {rid} was not found.")
            body, texts = [], set(tokens(" ".join(h["text"] for h in rows if h["family"] == "ccc_progress_report" and h["text"].startswith(rid))))
            for h in reply:                                           # leave out the sentences in which the reply only repeats the recommendation
                for s in sentences(re.split(r"(?:Primary|Lead) responsibility: \S+\s*", h["text"], maxsplit=1)[-1]):
                    w = set(tokens(s))
                    if len(s.split()) > 6 and rid not in s and not s.startswith("Recommendation") and s not in [x for x, _ in body] and len(w & texts) < 0.75 * max(1, len(w)): body.append((s, h))
            if body:
                sim = cross_encoder(config.RERANK_MODEL).predict([(f"Government position on: {asked[:250]}", s) for s, _ in body], batch_size=32, show_progress_bar=False)
                refusal = np.array([bool(re.search(r"\b(do(?:es)? not (?:agree|believe|accept|intend|consider)|(?:are|have) no plans|not necessary|will not)\b", s, re.I)) for s, _ in body]); strength = sim + 6 * refusal
                for s, h in (body[i] for i in sorted(np.argsort(-strength)[:3])):
                    res["supported"].append(dict(claim=f"The government replied ({rid}, {h['published']}): {s}", sources=[source(h)], quote=s, check=dict(verdict="supported", reasons=["quoted word for word"])))
                best = body[int(np.argmax(strength))]; v = compare_texts([(asked[:400], best[0])])[0]
                if refusal.any() or v["verdict"] == "genuine":
                    res["conflicts"].append(dict(verdict="genuine", why=("The reply contains words that may mean an explicit refusal. In a test only 1 of 8 such hits was a real refusal, so read both texts. " if refusal.any() else "") + f"Conflict of positions, not of facts (model: refutes {v['refutes']:.2f}).", a=f"Committee: {asked[:250]}", b=f"Government: {best[0]}", sources=[source(rec or reply[0]), source(best[1])]))
                done += 1
            if not reply or not body: res["missing"].append(f"No government reply to {rid} was found in the collection.")
            if score and (m := re.search(r"Score: ([^.]+)\.", score[0]["text"])):
                res["supported"].append(dict(claim=f"The Climate Change Committee later scored {rid}: {m[1]}.", sources=[source(score[0])], quote=score[0]["text"][:500], check=dict(verdict="supported", reasons=["score field of the table row"])))
        return min(done, 2), 2

    # ------------------------------------------------------------ do the sources disagree?
    def _conflict(self, question, res, mode, k, again, rules=True):
        values = re.findall(r"(?<![\d.])\d{3}(?:\.\d+)?(?![\d.])", question); s = slots(question); years = s["years"] or s["release"]
        if values and not years:                                      # 'is 447 against 426.5 a conflict?': look the values up
            rows = [dict(r) for v in values for r in self.store.db.execute("SELECT * FROM facts WHERE ABS(value-?)<0.051 AND metric='total'", (float(v),))]; years = sorted({r["year"] for r in rows if sum(x["year"] == r["year"] for x in rows) >= 1}, key=lambda y: -len({round(x["value"]) for x in rows if x["year"] == y}))[:1]
        if years and re.search(r"emission|total|figure|footprint|number|value|\d{3}", question, re.I):
            n = 0
            for y in years[:2]:
                st = dict({**s, "scope": None, "kinds": [], "release": [], "dates": []}, year=y); step = self._number_step(st, mode, k, again); groups, pairs = number_report(self.store, s["entity"], s["metric"], y, s["gas"])
                res["steps"].append(dict(question="All values for: " + step["question"], tries=step["tries"] + ["all number facts of the index"], hits=step["hits"], found=bool(groups)))
                if len(s["kinds"]) > 1 or s["release"]: pairs = [p for p in pairs if all(x["family"] in s["kinds"] or not s["kinds"] for x in (p["a"], p["b"]))] or pairs
                if values: pairs = [p for p in pairs if {round(p["a"]["value"], 1), round(p["b"]["value"], 1)} <= {round(float(v), 1) for v in values}] or pairs
                known = set(); groups = [g for g in sorted(groups, key=lambda g: g["published"] or "", reverse=True) if (g["scope"], g["value"]) not in known and not known.add((g["scope"], g["value"]))]
                known = set(); pairs = [p for p in sorted(pairs, key=lambda p: (_ORDER.get(p["verdict"], 9), -abs(p["gap"]))) if (k_ := (p["verdict"], *sorted((p["a"]["value"], p["b"]["value"])))) not in known and not known.add(k_)]
                all_kinds = {p["verdict"] for p in pairs}
                for g in groups:
                    ok = self._check_number({**g, "text": self.store.chunk(g["chunk_id"])["text"]})
                    if ok["verdict"] == "supported": res["supported"].append(dict(claim=fact_sentence(g), sources=[source(x) for x in g["sources"][:2]], quote=g["sentence"], check=ok)); n += 1
                per = {}
                for p in pairs:
                    per[p["verdict"]] = per.get(p["verdict"], 0) + 1
                    if per[p["verdict"]] > 4: continue
                    res["conflicts"].append(dict(verdict=p["verdict"], why=p["why"], a=fact_sentence(p["a"]), b=fact_sentence(p["b"]), sources=[source(p["a"]), source(p["b"])]))
                kinds = all_kinds
                if groups: res["inferences"].append(dict(text=f"For {y} the collection gives {len({g['value'] for g in groups})} different values. " + ("No genuine contradiction was found: the gaps are explained by " + ", ".join(sorted(x.replace("_", " ") for x in kinds)) + "." if kinds and not kinds & {"genuine", "unsure"} else "At least one gap is NOT explained by scope or revision." if "genuine" in kinds else "Some values could not be compared safely." if kinds else "They agree."), uses=[], passages=len(groups)))
                if not groups: res["missing"].append(f"No values were found for {step['question']}.")
            return int(n > 0), 1
        sides = []                                                    # text: look for the topic separately in each group of publishers, then compare sentence by sentence
        topic = re.sub(r"\b(do|does|is|are|there|the|any|which|statements?|about|documents?|sources?|evidence|contradict\w*|conflict\w*|disagree\w*|agree|each other|opinions?|positions?|between|views?|committee('s)?|government('s)?|CCC|on|a|an|and|with|to|say)\b", " ", question, flags=re.I); topic = re.sub(r"\s+", " ", topic).strip(" ?") or question
        for name, fam in (("Climate Change Committee", ["ccc_progress_report", "ccc_scorecard"]), ("Government", ["government_response"])):
            st = self._text_step(topic, mode, k, again, only=fam); st["question"] = f"What does the {name} say about: {topic}"; res["steps"].append(st); sides.append((name, self._best_sentences(topic, st["hits"], 5) if st["found"] else []))
        sub_ = dict(steps=[], supported=[], conflicts=[], inferences=[], missing=[], uncertainty=[]); self._chain(topic, sub_, mode, k, again)      # a recommendation and the reply to it are the most direct pair of statements
        if sub_["conflicts"]:
            for key in ("steps", "supported", "conflicts"): res[key] += sub_[key]
            res["inferences"].append(dict(text="Possible conflict of positions: the government may reject a recommendation of the committee on this topic. Read both texts.", uses=[], passages=2)); return 2, 2
        if not all(c for _, c in sides): res["missing"].append("Only one side or no side says something about this topic: " + ", ".join(f"{n}: {len(c)} sentences" for n, c in sides)); return int(any(c for _, c in sides)), 2
        pairs = [(a, b) for a in sides[0][1] for b in sides[1][1]]; out = compare_texts([(a[0], b[0]) for a, b in pairs], rules=rules)
        for name, c in sides:
            for s_, h in c[:2]: res["supported"].append(dict(claim=f"{name}: {s_}", sources=[source(h)], quote=s_, check=dict(verdict="supported", reasons=["quoted word for word"])))
        hard = sorted(((v, p) for v, p in zip(out, pairs) if v["verdict"] not in ("agree", "no_conflict_found")), key=lambda x: -x[0]["refutes"])[:3]
        for v, (a, b) in hard: res["conflicts"].append(dict(verdict=v["verdict"], why=v["why"] + f" (refutes {v['refutes']:.2f})", a=f"{sides[0][0]}: {a[0]}", b=f"{sides[1][0]}: {b[0]}", sources=[source(a[1]), source(b[1])]))
        res["inferences"].append(dict(text="The model finds statements that exclude each other." if any(v["verdict"] == "genuine" for v, _ in hard) else "No pair of statements was found that clearly excludes each other.", uses=[], passages=len(pairs)))
        res["uncertainty"].append("The model misses many conflicts between texts: on 8 human-labelled contradictions from these reports it found only 1. 'No conflict found' does not mean that there is none. Read both quotes.")
        return 2, 2

    # ------------------------------------------------------------ everything together
    def ask(self, question, mode="auto", k=None, decompose=True, again=True, llm=None, force_intent=None):
        t = time.time(); k = k or config.TOP_K; kind, conf = intent.predict(question) if not force_intent else (force_intent, 1.0); plan = route(question)
        res = dict(question=question, intent=kind, intent_confidence=round(conf, 2), router=dict(types=plan.types, retrievers=plan.retrievers, reasons=plan.reasons), steps=[], supported=[], conflicts=[], inferences=[], missing=[], uncertainty=[], rejected=[])
        quantity = re.search(r"\b(emi(?:t|ts|tted|ssions?)|footprint|MtCO2e?|tonnes|totals?|figures?)\b", question, re.I)
        foreign = [a for a in self._absent(question, [])] if kind in ("number", "comparison") else []
        known = [n for n in foreign if not self.store.db.execute("SELECT 1 FROM facts WHERE entity=? LIMIT 1", (n,)).fetchone() and not any(re.fullmatch(rx, n, re.I) for rx in SECTORS.values()) and n.split()[0] not in ("Northern", "Scotland", "Wales", "England")]
        other_place = [n for n in known if self._is_place(n)]
        if kind in ("number", "comparison") and quantity and other_place: res["missing"].append(f"The collection has no emission figures for {', '.join(other_place)}."); done, need = 0, 1
        elif kind in ("number", "comparison") and quantity: done, need = self._numbers(question, res, mode, k, decompose, again)
        elif kind == "chain" and decompose: done, need = self._chain(question, res, mode, k, again)
        elif kind == "relation": done, need = self._relation(question, res, mode, k, again)
        elif kind == "conflict": done, need = self._conflict(question, res, mode, k, again)
        else: done, need = self._explain(question, res, mode, k, decompose, again, llm)
        if not done and kind in ("conflict", "chain", "relation", "number", "comparison") and conf < 0.5 and not other_place and again and decompose:      # the guess about the kind of question was unsure: try it as an open question
            before = res["missing"]; res["missing"] = []; done, need = self._explain(question, res, mode, k, decompose, again, llm)
            if not done: res["missing"] = before
        for key in ("missing", "uncertainty"): res[key] = list(dict.fromkeys(res[key]))
        if done and done < need: res["uncertainty"].append("Only a part of the question could be answered.")
        res["decision"] = "answer" if done >= need else "partial answer" if done else "abstain"; res["searched_again"] = any(re.search(r"fact index|hybrid, top", x) for s in res["steps"] for x in s["tries"][1:]); res["seconds"] = round(time.time() - t, 2)
        return res

    def _is_place(self, name):
        from .extract import nlp
        return any(e.label_ in ("GPE", "LOC", "NORP") for e in nlp()(f"The total emissions of {name} were high.").ents)


def to_text(res):
    """The answer as plain text with numbered sources."""
    src, lines = [], []
    def ref(s):
        key = (s["doc_id"], s["locator"])
        if key not in [x[0] for x in src]: src.append((key, s))
        return f"[{[x[0] for x in src].index(key) + 1}]"
    if res["decision"] == "abstain": lines.append("I cannot answer this from the documents.")
    for title, key in (("Supported facts", "supported"), ("Conflicting evidence", "conflicts"), ("Inferences (own calculation or comparison)", "inferences"), ("Missing information", "missing"), ("Uncertainty", "uncertainty")):
        if not res[key]: continue
        lines.append(f"\n{title}:")
        for x in res[key]:
            if key == "supported": lines.append(f"- {x['claim']} {''.join(ref(s) for s in x['sources'])}")
            elif key == "conflicts": lines.append(f"- {x['verdict'].replace('_', ' ')}: {x['a']} {ref(x['sources'][0])} / {x['b']} {ref(x['sources'][1])} -> {x['why']}")
            else: lines.append(f"- {x['text'] if isinstance(x, dict) else x}")
    if src: lines.append("\nSources:"); lines += [f"[{i}] {s['title']}, {s['published']}, {s['locator']}" for i, (_, s) in enumerate(src, 1)]
    return "\n".join(lines)
