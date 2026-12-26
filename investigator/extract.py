"""Entities, relations and number facts.

Number facts are the basis of contradiction detection. A value alone means nothing, so every
fact is stored with: entity, metric, year, scope, unit, gas - and, from its document, the release date.
Only if all of these are equal can two different values be a real contradiction.
"""
import re
from functools import lru_cache

from .chunking import sentences
from .readers import REC_ID

# ---------------------------------------------------------------- vocabulary
SECTORS = {"electricity supply": r"electricity supply", "energy supply": r"energy supply", "fuel supply": r"fuel supply",
           "domestic transport": r"domestic transport", "surface transport": r"surface transport", "transport": r"transport",
           "buildings and product uses": r"buildings and product uses", "residential": r"residential", "public sector": r"public sector",
           "industry": r"industry|industrial", "agriculture": r"agricultur\w*", "waste": r"waste", "LULUCF": r"LULUCF|land use, land use change",
           "business": r"business", "international aviation": r"international aviation(?! and shipping)", "international shipping": r"international shipping",
           "aviation": r"(?<!international )aviation(?! and shipping)", "shipping": r"(?<!international )(?<!and )shipping"}
POLICIES = ["Climate Change Agreements", "UK Emissions Trading Scheme", "UK ETS", "Boiler Upgrade Scheme", "Warm Homes Plan", "ZEV mandate",
            "Sustainable Aviation Fuel Mandate", "SAF Mandate", "Plug-in Van Grant", "Clean Power 2030 Action Plan", "Net Zero Strategy", "Carbon Budget Delivery Plan",
            "Carbon Budget and Growth Delivery Plan", "Climate Change Act", "Climate Action Plan", "Public Sector Decarbonisation Scheme", "Clean Heat Market Mechanism",
            "Fourth Carbon Budget", "Fifth Carbon Budget", "Sixth Carbon Budget", "Seventh Carbon Budget", "Paris Agreement", "Net Zero", "Sustainable Farming Incentive"]
DEPARTMENTS = ["DESNZ", "BEIS", "Defra", "DfT", "DLUHC", "MHCLG", "HMT", "FCDO", "DBT", "Cabinet Office", "Ofgem", "DAERA", "DfE", "DoF", "Welsh Government", "Scottish Government",
               "Northern Ireland Executive", "Climate Change Committee", "CCC"]
_RULES = [("SECTOR", re.compile("|".join(sorted(SECTORS.values(), key=len, reverse=True)), re.I)),
          ("GAS", re.compile(r"\b(CO2e|CO2|methane|nitrous oxide|F-gases|hydrofluorocarbons|carbon dioxide(?! equivalent)|greenhouse gas(?:es)?)\b", re.I)),
          ("POLICY", re.compile("|".join(map(re.escape, sorted(POLICIES, key=len, reverse=True))))),
          ("ORG", re.compile(r"\b(" + "|".join(map(re.escape, sorted(DEPARTMENTS, key=len, reverse=True))) + r")\b")),
          ("REC_ID", REC_ID),
          ("QUANTITY", re.compile(r"\d[\d,]*(?:\.\d+)?\s?(?:MtCO2e?|million tonnes|GW\b|TWh|%|per cent)")),
          ("YEAR", re.compile(r"\b(?:19[89]\d|20[0-5]\d)\b"))]


@lru_cache(maxsize=1)
def nlp():
    import spacy
    return spacy.load("en_core_web_md")


def entities(text, doc=None):
    """Rule entities first; spaCy adds organisations, places and laws. People are left out on purpose."""
    found = {(lab, m.group(0)) for lab, rx in _RULES for m in rx.finditer(text)}
    taken = {t.lower() for _, t in found}
    for e in (doc.ents if doc is not None else ()):
        t = re.sub(r"^(the|The)\s+", "", e.text).strip()
        if e.label_ in ("ORG", "GPE", "LAW") and t.lower() not in taken and 2 < len(t) < 60 and not re.search(r"\d{3}|[•|:]", t):
            found.add((e.label_, t))
    return sorted(found)


# ---------------------------------------------------------------- number facts
_VALUE = re.compile(r"(?P<v>\d[\d,]*(?:\.\d+)?)\s?(?P<u>MtCO2e|MtCO2|million tonnes(?:(?: of)? carbon dioxide equivalent| \(Mt\))?|Mt\b)")
_CHANGE = re.compile(r"(?:\bby|%\s*\(|\(|(?:reductions?|increases?|decreases?|falls?|rises?|changes?|savings?|removals?|drop|lower|higher|gap|additional|abatement|down|up)(?: of)?)(?: an?| estimated| about| around| just| over| under| up to| between)*\s*-?\s*$", re.I)
_NOT_OBSERVED = re.compile(r"\b(target|would|could|will|budget|pathway|by 20[3-5]\d|projected|projection|expected|required|savings?|CBDP|CBGDP|NDC|per year|on average|temperature.adjusted|between 20\d\d and 20[3-5]\d)\b", re.I)
# 'a decrease of around 2 MtCO2e in 1990 and 1 MtCO2e in 2023': the second number is a change as well
_CHANGE_LIST = re.compile(r"\b(?:reductions?|increases?|decreases?|falls?|changes?|savings?)\b[^.;]{0,20}(?:\bof\b|\(of)[^.;]{0,60}(?:\band|,|\(of)\s*\(?(?:of )?\s*$|\breductions? in (?:19|20)\d\d \((?:of )?\s*$", re.I)
_Y = r"((?:19[89]|20[0-5])\d)"


_CHANGE_AFTER = re.compile(r"^\s*(?:\([^)]*\)\s*)?(?:below|above|change|reduction|decrease|increase|fall|rise|lower|higher|less|more|drop|saving)", re.I)
# A value is only called a national total if the words say so. Everything else is kept as 'other' and never compared.
_TOTAL = re.compile(r"(\b(total|net|overall|territorial|UK(?: ?'s)?|England(?: ?'s)?|Scotland(?: ?'s)?|Wales(?: ?'s)?|Northern Ireland(?: ?'s)?)\b[^.;]{0,70}\b(emissions|footprint)\b|^At\s*$|(?:figure|estimate) of[\w ]*$|\bemissions (?:in|for|from) (?:the )?(?:UK|England|Scotland|Wales|Northern Ireland)\b|^(?:ex|in)cluding (?:IAS|international aviation))", re.I)
_PART = re.compile(r"\b(land use|sectors?|manufacturing|construction|direct emissions|(?:these|those|such|other) emissions|emissions from consumption|coal|petroleum|oil|gaseous|gas use|natural gas|solid fuels?|fossil|fuels?|methane|nitrous|fluorinated|F-gas\w*|power stations?|cars?|road|livestock|cattle|peat\w*|forest\w*|woodland|sinks?|global\w*|world\w*|EU\b|European|China|USA?|military|end.user|uncertaint\w+|quarter|imports?|heating|buildings|households?|steel|refiner\w*|Crown|Overseas|allowance\w*|credits?|traded|since 1990|cumulative|period)\b", re.I)


_STAT_TOTAL = re.compile(r"^(?:[^.]{0,30} )?(?:provisional |final )?emissions (?:for|in|were)\b", re.I)       # enough in a statistics release, not in a CCC chapter about one sector


def _year(before, after):
    for rx, txt in ((_Y + r" (?:figure|estimates?|level|peak|total|value) of(?: an?| about| around| estimated)*\s*$", before),
                    (r"^[^.;,]{0,14}?(?:reported )?\bin " + _Y, after),
                    (r"between " + _Y + r" and " + _Y + r"(?!.*\b(?:in|between) " + _Y + r").*$", before)):
        m = re.search(rx, txt)
        if m: return int([g for g in m.groups() if g][-1])
    m = re.findall(r"\b[Ii]n " + _Y, before)
    if m: return int(m[-1])
    m = re.search(r"\b(?:in|for) " + _Y, after) or re.search(r"\bfor " + _Y, before)
    return int(m.group(1)) if m else None


def number_facts(text, family=""):
    """Find statements like 'In 2021, UK greenhouse gas emissions were 426.5 MtCO2e'."""
    out = []
    if m := re.match(r"(?P<t>.*?)\. (?P<n>[^.:]{3,220}): (?P<s>(?:(?:19|20)\d\d: -?[\d.]+(?:; )?){5,})", text):      # spreadsheet row
        title, name = m["t"], m["n"].strip()
        if re.search(r"emissions", title, re.I) and re.search(r"Table 1(?:a|b|\.1)\b", title) and not re.search(r"temperature", title + name, re.I):
            name = re.sub(r"^Unadjusted emissions - ", "", name)
            gas = "CO2" if re.search(r"carbon dioxide \(CO2\)|only|\bCO2\b emissions", title) and "greenhouse" not in title.lower() else "GHG"
            if re.search(r"carbon dioxide|CO2\b", name, re.I): gas = "CO2"
            metric = "total" if re.search(r"^(net |grand )?total|total greenhouse gas", name, re.I) else name.lower()
            for y, v in re.findall(r"((?:19|20)\d\d): (-?\d+(?:\.\d+)?)", m["s"]):
                out.append(dict(entity="UK", metric=metric, gas=gas, year=int(y), value=float(v), decimals=1, scope="territorial", sentence=f"{title}. {name}: {y}: {v}."))
        return out
    last, named_before = [], []
    for s in sentences(text):
        last, named_before = named_before or last, re.findall(r"greenhouse gas|carbon dioxide(?! equivalent)|CO2\b(?! equivalent)", s, re.I)
        if _NOT_OBSERVED.search(s): continue
        for m in _VALUE.finditer(s):
            before, after = s[:m.start()], s[m.end():]
            if _CHANGE.search(before) or _CHANGE_LIST.search(before) or _CHANGE_AFTER.search(after): continue
            year = _year(before, after)
            if not year: continue
            near = before[-170:]
            if m["u"] in ("MtCO2", "MtCO2e"):
                gas = "CO2" if m["u"] == "MtCO2" else "GHG"
            elif "equivalent" in m["u"] + after[:45]: gas = "GHG"
            else:                                                     # plain 'million tonnes': the gas named last decides
                rx = r"greenhouse gas|carbon dioxide(?! equivalent)|CO2\b(?! equivalent)"
                named = re.findall(rx, before, re.I) or re.findall(rx, after, re.I) or last      # 'the 2018 figure of 351.9 Mt' continues the sentence before
                if not named: continue                                # the gas is not stated: skip it, do not guess
                gas = "CO2" if not named[-1].lower().startswith("green") else "GHG"
            if re.search(r"footprint|consumption.based|consumption of|embedded", s, re.I) or family == "consumption_statistics":
                scope = "consumption"
            elif re.search(r"exclud\w*[^.]{0,60}(IAS|aviation and shipping)", s, re.I): scope = "territorial"
            elif re.search(r"includ\w*[^.]{0,60}(IAS|aviation and shipping)", s, re.I): scope = "including aviation and shipping"
            elif family in ("provisional_statistics", "final_statistics") or "territorial" in s.lower(): scope = "territorial"
            else: scope = "not stated"
            sector = [(x.end(), n) for n, rx in SECTORS.items() for x in re.finditer(r"\b(?:" + rx + r")\b", near, re.I)]
            if scope == "including aviation and shipping": sector = [x for x in sector if not x[1].startswith("international")]
            metric = max(sector, key=lambda x: (x[0], len(x[1])))[1] if sector else "total" if (_TOTAL.search(before) or ((family.endswith("_statistics") or scope == "including aviation and shipping") and _STAT_TOTAL.search(before))) and not _PART.search(near) else "other"
            if metric.startswith("international"): scope = "international bunkers (not part of the UK total)"
            if scope == "consumption" and re.search(r"import|produced goods", s): metric = "footprint part"
            places = re.findall(r"\b(England|Scotland|Wales|Northern Ireland|UK)\b", before) or re.findall(r"\b(England|Scotland|Wales|Northern Ireland|UK)\b", after[:60])
            v = m["v"].replace(",", "")
            out.append(dict(entity=places[-1] if places else "UK", metric=metric, gas=gas, year=year, value=float(v),
                            decimals=len(v.split(".")[1]) if "." in v else 0, scope=scope, sentence=s[:600]))
    return out


def settle_scopes(facts):
    """A report often states the scope of a number once and repeats the number without it. Same document, entity, metric,
    gas, year and (rounded) value: the stated scope is taken over. facts = all facts of ONE document."""
    key = lambda f: (f["entity"], f["metric"], f["gas"], f["year"], round(f["value"]))
    stated = {}
    for f in facts:
        if f["scope"] != "not stated": stated.setdefault(key(f), set()).add(f["scope"])
    for f in facts:
        if f["scope"] == "not stated" and len(stated.get(key(f), ())) == 1: f["scope"] = next(iter(stated[key(f)]))
    return facts


# ---------------------------------------------------------------- relations
_REJECT = re.compile(r"(?:we |government |ministers )?(?:do(?:es)? not (?:agree|believe|accept|intend|consider)|there are no plans|will not (?:ban|be requiring|be taking)|not necessary)", re.I)
_VERBS = {"publish": "PUBLISHED", "announce": "ANNOUNCED", "introduce": "INTRODUCED", "launch": "LAUNCHED", "commit": "COMMITTED_TO", "fund": "FUNDS", "invest": "INVESTS_IN",
          "consult": "CONSULTED_ON", "recommend": "RECOMMENDS", "establish": "ESTABLISHED", "extend": "EXTENDED", "delay": "DELAYED", "cancel": "CANCELLED", "replace": "REPLACES", "reject": "REJECTS"}
_ACTOR = re.compile(r"\b(government|ministers?|DESNZ|BEIS|Defra|DfT|HMT|DLUHC|committee|CCC|executive|Ofgem|department|we)\b", re.I)


def relations(text, rec_id="", family="", doc=None):
    """Triples (subject, relation, object). Two kinds: fixed patterns of these documents, and grammar (spaCy parser)."""
    out, gov = [], family == "government_response"
    if m := re.match(r"ID: (R20\d\d-\d{3}).*?Score: ([^.]+)\.", text):                                               # scorecard row
        out.append(("Climate Change Committee", "SCORED", f"{m[1]}: {m[2]}"))
    if rec_id:
        if text.startswith(rec_id): out.append(("Climate Change Committee", "RECOMMENDS", f"{rec_id}: {text[len(rec_id):180].strip(' :.')}"))
        for m in re.finditer(r"Responsibility \(primary\): ([^.]+)\.|Primary responsibility: ([A-Z][\w&.]*(?: (?:Government|Executive|Ireland|Office))?)", text):
            out.append(((m[1] or m[2]).strip(), "RESPONSIBLE_FOR", rec_id))
        if gov: out.append(("UK Government", "REPLIES_TO", rec_id))
    if gov:
        for s in sentences(text):
            if m := _REJECT.search(s): out.append(("UK Government", "REJECTS", (rec_id + ": " if rec_id else "") + s[max(0, m.start() - 20):m.start() + 200].strip()))
    for tok in (doc if doc is not None else ()):
        if tok.pos_ == "VERB" and tok.lemma_ in _VERBS and not any(c.dep_ == "neg" for c in tok.children):
            subj = [c for c in tok.children if c.dep_ == "nsubj"]
            obj = [c for c in tok.children if c.dep_ == "dobj"] + [g for c in tok.children if c.dep_ == "prep" for g in c.children if g.dep_ == "pobj"]
            if subj and obj and _ACTOR.search(subj[0].text):
                o = obj[0]; span = doc[o.left_edge.i:min(o.right_edge.i + 1, o.left_edge.i + 22)].text
                who = " ".join(t.text for t in subj[0].subtree)[:60]
                if who.lower() == "we": who = "UK Government" if gov else "Climate Change Committee" if family.startswith("ccc") else who
                out.append((re.sub(r"^(the|this)\s+", "", who, flags=re.I), _VERBS[tok.lemma_], span[:160]))
    return list(dict.fromkeys(out))
