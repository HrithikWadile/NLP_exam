"""SciFact -> pairs (claim, evidence sentences) with the labels supports / refutes / not enough information.

Source: Wadden et al., SciFact. Claims CC BY 4.0, abstracts ODC-By 1.0 (licence file of github.com/allenai/scifact).
SUPPORT and CONTRADICT pairs use the evidence sentences marked by the annotators.
'Not enough information' pairs: the claim cites an abstract, but the annotators found no evidence in it. From that abstract
we take the sentences most similar to the claim (TF-IDF). So the passage is on the topic and does not decide the claim.
The number of sentences is drawn from the same distribution as for the other labels; otherwise length would give the label away.
"""
import json, random
from collections import Counter
from .config import DATA

LABELS = ["refutes", "not enough information", "supports"]
DIR = DATA / "scifact"


def _read(name):
    return [json.loads(l) for l in open(DIR / name, encoding="utf-8")]


def pairs(split, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    corpus = {d["doc_id"]: d for d in _read("corpus.jsonl")}
    claims, out, lengths, rng = _read(f"claims_{split}.jsonl"), [], [], random.Random(seed)
    for c in claims:
        for d, sets in c["evidence"].items():
            idx = sorted({i for s in sets for i in s["sentences"]}); lengths.append(len(idx))
            out.append(dict(claim_id=c["id"], doc=int(d), claim=c["claim"], evidence=" ".join(corpus[int(d)]["abstract"][i].strip() for i in idx),
                            label=LABELS.index("supports" if sets[0]["label"] == "SUPPORT" else "refutes")))
    tfidf = TfidfVectorizer(stop_words="english").fit([s for d in corpus.values() for s in d["abstract"]])
    for c in claims:
        for d in c["cited_doc_ids"]:
            if str(d) in c["evidence"] or not corpus[d]["abstract"]: continue
            sent = corpus[d]["abstract"]; sim = (tfidf.transform(sent) @ tfidf.transform([c["claim"]]).T).toarray().ravel()
            idx = sorted(sorted(range(len(sent)), key=lambda i: -sim[i])[:rng.choice(lengths)])
            out.append(dict(claim_id=c["id"], doc=d, claim=c["claim"], evidence=" ".join(sent[i].strip() for i in idx), label=1))
    return out


def splits(seed=0, val_share=0.13, test_share=0.22):
    """Own split of the official train and dev files. In the official split 217 of 340 dev pairs use an abstract that is also
    in train, so a model could remember the abstract. Here claims that share an abstract always stay on the same side."""
    data, group = pairs("train") + pairs("dev"), {}
    def root(x):
        while group.setdefault(x, x) != x: x = group[x]
        return x
    for p in data:                                                    # union-find over claim ids, claim texts and abstracts
        for other in (("d", p["doc"]), ("t", p["claim"].lower())): group[root(("c", p["claim_id"]))] = root(other)
    key = [root(("c", p["claim_id"])) for p in data]
    size, names = Counter(key), sorted(set(key)); random.Random(seed).shuffle(names)
    side, n = {}, 0
    for g in names:
        side[g] = "test" if n < test_share * len(data) else "val" if n < (test_share + val_share) * len(data) else "train"
        n += size[g]
    return tuple([p for p, k in zip(data, key) if side[k] == part] for part in ("train", "val", "test"))
