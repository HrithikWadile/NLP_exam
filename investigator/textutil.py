"""Words for the BM25 index."""
import re
from functools import lru_cache

# Recommendation IDs and decimal numbers stay whole: 'R2022-244' and '406.2' must be findable exactly.
_TOKEN = re.compile(r"r20\d\d-\d{3}|\d+(?:\.\d+)?|[a-z]+\d*[a-z]*")
STOP = set("a an the of to in on at by for from with and or as is are was were be been being it its this that these those there their they he she we our you your i not no do does did "
           "has have had will would can could should may might which who whom whose what when where why how than then so such into about between also both".split())


@lru_cache(maxsize=200_000)
def stem(word):
    from nltk.stem import PorterStemmer
    global _porter
    try: p = _porter
    except NameError: p = _porter = PorterStemmer()
    return p.stem(word)


def tokens(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower().replace("₂", "2"))
    return [t if t[0].isdigit() or "-" in t else stem(t) for t in _TOKEN.findall(text) if t not in STOP]
