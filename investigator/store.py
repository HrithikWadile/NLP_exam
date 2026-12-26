"""The index: one SQLite file that holds documents, chunks, vectors, the word index, entities, relations and facts.

Adding a document only INSERTS its own rows. Nothing that is already stored is read again, embedded again
or changed. This works because BM25 statistics (document frequency, average length) are counted from the
tables at query time, and because the vector of a chunk does not depend on other chunks.
"""
import csv, re, sqlite3, time
from collections import Counter
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config
from .chunking import chunk_blocks
from .classifier import head_text, predict
from .duplicates import estimated_jaccard, sha256, signature
from .extract import entities, nlp, number_facts, relations, settle_scopes
from .readers import read_blocks
from .textutil import tokens

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(doc_id TEXT PRIMARY KEY, title TEXT, family TEXT, family_source TEXT, family_confidence REAL, publisher TEXT,
  published TEXT, reference_year INTEGER, format TEXT, file TEXT, source_page TEXT, sha256 TEXT UNIQUE, near_duplicate_of TEXT, similarity REAL,
  n_chunks INTEGER, added TEXT, signature BLOB);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc_id TEXT, locator TEXT, text TEXT, rec_id TEXT, length INTEGER, vector BLOB);
CREATE TABLE IF NOT EXISTS postings(term TEXT, chunk_id INTEGER, tf INTEGER, PRIMARY KEY(term, chunk_id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS entities(chunk_id INTEGER, label TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS relations(chunk_id INTEGER, subject TEXT, relation TEXT, object TEXT);
CREATE TABLE IF NOT EXISTS facts(chunk_id INTEGER, doc_id TEXT, entity TEXT, metric TEXT, gas TEXT, year INTEGER, value REAL, decimals INTEGER, scope TEXT, sentence TEXT);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS i_chunk_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS i_chunk_rec ON chunks(rec_id);
CREATE INDEX IF NOT EXISTS i_fact ON facts(year, metric);
CREATE INDEX IF NOT EXISTS i_rel ON relations(relation);
CREATE INDEX IF NOT EXISTS i_ent ON entities(text);
"""
_MONTHS = "January February March April May June July August September October November December".split()


@lru_cache(maxsize=4)
def encoder(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu")


def embed(texts, name=None):
    return encoder(name or config.EMBEDDING_MODEL).encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def guess_metadata(path, blocks):
    """Title, publication date and reference year of an uploaded file, taken from its first lines."""
    start = " ".join(t for _, t in blocks[:3])[:3000]
    title = re.sub(r"[_-]+", " ", Path(path).stem)
    published = None
    if m := re.search(r"\b(\d{1,2})(?:st|nd|rd|th)? (" + "|".join(_MONTHS) + r") ((?:19|20)\d\d)\b", start):
        try: published = date(int(m[3]), _MONTHS.index(m[2]) + 1, int(m[1])).isoformat()
        except ValueError: pass
    elif m := re.search(r"\b(" + "|".join(_MONTHS) + r") ((?:19|20)\d\d)\b", start):
        published = f"{m[2]}-{_MONTHS.index(m[1]) + 1:02d}"
    m = re.search(r"\b(20[012]\d)\b", title) or re.search(r"\b(20[012]\d)\b", start)
    return dict(title=title, published=published, reference_year=int(m[1]) if m else None)


class Store:
    def __init__(self, path=None):
        self.path = str(path or config.DB_PATH)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._cache = None
        self._fixed_setting("embedding_model", config.EMBEDDING_MODEL)

    def _fixed_setting(self, key, value):
        """Vectors of two different models must never be mixed in one index."""
        old = self.db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        if old is None:
            self.db.execute("INSERT INTO settings VALUES(?,?)", (key, value)); self.db.commit()
        elif old[0] != value:
            raise ValueError(f"index was built with {key}={old[0]}, not {value}; use a new index file")

    # ------------------------------------------------------------ adding
    def add_document(self, path, meta=None, size=None, overlap=None, extract=True):
        """Returns a report: status is 'added', 'exact duplicate' or 'added, near-duplicate'."""
        t0, path, meta = time.time(), Path(path), dict(meta or {})
        digest = sha256(path)
        same = self.db.execute("SELECT doc_id, title FROM docs WHERE sha256=?", (digest,)).fetchone()
        if same:
            return dict(status="exact duplicate", doc_id=None, duplicate_of=same["doc_id"], similarity=1.0, chunks=0, seconds=time.time() - t0)
        blocks = read_blocks(path)
        sig = signature(" ".join(t for _, t in blocks))
        best, sim = None, 0.0
        for r in self.db.execute("SELECT doc_id, signature FROM docs"):
            s = estimated_jaccard(sig, np.frombuffer(r["signature"], dtype=np.uint32))
            if s > sim: best, sim = r["doc_id"], s
        near = best if sim >= config.NEAR_DUPLICATE else None

        info = {**guess_metadata(path, blocks), **{k: v for k, v in meta.items() if v not in (None, "")}}
        family, conf = predict(head_text(blocks))
        source = "predicted"
        if meta.get("family"): family, source = meta["family"], "manifest"
        doc_id = meta.get("doc_id") or "upload_" + re.sub(r"\W+", "_", path.stem.lower())[:40] + "_" + digest[:6]

        chunks = chunk_blocks(blocks, size or config.CHUNK_WORDS, config.CHUNK_OVERLAP if overlap is None else overlap, per_block=path.suffix.lower() == ".xlsx")
        if not chunks: raise ValueError("the document has too little text to index")
        # The title is put in front of the text before embedding, so that 'emissions fell by 3%' knows its report and year.
        vectors = embed([f"{info['title']}. {c['text']}" for c in chunks])
        parsed = nlp().pipe([c["text"] for c in chunks], batch_size=32) if extract else [None] * len(chunks)
        next_id = (self.db.execute("SELECT MAX(id) FROM chunks").fetchone()[0] or 0) + 1
        rows, post, ents, rels, facts = [], [], [], [], []
        for cid, (c, v, doc) in enumerate(zip(chunks, vectors, parsed), next_id):
            words = Counter(tokens(info["title"] + " " + c["text"]))
            rows.append((cid, doc_id, c["locator"], c["text"], c["rec_id"], sum(words.values()), v.tobytes()))
            post += [(w, cid, n) for w, n in words.items()]
            if extract:
                ents += [(cid, a, b) for a, b in entities(c["text"], doc)]
                rels += [(cid, *r) for r in relations(c["text"], c["rec_id"], family, doc)]
                facts += [dict(f, chunk_id=cid, doc_id=doc_id) for f in number_facts(c["text"], family)]
        with self.db:                                                  # one transaction: all rows or none
            self.db.execute("INSERT INTO docs VALUES(" + ",".join("?" * 17) + ")", (doc_id, info["title"], family, source, conf, info.get("publisher"), info.get("published"),
                            info.get("reference_year"), path.suffix.lower()[1:], str(path), info.get("source_page"), digest, near, sim, len(rows), time.strftime("%Y-%m-%d %H:%M:%S"), sig.tobytes()))
            self.db.executemany("INSERT INTO chunks VALUES(?,?,?,?,?,?,?)", rows)
            self.db.executemany("INSERT INTO postings VALUES(?,?,?)", post)
            self.db.executemany("INSERT INTO entities VALUES(?,?,?)", ents)
            self.db.executemany("INSERT INTO relations VALUES(?,?,?,?)", rels)
            self._insert_facts(facts)
        self._cache = None
        return dict(status="added, near-duplicate" if near else "added", doc_id=doc_id, duplicate_of=near, similarity=sim, most_similar=best, family=family, family_source=source,
                    family_confidence=conf, title=info["title"], published=info.get("published"), reference_year=info.get("reference_year"), chunks=len(rows), entities=len(ents),
                    relations=len(rels), facts=len(facts), seconds=time.time() - t0)

    def add_manifest(self, manifest, report=print, **kw):
        have = {r[0] for r in self.db.execute("SELECT doc_id FROM docs")}
        for r in csv.DictReader(open(manifest, encoding="utf-8")):
            if r["doc_id"] in have: continue
            meta = {k: r.get(k) for k in ("doc_id", "title", "family", "publisher", "published", "source_page")}
            x = self.add_document(config.ROOT / r["file"], {**meta, "reference_year": int(r["reference_year"])}, **kw)
            report(f"{r['doc_id']:28} {x['status']:22} {x['chunks']:5} chunks  {x['seconds']:6.1f} s  most similar: {x.get('most_similar')} {x['similarity']:.2f}")

    def refresh_facts(self):
        """Runs the number-fact rules again on the stored text, after the rules were changed."""
        n = 0
        with self.db:
            self.db.execute("DELETE FROM facts")
            for d in self.db.execute("SELECT doc_id, family FROM docs").fetchall():
                new = [dict(f, chunk_id=c["id"], doc_id=d["doc_id"]) for c in self.db.execute("SELECT id, text FROM chunks WHERE doc_id=?", (d["doc_id"],)).fetchall() for f in number_facts(c["text"], d["family"])]
                self._insert_facts(new); n += len(new)
        return n

    def _insert_facts(self, facts):
        self.db.executemany("INSERT INTO facts VALUES(:chunk_id,:doc_id,:entity,:metric,:gas,:year,:value,:decimals,:scope,:sentence)", settle_scopes(facts))

    def remove_document(self, doc_id):
        with self.db:
            for t in ("postings", "entities", "relations", "facts"):
                self.db.execute(f"DELETE FROM {t} WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id=?)", (doc_id,))
            self.db.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,)); self.db.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))
        self._cache = None

    # ------------------------------------------------------------ reading
    def docs(self):
        a = self.arrays()
        if "docs" not in a: a["docs"] = {r["doc_id"]: dict(r) for r in self.db.execute("SELECT * FROM docs")}
        return a["docs"]

    def arrays(self):
        """Vectors, ids, lengths and the document of every chunk, kept in memory until something is added."""
        if self._cache is None:
            rows = self.db.execute("SELECT id, doc_id, rec_id, length, vector FROM chunks ORDER BY id").fetchall()
            ids = np.array([r["id"] for r in rows], dtype=np.int64)
            self._cache = dict(ids=ids, doc=np.array([r["doc_id"] for r in rows], dtype=object), rec=np.array([r["rec_id"] or "" for r in rows], dtype=object),
                               length=np.array([r["length"] for r in rows], dtype=np.float32),
                               vectors=np.vstack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 384), np.float32))
        return self._cache

    def chunk(self, cid):
        return dict(self.db.execute("SELECT c.id, c.doc_id, c.locator, c.text, c.rec_id, d.title, d.family, d.published, d.reference_year, d.publisher, d.source_page, d.format, d.near_duplicate_of "
                                    "FROM chunks c JOIN docs d USING(doc_id) WHERE c.id=?", (int(cid),)).fetchone())

    def facts_of(self, cid):
        return [dict(r) for r in self.db.execute("SELECT * FROM facts WHERE chunk_id=?", (int(cid),))]
