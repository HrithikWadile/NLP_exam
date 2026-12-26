"""Exact duplicates (SHA-256) and near-duplicates (MinHash, written from scratch).

Idea: a document is the SET of its 5-word sequences (shingles). Two documents are similar if
their sets overlap:  Jaccard(A, B) = |A and B| / |A or B|.
Comparing full sets is slow, so each set is reduced to a signature of 128 numbers. Each number is
the minimum of a different random hash function over the set. The chance that two sets share the
same minimum is exactly their Jaccard similarity, so the share of equal positions estimates it
(standard error sqrt(J * (1 - J) / 128), so at most 0.044).
"""
import hashlib, re
import numpy as np

N_HASH, _P = 128, (1 << 31) - 1
_rng = np.random.default_rng(42)
_A = _rng.integers(1, _P, N_HASH, dtype=np.uint64)
_B = _rng.integers(0, _P, N_HASH, dtype=np.uint64)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def shingles(text, k=5):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def signature(text):
    h = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "big") % _P for s in shingles(text)], dtype=np.uint64)
    sig = np.full(N_HASH, _P, dtype=np.uint64)
    for part in np.array_split(h, max(1, len(h) // 4000)):
        sig = np.minimum(sig, ((part[:, None] * _A + _B) % _P).min(axis=0))
    return sig.astype(np.uint32)


def estimated_jaccard(s1, s2):
    return float(np.mean(s1 == s2))


def exact_jaccard(t1, t2):
    a, b = shingles(t1), shingles(t2)
    return len(a & b) / len(a | b)
