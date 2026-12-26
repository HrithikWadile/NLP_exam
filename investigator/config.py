"""All settings in one place, so every experiment can change exactly one of them."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
POOL = DATA / "pool"
DB_PATH = DATA / "index.sqlite"
CLASSIFIER_PATH = DATA / "doc_classifier.joblib"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORDS = 160        # MiniLM reads at most 256 word pieces; about 160 words fit
CHUNK_OVERLAP = 1        # sentences repeated at the start of the next chunk
NEAR_DUPLICATE = 0.80    # estimated Jaccard similarity from which a file counts as a near-duplicate
TOP_K = 8

# BM25 (Robertson et al.): k1 limits how much a repeated word can add, b is the strength of the length correction
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60               # reciprocal rank fusion: score = sum of 1 / (RRF_K + rank)
CANDIDATES = 50          # how many chunks each retriever hands to the fusion step
STRUCTURED_WEIGHT = 2    # weight of exact, relation and fact search in the fusion (chosen on the tuning questions)
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_DEPTH = 24        # chunks that the cross-encoder reads
