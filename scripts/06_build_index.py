"""Build data/index.sqlite from the 31 core documents. Already indexed documents are skipped."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from investigator.config import DATA
from investigator.store import Store

if __name__ == "__main__":
    t, s = time.time(), Store()
    s.add_manifest(DATA / "manifest.csv", report=lambda x: print(x, flush=True))
    print({n: s.db.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] for n in ("docs", "chunks", "postings", "entities", "relations", "facts")}, f"{time.time() - t:.0f} s")
