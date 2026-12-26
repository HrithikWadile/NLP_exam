"""What happens when the examiner uploads something? Works on a COPY of the index, so data/index.sqlite stays clean."""
import shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from investigator.config import DATA, DB_PATH, RAW
from investigator.retrieval import Retriever
from investigator.store import Store

tmp = Path(tempfile.mkdtemp()); shutil.copy(DB_PATH, tmp / "copy.sqlite"); s = Store(tmp / "copy.sqlite")
before = s.db.execute("SELECT COUNT(*), SUM(id), SUM(length) FROM chunks").fetchone()[:]
(tmp / "memo_2024.txt").write_text("Regional climate memo, 3 May 2025. In 2024, UK greenhouse gas emissions were 402.0 million tonnes carbon dioxide equivalent. "
                                   "The quokka programme will replace old boilers in public buildings. This file is invented for testing.", encoding="utf-8")
for name, f in (("same file again", RAW / "final_2022.pdf"), ("web version of an indexed PDF", DATA / "upload_tests" / "govresponse_2023_webpage.html"), ("new text file", tmp / "memo_2024.txt")):
    x = s.add_document(f); print(f"{name}: {({k: (round(v, 2) if isinstance(v, float) else v) for k, v in x.items()})}\n")
old = s.db.execute("SELECT COUNT(*), SUM(id), SUM(length) FROM chunks WHERE id<=?", (before[0],)).fetchone()[:]
print("old rows unchanged:", old == before)
for q in ("What is the quokka programme?", "UK greenhouse gas emissions in 2024"):
    print(q, "->", [(h["doc_id"], h["locator"]) for h in Retriever(s).search(q, 5)[1]])
