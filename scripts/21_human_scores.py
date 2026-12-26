"""My own scores of the 60 answers against the automatic scoring. Reads results/test_answers.csv, writes results/human_scores.json.

From Q38 on the scores were typed into the column 'comment' instead of 'human_score'. A comment that is only 'yes' or 'no' is therefore read as the score."""
import csv, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1] / "results"; rows = list(csv.DictReader(open(R / "test_answers.csv", encoding="utf-8-sig"))); H = "human_score (yes/no)"
score = {r["id"]: (r[H].strip() or r["comment"].strip()).lower() for r in rows}; bad = [i for i, v in score.items() if v not in ("yes", "no")]
if bad: sys.exit(f"No clear score for: {', '.join(bad)}")
h, a = np.array([score[r["id"]] == "yes" for r in rows]), np.array([r["automatic_score"] == "correct" for r in rows]); b = h[np.random.default_rng(0).integers(0, len(h), (5000, len(h)))].mean(1)
out = dict(questions=len(h), human_correct=int(h.sum()), human_share=round(float(h.mean()), 3), interval=[round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])], automatic_correct=int(a.sum()), agree=int((h == a).sum()),
           human_yes_automatic_wrong=[r["id"] for r, x, y in zip(rows, h, a) if x and not y], human_no_automatic_correct=[r["id"] for r, x, y in zip(rows, h, a) if y and not x], scores=score)
print({k: v for k, v in out.items() if k != "scores"}); (R / "human_scores.json").write_text(json.dumps(out, indent=1))
