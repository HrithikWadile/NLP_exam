"""From which cross-encoder score does a passage count as an answer? Chosen on TUNING questions only:
24 questions that the documents answer (scripts/07) and 14 that they do not answer (below, not part of the test questions)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from investigator.config import DATA, ROOT
from investigator.investigate import Investigator

NOT_IN_DOCS = ["What is the population of elephants in Kenya?", "Who wrote the novel Great Expectations?", "What is the boiling point of copper?", "How many employees does the Met Office have?", "What was the price of a litre of petrol in London in 2010?",
               "Which party won the general election in 2019?", "How do I bake sourdough bread?", "What is the budget of the British army?", "What did the CCC recommend about video games?", "How many penguins live in Antarctica?",
               "What is the government's policy on school uniforms?", "When was the Eiffel Tower built?", "What does the report say about dental care?", "How many people visited the British Museum in 2022?"]
I = Investigator(); yes = [q["question"] for q in json.loads((DATA / "eval" / "tuning_queries.json").read_text(encoding="utf-8"))]
def best(q):
    _, h = I.r.search(q, 8); h = I._rank(q, h); return h[0]["relevance"], bool(I._absent(q, h[:4]))
a, b = [(q, *best(q)) for q in yes], [(q, *best(q)) for q in NOT_IN_DOCS]
print("lowest scores of answerable questions:"); [print(f"  {s:6.2f} absent={m} {q}") for q, s, m in sorted(a, key=lambda x: x[1])[:9]]
print("highest scores of unanswerable questions:"); [print(f"  {s:6.2f} absent={m} {q}") for q, s, m in sorted(b, key=lambda x: -x[1])[:9]]
out = []
for t in np.arange(-4, 4.1, 0.5):
    keep, stop = np.mean([s >= t and not m for _, s, m in a]), np.mean([s < t or m for _, s, m in b]); out.append(dict(threshold=float(t), answered=round(float(keep), 3), refused=round(float(stop), 3)))
    print(f"threshold {t:5.1f}  answerable kept {keep:.2f}  unanswerable refused {stop:.2f}  mean {(keep + stop) / 2:.3f}")
(ROOT / "results" / "tuning_abstention.json").write_text(json.dumps(out, indent=1))
