"""Draws the charts of the report from the result files. Usage: python scripts/20_charts.py   -> results/figures/*.png

Only measured numbers are drawn; nothing is typed in by hand. Scores of the full system come from the automatic scoring.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from investigator.config import ROOT

R, FIG = ROOT / "results", ROOT / "results" / "figures"; FIG.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, INK, SOFT, LINE = "#257de0", "#f47230", "#b4b4b4", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": LINE, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True, "grid.color": LINE, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 200, "legend.frameon": False})
load = lambda f: json.loads((R / f).read_text(encoding="utf-8"))


def boot(x, n=5000):
    x, rng = np.array(x, float), np.random.default_rng(0); return np.percentile(x[rng.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


def save(fig, name): fig.savefig(FIG / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("saved", name)


def systems():
    d = load("test_results.json"); names = {"full system": "Full system", "hybrid, no router": "Both searches, no router", "word search only": "Word search only", "meaning search only": "Meaning search only", "without searching again": "Without searching again",
                                            "without splitting the question": "Without splitting the question", "basic RAG (one hybrid search, quote best sentences)": "Basic RAG, quoted sentences"}
    rows = [(v, [r["correct"] for r in d["answers"][k]["rows"]]) for k, v in names.items()] + [("Basic RAG, language model", [r["correct"] for r in d["language_model_rag"]["rows"]])]
    rows.sort(key=lambda r: (np.mean(r[1]), r[0] == "Full system")); fig, ax = plt.subplots(figsize=(7, 3.7))
    for i, (n, x) in enumerate(rows):
        m, (lo, hi) = np.mean(x), boot(x); ax.barh(i, m, 0.58, color=BLUE if n == "Full system" else GREY); ax.plot([lo, hi], [i, i], color=INK, lw=1.2, solid_capstyle="butt"); ax.text(hi + 0.015, i, f"{m:.0%}", va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.grid(axis="y", visible=False); ax.tick_params(length=0)
    ax.set_title(f"Correct answers on {len(rows[0][1])} test questions"); ax.set_xlabel("Share of correct answers (automatic scoring). Black line: 95% bootstrap interval"); save(fig, "1_systems.png")


def kinds():
    d = load("test_results.json")["answers"]; a, b = d["full system"]["by_kind"], d["basic RAG (one hybrid search, quote best sentences)"]["by_kind"]
    label = {"number": "Number", "comparison": "Comparison", "conflict": "Conflict", "chain": "Recommendation and reply", "relation": "Relation", "explain": "Explanation", "not in the documents": "Not in the documents"}
    order = sorted(a, key=lambda k: a[k][0]); fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, k in enumerate(order): ax.plot([b[k][0], a[k][0]], [i, i], color=LINE, lw=3, zorder=1)
    ax.scatter([b[k][0] for k in order], range(len(order)), s=62, color=ORANGE, edgecolor="white", lw=1.5, zorder=3, label="Basic RAG"); ax.scatter([a[k][0] for k in order], range(len(order)), s=62, color=BLUE, edgecolor="white", lw=1.5, zorder=4, label="Full system")
    ax.set_yticks(range(len(order)), [f"{label[k]} ({a[k][1]})" for k in order]); ax.set_xlim(-0.04, 1.04); ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.grid(axis="y", visible=False); ax.tick_params(length=0)
    ax.set_title("Correct answers by kind of question", pad=26); ax.set_xlabel("Share of correct answers. In brackets: number of questions"); ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.2); save(fig, "2_question_kinds.png")


def settings():
    d = load("experiments.json"); fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    k = [r["k"] for r in d["retrieval_depth"]]; c = [r for r in d["chunk_size"] if r["overlap"] == 1]
    for ax, x, rows, mode, title, xl in ((axes[0], k, d["retrieval_depth"], "auto", "Passages per search", "Number of passages (router)"), (axes[1], [r["words"] for r in c], c, "hybrid", "Passage length", "Words per passage (hybrid, 1,280 words to read)")):
        for key, color, name in (("tuning", BLUE, "24 tuning questions"), ("automatic", ORANGE, "120 automatic questions")): ax.plot(x, [r[mode][key]["hit"] for r in rows], color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=name, clip_on=False, zorder=3)
        ax.axvline({"auto": 8, "hybrid": 160}[mode], color=SOFT, lw=1.2, ls=(0, (6, 4)), zorder=1); ax.text({"auto": 8.4, "hybrid": 165}[mode], 0.04, "chosen", color=SOFT, fontsize=9); ax.set_xticks([1, 3, 5, 8, 12, 20] if mode == "auto" else x); ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_title(title); ax.set_xlabel(xl); ax.tick_params(length=0)
    axes[0].set_ylabel("Right passage found"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.06, -0.09), ncol=2); fig.tight_layout(); save(fig, "3_settings.png")


def nli():
    d = load("nli.json"); rows = [("Always the same answer", [d["majority"]["test"]["macro_f1"]]), ("TF-IDF, claim only", [d["tfidf_claim_only"]["test"]["macro_f1"]]), ("TF-IDF, claim and evidence", [d["tfidf_claim_evidence"]["test"]["macro_f1"]])]
    ready = [v for k, v in d.items() if "ready" in k.lower() or "zero" in k.lower() or "not_tuned" in k.lower()]; rows += [("DistilRoBERTa, not fine-tuned", [ready[0]["test"]["macro_f1"]])] if ready else []
    rows += [("DistilBERT, fine-tuned", [d["distilbert_finetuned_seed0"]["test"]["macro_f1"]]), ("DistilRoBERTa, fine-tuned (3 runs)", [v["test"]["macro_f1"] for k, v in d.items() if "transfer" in k])]
    rows.sort(key=lambda r: np.mean(r[1])); fig, ax = plt.subplots(figsize=(7, 2.9))
    for i, (n, x) in enumerate(rows): ax.barh(i, np.mean(x), 0.58, color=BLUE if len(x) > 1 else GREY); ax.text(max(x) + 0.015, i, f"{np.mean(x):.2f}", va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_xlim(0, 0.8); ax.grid(axis="y", visible=False); ax.tick_params(length=0); ax.set_title("Does the evidence support or refute the claim?"); ax.set_xlabel("Macro-F1 on 277 test pairs of SciFact"); save(fig, "4_nli.png")


for f in (systems, kinds, settings, nli): f()
