"""The app. Start: streamlit run app.py   Tabs: ask a question, compare search methods, documents (upload), contradictions."""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from investigator import config
from investigator.contradictions import number_report
from investigator.investigate import Investigator, fact_sentence, to_text
from investigator.retrieval import Retriever

st.set_page_config(page_title="Document investigator", layout="wide")


@st.cache_resource(show_spinner="Loading models and index ...")
def system():
    I = Investigator(); I.ask("What were UK emissions in 2020?"); I._rank("warm up", [dict(text="warm up")]); return I


@st.cache_resource(show_spinner="Loading the answer model ...")
def writer():
    from investigator.generate import Writer
    return Writer()


I = system(); store = I.store
st.title("Document investigator")
st.caption(f"{len(store.docs())} documents about UK greenhouse gas emissions and climate policy. Every statement shows its source.")
ask_tab, compare_tab, docs_tab, conflict_tab = st.tabs(["Ask", "Compare search methods", "Documents", "Contradictions"])
WORDS = {"revision": "Revision", "different_scope": "Different definition", "genuine": "Genuine conflict", "unsure": "Cannot be decided", "different_period": "Different period", "different_entity": "Different place or sector", "different_terminology": "Different terms"}


# Example questions: one click fills in the question, sets the standard settings and starts. The answer is always calculated live.
EXAMPLES = {"Search and check": [("Change 2020 to 2023", "How much did UK emissions change between 2020 and 2023?"),
                                 ("Final figure 2018", "What was the final figure for UK greenhouse gas emissions in 2018?"),
                                 ("Who is responsible?", "Who is responsible for R2023-037?"),
                                 ("Recommendation and reply", "What did the CCC recommend about heat pumps and how did the government reply?"),
                                 ("Contradictions 2022", "Do the documents contradict each other about UK emissions in 2022?"),
                                 ("Not in the documents", "What were the greenhouse gas emissions of Germany in 2022?")],
            "With the language model (Qwen, 15 to 30 seconds)": [("Why did electricity emissions fall?", "Why did emissions from electricity supply fall?"),
                                 ("Why did emissions fall in 2020?", "Why did emissions fall in 2020?"),
                                 ("Why are estimates revised?", "Why are provisional emission estimates revised later?"),
                                 ("How are emissions calculated?", "How does the UK government calculate greenhouse gas emissions?")]}
for name, value in (("q", ""), ("mode", "auto"), ("k", config.TOP_K), ("multi", True), ("llm", False)): st.session_state.setdefault(name, value)


def use_example(question, llm):
    st.session_state.update(q=question, mode="auto", k=config.TOP_K, multi=True, llm=llm, run=True)


def cite(s):
    link = f" · [web page]({s['source_page']})" if s.get("source_page") else ""
    return f"{s['title']} ({s['published'] or 'no date'}), {s['locator']}{link}"


with ask_tab:
    for i, (group, items) in enumerate(EXAMPLES.items()):
        st.caption("Example questions: " + group)
        for col, (label, question) in zip(st.columns(len(items)), items): col.button(label, key="example: " + question, help=question, on_click=use_example, args=(question, i == 1), width="stretch")
    with st.form("ask"):
        q = st.text_input("Your question", placeholder="How much did UK emissions change between 2020 and 2023?", key="q")
        c1, c2, c3, c4 = st.columns(4)
        mode = c1.selectbox("Search method", Retriever.MODES, help="auto: the router picks the methods from the question", key="mode")
        k = c2.slider("Passages per search", 3, 20, key="k")
        multi = c3.checkbox("Split into smaller questions", key="multi"); llm = c4.checkbox("Let a small language model write explanations", help="Slower. Used for open questions (why, how). Every sentence it writes is checked against the sources.", key="llm")
        go = st.form_submit_button("Investigate", type="primary")
    if (st.session_state.pop("run", False) or go) and q.strip():
        calls = []                                                    # what the language model wrote, before the check
        def write(question, hits): calls.append(writer()(question, hits)); return calls[-1]
        with st.spinner("Searching and checking ..."): st.session_state.res = {**I.ask(q.strip(), mode=mode, k=k, decompose=multi, llm=write if llm else None), "written": calls if llm else None}
    if res := st.session_state.get("res"):
        {"answer": st.success, "partial answer": st.warning, "abstain": st.error}[res["decision"]]({"answer": "Answered from the documents.", "partial answer": "Only a part could be answered.", "abstain": "The documents do not answer this question."}[res["decision"]] + f" ({res['seconds']} s)")
        left, right = st.columns([3, 2])
        with left:
            if res["inferences"]:
                st.subheader("Conclusion"); st.caption("Our own calculation or comparison, not a quote.")
                for x in res["inferences"]: st.markdown("- " + x["text"])
            if res["supported"]:
                st.subheader("Supported facts")
                for x in res["supported"]:
                    st.markdown("- " + x["claim"].replace("$", "\\$")); st.caption(" | ".join(cite(s) for s in x["sources"]))
            if res["conflicts"]:
                st.subheader("Conflicting evidence")
                for x in res["conflicts"]:
                    with st.expander(f"{WORDS.get(x['verdict'], x['verdict'])}: {x['why']}"):
                        for side, s in zip((x["a"], x["b"]), x["sources"]): st.markdown(side); st.caption(cite(s))
            if res["missing"]: st.subheader("Missing information"); st.markdown("\n".join("- " + x for x in res["missing"]))
            if res["uncertainty"]: st.subheader("Uncertainty"); st.markdown("\n".join("- " + x for x in res["uncertainty"]))
            st.download_button("Download the answer", to_text(res), "answer.txt")
        with right:
            st.subheader("How it was found")
            st.markdown(f"Kind of question: **{res['intent']}** ({res['intent_confidence']:.0%} sure)  \nSearch: **{', '.join(res['router']['retrievers']) if mode == 'auto' else mode}**, because it {'; '.join(res['router']['reasons'])}")
            if (calls := res.get("written")) is not None:
                wrote = [s for c in calls for s in c]; kept = sum(x["claim"] in wrote for x in res["supported"])
                st.markdown("Language model: " + (f"wrote **{len(wrote)}** sentence(s), **{kept}** passed the check" + ("" if kept else ", so the answer quotes the documents") if calls else "**not needed**, this kind of question is answered without it"))
            for i, s in enumerate(res["steps"], 1):
                with st.expander(f"{i}. {s['question']} ({'found' if s['found'] else 'not found'})", expanded=False):
                    st.caption("Tried: " + " → ".join(s["tries"]))
                    for h in s["hits"][:k]: st.markdown(f"**{h['title']}**, {h['locator']}"); st.caption("found by " + ", ".join(f"{n} (rank {r})" for n, r in h.get("ranks", {}).items())); st.text(h["text"][:700])
            if res["rejected"]:
                with st.expander(f"{len(res['rejected'])} statement(s) removed by the check"):
                    for x in res["rejected"]: st.markdown("- " + x["claim"]); st.caption("; ".join(x["check"]["reasons"]))

with compare_tab:
    q2 = st.text_input("Question to compare", "Who is responsible for R2023-037?"); modes = st.multiselect("Methods", Retriever.MODES, ["auto", "bm25", "dense", "hybrid"])
    if st.button("Compare") and q2.strip() and modes:
        for col, m in zip(st.columns(len(modes)), modes):
            plan, hits = I.r.search(q2, 5, m)
            with col:
                st.markdown(f"**{m}**" + (f"  \n{', '.join(plan.retrievers)}" if m == "auto" else ""))
                if not hits: st.caption("nothing found")
                for i, h in enumerate(hits, 1): st.markdown(f"{i}. {h['title']}, {h['locator']}"); st.caption(h["text"][:220] + " ...")

with docs_tab:
    up = st.file_uploader("Add documents (nothing is rebuilt, only the new file is read)", type=["pdf", "html", "htm", "xlsx", "docx", "txt"], accept_multiple_files=True)
    if st.button("Add to the index", disabled=not up):
        folder = config.DATA / "uploads"; folder.mkdir(exist_ok=True)
        for f in up:
            path = folder / Path(f.name).name; path.write_bytes(f.getvalue())
            try:
                with st.spinner(f"Reading {f.name} ..."): r = store.add_document(path)
                if r["status"] == "exact duplicate": st.warning(f"{f.name}: the same file is already stored as '{r['duplicate_of']}'. Not added.")
                else: st.success(f"{f.name}: {r['status']}" + (f" of '{r['duplicate_of']}' ({r['similarity']:.0%} similar)" if r["duplicate_of"] else "") + f". Type: {r['family'].replace('_', ' ')} ({r['family_confidence']:.0%} sure), {r['chunks']} passages, {r['facts']} number facts, {r['seconds']:.1f} s")
            except Exception as e: st.error(f"{f.name} could not be read: {e}")
    st.dataframe(pd.DataFrame([dict(title=d["title"], type=d["family"].replace("_", " "), published=d["published"], format=d["format"], passages=d["n_chunks"], near_duplicate_of=d["near_duplicate_of"], added=d["added"]) for d in store.docs().values()]), hide_index=True, width="stretch")

with conflict_tab:
    years = [r[0] for r in store.db.execute("SELECT DISTINCT year FROM facts WHERE metric='total' AND gas='GHG' ORDER BY year DESC")]
    places = [r[0] for r in store.db.execute("SELECT entity FROM facts WHERE metric='total' GROUP BY entity ORDER BY COUNT(*) DESC")]
    c1, c2 = st.columns(2); y, place = c1.selectbox("Year", years), c2.selectbox("Place", places)
    groups, pairs = number_report(store, place, "total", y)
    st.markdown(f"**{len(groups)} values** for total greenhouse gas emissions, {place}, {y}")
    if groups: st.dataframe(pd.DataFrame([dict(value=g["value"], definition=g["scope"], published=g["published"], document=g["title"], place=g["locator"], written_in=f"{len(g['sources'])} place(s)") for g in groups]), hide_index=True, width="stretch")
    for p in pairs: st.markdown(f"- **{WORDS.get(p['verdict'], p['verdict'])}**: {p['a']['value']:g} against {p['b']['value']:g}. {p['why']}")
