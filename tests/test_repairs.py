"""Repairs made AFTER the final evaluation. The questions are new, none is a test question. Start: python tests/test_repairs.py"""
import shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from investigator import config
from investigator.investigate import Investigator
from investigator.store import Store

I = Investigator()


def value(question, *wanted):
    r = I.ask(question); text = " ".join(x["claim"] for x in r["supported"]); assert all(w in text for w in wanted), (question, text); return r


def test_year_without_data_is_refused():
    for q in ("What were total UK greenhouse gas emissions in 1950?", "How much CO2 did the UK emit in 1890?", "Why did emissions fall in 1972?", "What were UK emissions in 2090?"): assert I.ask(q)["decision"] == "abstain", q


def test_the_named_edition_is_used():
    value("What was the provisional figure for UK greenhouse gas emissions in 2021?", "424.5"); value("What do the final statistics say about UK greenhouse gas emissions in 2021?", "426.5")
    value("What total for UK greenhouse gas emissions in 2019 was given in the final statistics of February 2021?", "454.8"); value("What UK greenhouse gas total for 2023 was published in March 2024?", "384.2")
    assert value("What is the difference between the provisional and final UK greenhouse gas emissions for 2021?", "424.5", "426.5")["inferences"][0]["difference"] == 2.0


def test_without_an_edition_the_newest_value_is_used(): value("What were UK greenhouse gas emissions in 2021?", "422.2")


def test_a_relation_word_about_another_topic():
    """'score' must not lead to CCC scores when the question is about something else. Uses a copy of the index and an invented document."""
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(config.DB_PATH, Path(d) / "copy.sqlite"); store = Store(Path(d) / "copy.sqlite"); J = Investigator(store)
        (Path(d) / "translation_note.txt").write_text("Our translation system Velora was tested on news articles. Velora reached a BLEU score of 31.7 on the translation from Danish to Dutch. The training took four days on one computer.", encoding="utf-8")
        store.add_document(Path(d) / "translation_note.txt")
        r = J.ask("What BLEU score did Velora reach on the translation from Danish to Dutch?"); text = " ".join(x["claim"] for x in r["supported"]); store.db.close()
    assert "31.7" in text and "Climate Change Committee" not in text, text


def test_real_relation_questions_still_work(): value("Who is responsible for recommendation R2023-037?", "DfT")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"): f(); print("ok    ", name)
