"""One check per verdict of the number rules, with values from the documents. Run: python tests/test_contradictions.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from investigator.contradictions import compare_numbers, explained


def fact(value, family="final_statistics", published="2023-02-07", doc="d1", **kw):
    return dict(dict(entity="UK", metric="total", gas="GHG", year=2021, value=value, decimals=1, scope="territorial", doc_id=doc, title=doc, family=family,
                     publisher="CCC" if family.startswith("ccc") else "DESNZ", published=published), **kw)


OLD, NEW = fact(424.5, "provisional_statistics", "2022-03-31", "provisional_2021"), fact(426.5, doc="final_2021")
CASES = [("agree", fact(384, decimals=0), fact(384.2, doc="d2")),                                                            # only rounding
         ("revision", OLD, NEW),
         ("different_scope", NEW, fact(447, "ccc_progress_report", "2022-06", "ccc", scope="including aviation and shipping")),
         ("different_scope", NEW, fact(699, "consumption_statistics", "2026-06-30", "footprint", scope="consumption")),
         ("different_period", NEW, fact(406.2, doc="d2", year=2022)),
         ("different_terminology", NEW, fact(341.5, doc="d2", gas="CO2")),
         ("different_entity", NEW, fact(40, doc="d2", entity="Scotland")),
         ("genuine", NEW, fact(430.0, doc="d2")),                                                                            # same day, same thing, other value
         ("genuine", NEW, fact(430.0, doc="final_2021")),                                                                    # inside one document
         ("unsure", NEW, fact(447, "ccc_progress_report", "2022-06", "ccc", scope="not stated")),
         ("unsure", NEW, fact(430.0, doc="upload", published=None)),
         ("unsure", NEW, fact(430.0, "government_response", "2023-10-26", "reply", publisher="HMT"))]

if __name__ == "__main__":
    bad = 0
    for want, a, b in CASES:
        for x, y in ((a, b), (b, a)):                                 # the order of the two sources must not matter
            got = compare_numbers(x, y, [OLD, NEW])["verdict"]; bad += got != want
            if got != want: print("FAILED", want, "got", got, x["value"], y["value"])
    copied = compare_numbers(fact(424.5, "government_response", "2022-10-01", "reply"), NEW, [OLD, NEW]); bad += copied["verdict"] != "revision"     # a report that quotes the older release
    bad += explained("In 2021 emissions rose", "In 2023 emissions fell")[0] != "different_period"
    bad += explained("Emissions fell in England", "Emissions rose in Wales")[0] != "different_entity"
    bad += explained("Grants are sufficient", "Grants are not sufficient") is not None
    print("all passed" if not bad else f"{bad} failed"); sys.exit(bool(bad))
