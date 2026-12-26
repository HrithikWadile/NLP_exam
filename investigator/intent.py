"""What does the user want? Intent classification with a transformer: MiniLM sentence vector + a few visible cues + logistic regression.

A sentence vector mostly stores the TOPIC ('emissions in 2021'); the same topic occurs in every intent. The cues store the FORM of the question.

The vectors come from the same transformer as the dense search, so no second model is loaded. Only the small classifier on top is trained,
on the questions below (written by the AI assistant, none of them is a test question). Baseline: the same classifier on TF-IDF words.
"""
import re
from functools import lru_cache

import numpy as np

from .store import embed

TRAIN = {
"number": ["What were UK greenhouse gas emissions in 2020?", "How much CO2 did the UK emit in 2022?", "Total emissions 2019 final statistics", "What is the latest carbon footprint of the UK?", "How many million tonnes did domestic transport emit in 2023?",
           "Give me the territorial emissions for 2021", "What figure does the provisional release give for 2024?", "How high were emissions from agriculture in 2022?", "What value does the 2023 progress report state for UK emissions?", "Which total is reported for England's footprint?",
           "Emissions of the electricity supply sector in 2021", "What was the national total in 1990?"],
"comparison": ["How did UK emissions change between 2020 and 2022?", "Compare the emissions of 2019 and 2023", "By how much did total emissions fall from 2021 to 2024?", "Did transport emissions go up or down from 2020 to 2021?", "Is the footprint larger than the territorial total in 2023?",
               "What is the difference between the 2022 total with and without aviation and shipping?", "Which year had higher emissions, 2020 or 2021?", "Was industry or agriculture the larger emitter in 2022?", "How much lower were emissions in 2023 than in 1990?", "Difference between provisional and final figures for 2020",
               "Compare the emissions of residential buildings and waste in 2022", "How has the total developed since 2019?"],
"conflict": ["Do the sources disagree about emissions in 2021?", "Is there a contradiction between the CCC and the government on heat pumps?", "Why do two reports give different totals for 2022?", "Are the provisional and final figures consistent?", "Do the documents contradict each other on airport expansion?",
             "Is the difference between 447 and 426.5 a real conflict?", "Which statements about oil and gas conflict?", "Does the government's view contradict the committee's view on planning?", "Are there inconsistent numbers for 2020?", "Do all sources agree on the total for 2023?",
             "Why does the progress report show a higher number than the statistics?", "Is there conflicting evidence on tree planting?"],
"chain": ["What did the CCC recommend about peatland and how did the government respond?", "How did the government answer recommendation R2023-110?", "Was the recommendation on heat pumps accepted by the government?", "What was recommended on aviation demand and what was the reply?", "Follow recommendation R2022-100 from the report to the government response",
          "Did the government accept the advice on public engagement?", "What did the committee ask for on electricity prices and what did ministers say?", "How did ministers react to the recommendation on speed limits?", "What happened to the recommendation about waste incineration?", "Recommendation on farming: what was asked and what did the government do about it?",
          "How was the recommendation on hydrogen answered and scored?", "What is the government's reply to the CCC's advice on skills?"],
"relation": ["Who is responsible for recommendation R2023-044?", "Which department is responsible for peat regulation?", "What score did the CCC give to R2025-010?", "How was progress on skills rated?", "Which organisation publishes the carbon footprint?", "Who leads on building standards?",
             "Which recommendations is Defra responsible for?", "Who published the methodology?", "Which department must act on public charging?", "How did the committee score the progress on planning?", "Which body is in charge of the energy advice service?", "Who compiles the greenhouse gas inventory?"],
"explain": ["Why did emissions fall in 2020?", "What are the barriers to heat pumps?", "How are provisional estimates calculated?", "What does territorial emissions mean?", "Explain the role of peatland in emissions", "What is the Boiler Upgrade Scheme?", "Why are the figures revised every year?", "What risks does the committee see for industry?",
            "How can agriculture reduce emissions?", "What does the report say about electric cars?", "What is the purpose of a carbon budget?", "Which measures does the government plan for aviation?"]
}
LABELS = list(TRAIN)
X = [q for qs in TRAIN.values() for q in qs]
Y = np.array([l for l, qs in TRAIN.items() for _ in qs])


CUES = [r"\b(compar|differen|between|chang|higher|lower|larger|smaller|more than|less than|fall|fell|rise|rose|grow|grew|developed|versus|vs)", r"\b(contradict|conflict|disagree|agree|consistent|inconsisten|discrepan)", r"\brecommend|\badvice\b|\bR20\d\d-\d{3}",
        r"\b(respon[ds]\w*|repl(y|ied)|react|accept|answered|say|said)\b(?<!responsible)", r"\b(who|which (department|organi[sz]ation|body|ministry)|responsible|in charge|leads?)\b", r"\bscor|\brated?\b", r"^(why|how (is|are|can|do|does)|explain|what (is|are|does|risks|measures))\b", r"\b(how (much|many|high)|total|figure|value|million tonnes|MtCO2e?)\b"]


def features(questions):
    cues = np.array([[bool(re.search(c, q, re.I)) for c in CUES] + [min(2, len(set(re.findall(r"\b(?:19|20)\d\d\b(?!-)", q))))] for q in questions], float)
    return np.hstack([embed(questions), 0.5 * cues])


def new_model():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=10, max_iter=2000)


@lru_cache(maxsize=1)
def _fitted():
    return new_model().fit(features(X), Y)


def predict(question):
    m = _fitted(); p = m.predict_proba(features([question]))[0]; i = int(p.argmax())
    return str(m.classes_[i]), float(p[i])
