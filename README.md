# Document investigator

Answers questions about UK greenhouse gas emissions from 31 official documents. It splits a question into steps, shows the source of every statement, explains why sources differ, and refuses to answer when the evidence is missing.

The full description with all results is in [docs/report.md](docs/report.md).

## Start the app

Get the code:

```bash
git clone https://github.com/HrithikWadile/NLP_exam.git
cd NLP_exam
```

**The fine-tuned transformer is too large for the repository.** Download `NLP_exam_model.zip` from the [v1.0 release](https://github.com/HrithikWadile/NLP_exam/releases/tag/v1.0) and extract it into the `models/` folder (create the folder if it is missing), so that the folder `models/nli_transfer_seed0/` exists. Without this file you can train the model again (step 4 below).

You need Python 3.12 and about 5 GB of free disk space. A graphics card is not needed.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

I only tested the system on Windows 11.

Run every command in this folder. The app opens in the browser. The first start needs the internet, because it downloads the public models from Hugging Face. Later it works offline.

These files must be there. If one is missing, see "Build everything again":

| File | Content |
|---|---|
| `data/index.sqlite` | the index of the 31 documents |
| `data/doc_classifier.joblib` | the document classifier, used for uploads |
| `models/nli_transfer_seed0/` | the fine-tuned transformer (317 MB) |

## Use the app

| Tab | What you can do |
|---|---|
| **Ask** | Ask a question. You see the facts with sources, conflicting evidence, own calculations, missing information, uncertainty, and the passages of each step |
| **Compare search methods** | See the results of several search methods next to each other |
| **Documents** | Upload PDF, HTML, Excel, Word or text files. Only the new file is read |
| **Contradictions** | See all values for one place and year, and why they differ |

Questions to try:

- `How much did UK emissions change between 2020 and 2023?`
- `What was the provisional figure for UK greenhouse gas emissions in 2021?`
- `Who is responsible for R2023-037?`
- `What were UK greenhouse gas emissions in 1950?` (the system should refuse)

An upload changes `data/index.sqlite`. Make a copy of this file first if you want to go back.

**Known weak points:** contradictions between texts are often missed, and possible refusals by the government are often wrong, so read both quotes. The system sometimes answers when it should refuse.

## Models

| Purpose | Model |
|---|---|
| Sentence vectors, kind of question | `sentence-transformers/all-MiniLM-L6-v2` |
| Relevance of a passage | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Support or contradiction | `cross-encoder/nli-distilroberta-base`, fine-tuned on SciFact |
| Optional answer text | `Qwen/Qwen2.5-0.5B-Instruct` |

The main settings are in [investigator/config.py](investigator/config.py). The reasons for them are in section 4 of the report.

## Tests

```powershell
.venv\Scripts\python tests\test_core.py
.venv\Scripts\python tests\test_contradictions.py
.venv\Scripts\python tests\test_repairs.py
```

## Build everything again

Times are from a laptop with a Ryzen 5 3550H, without using its graphics card.

| Step | Command | Time |
|---|---|---|
| 1. Download the documents | `python scripts/01_download_data.py` | depends on the connection |
| 2. Train the document classifier | `python scripts/04_download_pool.py`, then `python scripts/05_train_doc_classifier.py` | depends on the connection |
| 3. Build the index | `python scripts/06_build_index.py` | about 25 min |
| 4. Fine-tune the transformer | `python scripts/10_finetune_nli.py transfer 0` | about 35 min |

Step 4 needs [SciFact](https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz). Put `corpus.jsonl`, `claims_train.jsonl` and `claims_dev.jsonl` into `data/scifact/`.

The publishers may change their files. `data/manifest.csv` contains the checksum of each file that I used.

To keep the submission small, these files are left out:

| Left out | How to get them |
|---|---|
| The five CCC progress reports (PDF, 129 MB). Their text is in the index | step 1 downloads only the missing files |
| The older documents that train the classifier (`data/pool/`) | step 2 |
| The temporary indexes of the experiments (`data/experiments/`) | `16_experiments.py` builds them |
| Three other fine-tuned models, only used for the comparison | `10_finetune_nli.py transfer 1`, `transfer 2` and `distilbert 0` |

## Repeat the measurements

| Result | Script | File in `results/` |
|---|---|---|
| Fine-tuning against baselines | `10_finetune_nli.py`, `11_compare_nli.py` | `nli.json`, `nli_comparison.json` |
| Check of statements | `13_test_verifier.py test` | `verifier_test.json` |
| Settings (about 2 hours) | `16_experiments.py all` | `experiments.json` |
| Final evaluation (about 25 min) | `17_evaluate.py all` | `test_results.json`, `test_answers.csv` |
| Contradictions | `18_test_contradictions.py` | `contradictions.json` |
| Refusals by the government | `19_refusal_check.py test` | `refusal_check.json` |
| Charts | `20_charts.py` | `figures/` |
| My own scores | `21_human_scores.py` | `human_scores.json` |

**Important:**

- The scripts overwrite the files in `results/`, and `17_evaluate.py` also overwrites my own scores in `test_answers.csv`. Copy the folder first.
- After the final evaluation I repaired three errors. **For the numbers in the report, use the code in `results/evaluated_code.zip`.** The current code gives a higher score, which is not a fair test result (see section 6 of the report).

## Folders

| Folder | Content |
|---|---|
| `investigator/` | the system |
| `scripts/` | download, training, experiments and evaluation, numbered in order |
| `tests/` | automatic tests |
| `data/eval/` | test questions with reference answers and sources, and my other manual checks |
| `data/contradiction_checklist.csv` | 13 labelled pairs of statements |
| `results/` | all measured results |
| `docs/` | report, plan and the log of AI use |

## Licences of the data

- **UK government documents:** Open Government Licence v3.0.
- **Climate Change Committee:** the 2022 to 2025 reports may be reproduced free of charge with acknowledgement. The 2026 report is under the Open Government Licence.
- **SciFact:** claims CC BY 4.0, abstracts ODC-By 1.0.
