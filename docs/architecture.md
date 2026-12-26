# Architecture

![Architecture of the investigator](architecture.png)

The system has two parts:

- **Part 1** builds the index **once**, in about 25 minutes.
- **Part 2** answers **every question**, in a few seconds.

Both parts use the same file, `data/index.sqlite`.

---

## Part 1: build the index (`scripts/06_build_index.py` → `store.add_document()`)

| Step | What happens | File | Why |
|---|---|---|---|
| 1 Read | PDF, HTML, XLSX, DOCX and TXT become text blocks with a locator ("p. 13", "sheet 1a row 8") | [readers.py](../investigator/readers.py) | Every answer can name its exact source |
| 2 Duplicate check | SHA-256 finds identical files. MinHash (128 hashes, 5-word shingles) finds near copies at similarity 0.80 or more | [duplicates.py](../investigator/duplicates.py) | The same report as PDF and as web page must not count as two sources |
| 3 Document type | TF-IDF + logistic regression. If it is less than 40% sure, the type is "unknown" | [classifier.py](../investigator/classifier.py) | The type decides what counts as official statistics and what counts as a revision |
| 4 Chunk | About 160 words per passage, 1 sentence overlap | [chunking.py](../investigator/chunking.py) | MiniLM reads at most about 190 words |
| 5 Embed | MiniLM-L6 gives 384 numbers per passage | [store.py](../investigator/store.py) | Meaning search finds "fell" for "decreased" |
| 6 Extract | spaCy + rules pull out number facts (value, place, sector, gas, year, scope) and relations (recommendation → owner → reply) | [extract.py](../investigator/extract.py) | Numbers are compared as data, because transformers compare numbers badly |
| 7 Save | Documents, passages, vectors, facts and relations go into one SQLite file, in one transaction | [store.py](../investigator/store.py) | A failed upload leaves nothing half-saved |

---

## Part 2: answer a question ([investigate.py](../investigator/investigate.py) → `ask()`)

| Step | What happens | File |
|---|---|---|
| A Kind of question | MiniLM vector + cue words + logistic regression. The 6 kinds are number, comparison, relation, chain, conflict and explain. If it is less than 50% sure and nothing is found, the question is tried again as explain | [intent.py](../investigator/intent.py) |
| B Router | Rules choose the searches: a year → temporal, an ID → exact, "who / responsible" → relation | [retrieval.py](../investigator/retrieval.py) `route()` |
| C Split | "Change 2020 to 2023" becomes value 2020 + value 2023 (without splitting 53%, with splitting 72%) | [investigate.py](../investigator/investigate.py) |
| D Search five ways | BM25 (written from scratch), dense (MiniLM), exact, temporal, fact / relation tables | [retrieval.py](../investigator/retrieval.py) |
| E Combine (RRF) | score = weight / (60 + rank). Exact, fact and relation search count double | [retrieval.py](../investigator/retrieval.py) `search()` |
| F Re-rank or refuse | The cross-encoder (ms-marco MiniLM) reads the question and the passage together. If the best score is below −2.5, the answer is "not found" | [investigate.py](../investigator/investigate.py) |
| G Build the answer | number / comparison → fact table. relation / chain → relation table. explain → Qwen2.5-0.5B (greedy, 3 passages). If nothing is found, the system searches again | [investigate.py](../investigator/investigate.py), [generate.py](../investigator/generate.py) |
| H Check every claim | 1) Every number, year and ID must be written in the source. 2) The fine-tuned NLI model (DistilRoBERTa) must say "supports". Otherwise the claim is rejected | [verify.py](../investigator/verify.py) |
| I Contradictions | Numbers: rules in a fixed order (place → gas → year → scope → rounding → date → revision). Text: the NLI model | [contradictions.py](../investigator/contradictions.py) |
| Output | Answer with the source of every sentence, what is missing, uncertainty, contradictions and every step. The app has 4 tabs: Ask, Compare, Contradictions, Documents | [app.py](../app.py) |

**Safety exits (the red arrows in the diagram):**

- refuse ("not found") at step F;
- reject a claim at step H;
- search again at step G.

---

## Trained and tuned once (`scripts/`)

| Script | What | Used in |
|---|---|---|
| 05 | Document classifier: TF-IDF + logistic regression, 84% correct on the test set | Step 3 |
| [intent.py](../investigator/intent.py) | Intent classifier, trained on 72 example questions (89% correct on the test questions, TF-IDF 80%) | A |
| 10 | Fine-tune NLI, DistilRoBERTa, 3 seeds: macro-F1 0.64 (ready-made model without fine-tuning 0.51) | H, I |
| 07 | Tune the search weights: structured weight ×2, MRR 0.76 → 0.82 | E |
| 14 | Tune the refusal threshold: −2.5 | F |
| 16 | Experiments: chunk size, HNSW against exact search | Step 4 |
| 17 | Final test on 60 questions: 72%; basic RAG 30% | all |

---

## Key settings ([config.py](../investigator/config.py))

| Setting | Value | Rebuild needed? |
|---|---|---|
| EMBEDDING_MODEL | all-MiniLM-L6-v2 | yes (about 25 min) |
| CHUNK_WORDS / CHUNK_OVERLAP | 160 / 1 | yes |
| TOP_K | 8 (also the slider in the app) | no |
| BM25_K1 / BM25_B | 1.5 / 0.75 | no |
| RRF_K | 60 | no |
| STRUCTURED_WEIGHT | 2 | no |
| RELEVANT (in investigate.py) | −2.5 | no |
| Language model (in generate.py) | Qwen/Qwen2.5-0.5B-Instruct | no |

## In one sentence

The system first builds a library: it reads, removes duplicates, labels, chunks and embeds the documents and extracts facts. Then, for each question, it decides the kind of question, searches five ways, refuses if nothing relevant is found, builds the answer from facts or with Qwen, checks every sentence with a fine-tuned NLI model, and explains why sources differ instead of just calling it a contradiction.
