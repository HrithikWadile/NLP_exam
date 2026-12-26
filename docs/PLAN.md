# Plan (deadline 14 December 2026, one person)

Question the system answers: **What do official UK sources say about UK emissions, and why do they differ?**

## Architecture

```
files (PDF, HTML, XLSX; uploads) -> read + clean -> duplicate check -> classify -> chunk + metadata
      -> entities + relations + number facts -> SQLite + indexes   (only new files are processed)

question -> intent + split into sub-questions -> choose retrieval -> evidence
      -> compare claims (rules for numbers, transformer for text) -> answer
      -> verifier: supported? complete?  -> yes: answer | no: search again | still no: abstain
```

## Decisions

| Exam part | Choice | Why | Baseline / comparison |
|---|---|---|---|
| A formats | PDF, HTML, XLSX | All three exist in the official sources | - |
| A classification | TF-IDF + logistic regression | Few documents, trains in seconds | Majority class |
| A duplicates | SHA-256 (exact), word shingles + Jaccard (near) | Yearly releases reuse wording | - |
| A entities, relations | spaCy + own rules (gas, sector, year, unit) | Standard models are not trained on units like "MtCO2e" | spaCy without rules |
| B retrieval | BM25 **from scratch**, dense (MiniLM), relation search, time filter | Exact words, meaning, relations, dates | Each method alone |
| B selection | Router by question type, fused with RRF | Needs no tuned weights | Always-hybrid |
| C transformer tasks | Semantic similarity, contradiction detection (NLI), intent classification | Each one is used in the pipeline | - |
| C fine-tuning | DistilRoBERTa (already trained on general NLI) fine-tuned on SciFact (supports / refutes / not enough information). First plan was DistilBERT | Clearly best on the validation pairs; small enough for the CPU | TF-IDF + logistic regression, DistilBERT, the same model without fine-tuning |
| D multi-step | Split by year, source or entity; one search per part | Easy to explain and to test | Single search |
| E contradictions | Number facts (value, unit, year, scope, release date) compared by rules; text compared by NLI | Transformers compare numbers poorly | NLI without rules = **ablation** |
| F verifier | Number match + entailment score + coverage of sub-questions | Not an LLM judging itself | Tested on correct and deliberately corrupted claims |
| F answer text | Small open instruction model from Hugging Face, with a template answer as fallback | Runs locally | Template only |
| G experiments | Chunk size, top-k, 2 embedding models, 2 model sizes, exact vs approximate (HNSW) index, context length, latency | Required by the exam | Table and charts |
| App | Streamlit | Upload, ask, inspect evidence, compare methods | - |

## Rules for honest results

- Real and planted contradictions are labelled and **scored separately**.
- Every reference answer names the release it comes from ("as of").
- PDF, HTML and XLSX versions of one release count as one source.
- Tuning questions and the 50+ test questions are in separate files. Test questions are never used for tuning.
- Training and test pairs are split by document family.

## Schedule

| When | Build (AI-assisted) | Only you can do |
|---|---|---|
| Sat 12 evening | Part A, BM25 from scratch, dense, router | Confirm the contradiction checklist |
| Sun 13 morning | Fine-tuning, contradiction engine, verifier | Check test questions 1-30 |
| Sun 13 afternoon | Multi-step, answers, app | Check test questions 31-55 |
| Sun 13 evening | All experiments, ablation, failure analysis | Read the results, ask questions |
| Mon 14 morning | Report draft, README, requirements | Rewrite the report in your own words, complete the AI log |
| Mon 14 midday | Bug fixes only | Practise the defence, submit |

## If time runs out, cut in this order

1. Larger pool of extra documents
2. App styling
3. Number of settings tested per experiment

Never cut: 50+ checked questions, fine-tuning with a baseline, the verifier test, the ablation.
