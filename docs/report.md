# Intelligent Multi-Document Investigation System

Hrithik Ramesh Wadile · Matriculation number 100008322

**What do official UK sources say about greenhouse gas emissions, and why do they differ?**

## Summary

The system reads 31 official documents about UK greenhouse gas emissions (PDF, HTML and Excel) and answers questions with sources. It splits a question into steps, searches evidence for each step, explains differences between sources, checks its statements, and refuses to answer if the evidence is missing.

On 60 human-checked test questions it answered **72%** correctly (95% interval 60–83%, automatic scoring). A basic RAG system on the same documents reached 30%. Splitting the question into steps brought the largest gain: without it, the result fell to 53%.

Three parts did not work well, and I report them openly:

- The automatic choice of search methods found more evidence, but it did not give more correct answers than simpler searches.
- The system refused only 3 of 6 questions that the documents cannot answer.
- Contradictions between texts are not recognised reliably. The transformer found only 1 of 8, and the list of refusal phrases was wrong in 7 of 8 cases on new text.

I also scored all 60 answers myself and found 44 correct (73%, interval 62–85%). My scores and the automatic ones agree for 57 of the 60 answers.

## 1. Data

| Family | Files | Source |
|---|---|---|
| Provisional emission statistics | 7 | UK government departments |
| Final emission statistics | 6 | UK government departments |
| Data tables (Excel) | 2 | UK government departments |
| Methodology notes | 2 | UK government departments |
| Carbon footprint (consumption) | 1 | Defra |
| Progress reports | 5 | Climate Change Committee (CCC) |
| Scores of recommendations (Excel) | 4 | CCC |
| Government replies to the CCC | 4 | UK government |

I chose this collection because the same quantity is published again and again. UK emissions in 2022, for example, appear with several values. Some differences are revisions and some come from another definition, so the system has to find the reason for a difference, not only the difference.

The government documents are under the Open Government Licence v3.0. The CCC reports from 2022 to 2025 allow reproduction free of charge with acknowledgement. `data/manifest.csv` stores the web address, date, licence note and checksum of each file, and `scripts/01_download_data.py` downloads them again. E-mail addresses and phone numbers are removed when a file is read.

## 2. How the system works

```
file -> read and clean -> duplicate check -> classify -> split into passages
     -> entities, relations, number facts -> SQLite index

question -> kind of question -> smaller questions -> search for each step
         -> compare sources -> check every statement -> answer, search again, or refuse
```

### 2.1 Document processing

- **Passages:** about 160 words, whole sentences, one sentence overlap. One Excel row is one passage. A new recommendation ID always starts a new passage, so the recommendation and its text stay together.
- **Text form:** lower-case word lists for the word search and sentence vectors (all-MiniLM-L6-v2, 384 numbers) for the meaning search. Numbers and IDs such as `R2023-044` are kept, because many questions depend on them.
- **Duplicates:** identical files are found with SHA-256. Near-duplicates are found with MinHash over groups of five words, written from scratch. In a test, the web version of an indexed PDF was recognised with a similarity of 0.89, and an identical file was refused.
- **Classification:** TF-IDF with logistic regression, trained on 44 older documents and tested on the 31 documents of the collection: 84% correct, macro-F1 0.71. All four score sheets were classified wrongly, because the training set has only one example of them. For the 31 documents the system uses the family from the manifest; the classifier is used for uploads.
- **Entities and relations:** spaCy for organisations, places and laws, and own rules for sectors, gases, policies, IDs and quantities. The index holds 4,491 relations, for example *DESNZ – RESPONSIBLE_FOR – R2023-096*. I did not measure the quality of the relations separately.
- **Number facts:** each number is stored with place, sector, gas, year, scope and release date. I checked a random sample of 35 facts by hand: **31 were completely correct (89%)**. Two errors had the same cause: emissions from international aviation and shipping bunkers were labelled "territorial". One fact gave the total of two sectors to one sector, and one pointed to the wrong section.
- **Adding documents:** a new document only adds its own rows. A test confirms that the old rows stay the same and that the result equals a full build.

### 2.2 Search

| Method | Good for |
|---|---|
| Word search (BM25, from scratch) | exact words |
| Meaning search (MiniLM vectors) | other words with the same meaning |
| Exact search | IDs, numbers, quoted phrases |
| Time search | documents or text of a given year |
| Relation search | who is responsible, who recommended what |
| Fact search | a number with place, year and scope |

**BM25.** For a question *Q* and a passage *D*:

$$score(D,Q)=\sum_{t\in Q} idf(t)\cdot\frac{tf(t,D)\,(k_1+1)}{tf(t,D)+k_1\left(1-b+b\,\frac{|D|}{avgdl}\right)} \qquad idf(t)=\ln\left(1+\frac{N-df(t)+0.5}{df(t)+0.5}\right)$$

- *tf* is how often the word is in the passage. Its effect has an upper limit, so the tenth repetition adds almost nothing.
- *idf* gives rare words more weight.
- *|D| / avgdl* corrects for length, because long passages contain more words by chance.
- I use k₁ = 1.5 and b = 0.75. A test compares the code with a calculation by hand.

**Router.** Word search and meaning search always run. Visible features of the question switch on the others: an ID switches on exact search, a year switches on time search and, if a quantity is asked, fact search, and words such as "responsible" switch on relation search.

**Combination.** Scores of different methods are not on the same scale, so only ranks are used (reciprocal rank fusion): each method adds *w / (60 + rank)*. Exact, relation and fact search have weight 2, the others weight 1.

### 2.3 Several steps

A small classifier recognises six kinds of question. Each kind has its own plan:

- *"How much did emissions change between 2022 and 2025?"* Both years are looked up separately, then the difference is calculated.
- *"What did the CCC recommend on X and how did the government reply?"* Step 1 finds the ID of the recommendation. Step 2 needs this ID to find the reply and the later score.

The answer separates five things: supported facts, conflicting evidence, inferences, missing information and uncertainty. Every fact has a source with page, section or table row.

### 2.4 Differences between sources

**Numbers** are compared by rules, because language models compare numbers badly. The rules check place, sector, gas, year, scope, rounding and release date in this order. The first one that explains the gap is the reason. If none does, the result is "unsure" or "genuine contradiction".

**Texts** are compared by the fine-tuned transformer (section 3). Replies of the government are also checked for phrases of refusal, such as "do not agree" or "no plans".

### 2.5 Checking the answer

A statement counts as supported only if two checks agree:

1. Every number, year and ID of the statement is written in the source.
2. The fine-tuned transformer says that the source supports it.

If a part of the question stays open, the system searches again with other settings. If nothing relevant is found, it refuses to answer. The answer is therefore not checked by asking a language model whether it is correct.

A small language model (Qwen2.5-0.5B-Instruct) can write the answer text if the user wants. Without it, the system quotes its sources.

## 3. Transformers

| Task | Model | Baseline |
|---|---|---|
| Meaning of sentences | all-MiniLM-L6-v2 | BM25 |
| Kind of question | MiniLM vectors, visible cues, logistic regression | TF-IDF |
| Support or contradiction | DistilRoBERTa, fine-tuned | TF-IDF, two other transformers |

**Fine-tuning.** I used SciFact, a data set of scientific claims with evidence. In its official split, 217 of 340 development pairs share an abstract with the training data. I therefore made a new split without shared abstracts or claims (817 training, 165 validation and 277 test pairs).

![Result of fine-tuning](../results/figures/4_nli.png)

Fine-tuning raised the macro-F1 of DistilRoBERTa from 0.51 to 0.65 (three runs: 0.64, 0.66, 0.65). The run in the system was chosen on the validation pairs. It is clearly better than TF-IDF (gap 0.13, 95% interval 0.04–0.22). DistilBERT, my first plan, is not clearly better than TF-IDF (gap 0.04, interval −0.05 to 0.13).

I chose DistilRoBERTa because it had already learned general inference and is small enough to train on the processor of a laptop.

**Kind of question.** On the test questions 89% were recognised correctly, against 80% with TF-IDF. The 72 training questions were written by AI.

## 4. Experiments for the settings

All settings were chosen on 24 tuning questions and 120 automatic questions. An automatic question is a random sentence of which half of the words were removed. The test questions were not used.

![Passages per search and passage length](../results/figures/3_settings.png)

| Question | Result | Decision |
|---|---|---|
| How many passages per search? | No gain on the tuning questions above 8 | 8 |
| How long is a passage? (hybrid search, always 1,280 words to read) | 80 words: 92% tuning / 97% automatic. 160 words: 88% / 83%. 320 words: 75% / 51% | 160, see below |
| Overlap? (160 words) | One sentence: 88% / 83%. None: 75% / 83% | One sentence |
| Which model for meaning search? (with router) | MiniLM 96% / 78%, bge-small 92% / 82%. bge-small needs 2.6 times longer to build | MiniLM |
| Exact or approximate search? | Exact: 1.5 ms. Approximate (HNSW, ef 100–200): 1.1–1.3 ms and loses 1–4% of the best 8 | Exact |
| Size of the answer model? (12 questions) | Key word in the answer: 135M and 360M parameters 10 of 12, 494M 12 of 12 | 494M |
| How much text for the answer model? | Supported sentences: 1 passage 92% (8 s), 3 passages 100% (12 s), 6 passages 86% (21 s) | 3 passages |

**Passage length is a compromise.** 80 words was better on the automatic questions. They look for one single sentence, which favours short passages. On the tuning questions the difference was one question. I kept 160 words because a change would have needed new thresholds and a new check of the passages I had already checked by hand. I did not have the time for this, so I cannot say that 160 is the best value.

**The experiments found an error in the router.** At first, one word such as "recommend" switched the meaning search off. The router then found only 63% of the automatic questions. Since both searches always run, it finds 78%. Plain hybrid search is still better on these questions (83%), but on the tuning questions the router wins (96% against 88%).

## 5. Evaluation

### 5.1 Method

AI drafted 63 questions with reference answers from random passages and tables. I checked each one against its source and rejected three, so 60 remain: 54 can be answered and 6 cannot. Code, settings, index and questions were fixed before the test, and their checksums are in `results/frozen_before_test.json`. The test was run once.

An answer is correct if it contains all required facts and, for conflict questions, the right reason. An unanswerable question is correct if the system refuses. This scoring is automatic, so that all systems are scored in the same way.

To check it, I scored the 60 answers of the full system myself: 44 are correct, the automatic scoring says 43. Both agree for 57 answers. Two answers were counted as wrong only because of their wording (Q31, Q56), and in one the automatic scoring missed a gap (Q35). At first I had scored Q53 and Q54 the other way round; I read both again and corrected them. The comparisons below use the automatic scores, because I only scored the full system by hand.

### 5.2 Does the system find the evidence?

54 answerable questions, one search with the original question, 8 passages:

| Search | Required passages found | First right passage (MRR) | Time |
|---|---|---|---|
| Word search | 60% | 0.42 | 62 ms |
| Meaning search | 44% | 0.34 | 47 ms |
| Both (hybrid) | 61% | 0.42 | 66 ms |
| **Router** | **81%** | **0.69** | 172 ms |

The router finds clearly more than hybrid search (gap 20 points, 95% interval 11–30). The gain comes mostly from questions about a year (69% against 43%).

### 5.3 Are the answers correct?

![Correct answers of all systems](../results/figures/1_systems.png)

| Compared with the full system | Correct | Difference | 95% interval |
|---|---|---|---|
| Without splitting the question | 32 of 60 | −18 points | −30 to −8 |
| Without searching again | 40 of 60 | −5 points | −13 to +2 |
| Meaning search only | 40 of 60 | −5 points | −12 to +2 |
| Word search only | 45 of 60 | +3 points | −3 to +10 |
| Hybrid search, no router | 45 of 60 | +3 points | −3 to +10 |
| Basic RAG, quoted sentences | 18 of 60 | −42 points | −57 to −25 |

The full system answered 43 of 60. A typical question takes 0.9 seconds, and 95% of them take less than 3.9 seconds, without the language model.

- **Splitting the question helps clearly.** Only here, and against basic RAG, does the interval exclude zero.
- **The router does not improve the answers,** although it finds more passages. A likely reason is that the steps of the system look numbers up directly in the fact table, so the first search matters less.
- **Basic RAG cannot explain conflicts,** so its 0 of 7 there is no surprise. Without these questions the result is 36 against 18 of 53.
- **Basic RAG with a language model** got 13 of 60. It invented an answer for 5 of the 6 unanswerable questions. My check rejected 4 of these 5 answers.

### 5.4 Which questions are difficult?

![Correct answers by kind of question](../results/figures/2_question_kinds.png)

For open explanations basic RAG is better (8 against 6 of 10). Three of my four wrong answers there come from a wrong guess about the kind of question.

**Do the answers need several passages?** For 27 questions with several required facts, I searched for one single passage that contains all of them. 21 questions have such a passage, 6 do not. The system answered 5 of these 6. My test set therefore contains fewer real multi-passage questions than I had planned.

### 5.5 Is the check reliable?

I tested the check alone, with 57 claims from 19 random passages. One third is correct, one third contains a planted error, and one third is not stated in the source. AI wrote the claims and I checked them.

| Method | Correct claims accepted | False claims stopped | Unstated claims stopped |
|---|---|---|---|
| Same words | 84% | 0% | 63% |
| Numbers only | 100% | 26% | 32% |
| Transformer only (ablation) | 89% | 63% | 89% |
| Model without fine-tuning, with numbers | 84% | 79% | 100% |
| **Both checks (used)** | **89%** | **79%** | **95%** |

One in five false claims still passes. The model without fine-tuning is about as good here (F1 0.82 against 0.83), so the gain on scientific claims did not carry over.

In the 60 test answers, the check rejected only 1 of 157 statements, because most of them are quotes or stored facts. The check matters more when the language model writes the text.

### 5.6 Are contradictions recognised?

I labelled 13 pairs of statements from the documents before the system saw them.

| | With rules | Transformer alone |
|---|---|---|
| Numbers (4) | 3 | 0 |
| Texts (9) | 2 | 2 |
| False alarms | 0 | 1 |

The rules for numbers work. For texts, the system found only **1 of 8 real contradictions**. Always answering "contradiction" would be right for 8 of the 13 pairs, so the text part is not good enough.

The model learned from scientific claims. In my documents one side asks for something ("create a delivery group") and the other side refuses ("not necessary"). The model sees this as "not enough information". Before this test I had used 24 easy examples written by AI, and all of them were right. They gave me a wrong picture.

**Refusals by the government.** The list of refusal phrases was written when I already knew the pairs above, so I tested it on new ones. Of 425 recommendations with a reply, I left out 101 that had been used or seen before. The system flags 8 of the other 324 as refusals. I labelled these 8 and 12 random others, in mixed order and without knowing the decision of the system.

| | Real refusal | No refusal |
|---|---|---|
| Flagged by the system (8) | 1 | 7 |
| Not flagged (12) | 4 | 8 |

The check does not work on new text. It reacts to words such as "will not" in sentences like "the minimum standards will not significantly change". Real refusals are often polite and contain none of the phrases, for example "a specific delivery plan would be duplicatory of this existing work". If 4 of 12 is typical, the system misses most refusals. With 20 pairs I cannot give an exact number.

This also puts the good result for conflict questions (7 of 7) into perspective: five of them are about numbers. The two about texts (Q26, Q27) use replies that were already known when the list of phrases was written, so they do not show that the check works on new text. The app now shows such hits only as a possible conflict.

## 6. Failure analysis

By my own scoring 16 of the 60 answers are wrong. The AI grouped them by cause.

| Cause | Questions | Example |
|---|---|---|
| Wrong edition | Q05, Q06, Q17 | Asked for the provisional value of 2022, the system gave the newest value. The right number appears only under "conflicting evidence" |
| Value missing or not confirmed | Q09, Q13, Q18, Q21 | Q13 compares two sectors, but only one value was found |
| Reply found, but the deciding part is missing | Q30, Q35, Q38 | Q35 gives the history of a consultation, but not that the standards will not be pursued in the short term |
| Wrong kind of question or wrong sentence | Q49, Q50, Q54 | Q49 asks about nitrous oxide and gets the UK total of 2025 |
| Did not refuse | Q58, Q61, Q62 | Asked about 1965, the system gave the number of 2025 |

The most serious error is Q58. The system only recognises years from 1980 on, so it ignored "1965" and answered as if no year had been given. A user could believe this answer.

**Repairs after the test.** I repaired three errors in the submitted version. Years without data are now noticed. If a question names an edition ("provisional", "final statistics of February 2022"), this edition is used. The third error appeared with an uploaded paper on another topic: a question about its "BLEU score" was answered with scores of the CCC, because the word "score" was enough. Now only passages that fit the question are used for this. `tests/test_repairs.py` checks this with new questions. As a check for side effects I ran the test questions again: Q05, Q06, Q17 and Q58 are now right, and no other result changed. **This is not a new test result,** because I knew these questions when I made the repairs. The result of this report stays 72%. The tested version of the code is in `results/evaluated_code.zip`.

The threshold for refusing had refused all 14 unanswerable tuning questions, but only 3 of 6 in the test. My tuning questions were probably too easy.

## 7. Limitations

- **Small test.** With 60 questions, differences of a few points are not reliable.
- **AI wrote the first version of questions, claims and training questions.** I checked the test material, but the questions may still suit the system.
- **One topic and one language.** The rules for numbers are made for UK emission statistics and will not work for other subjects without changes.
- **The comparison of passage lengths was not repeated** with the router.
- **The transformer was trained on another kind of text.** With more time, I would label a few hundred pairs of recommendation and reply and train on them, which could also replace the list of refusal phrases.

## 8. How to run it

`README.md` explains the installation, the app, and how to repeat each measurement. `requirements.txt` contains the exact versions of all packages.

## 9. Use of AI

I used Claude Code (Anthropic) for planning, code, drafts of questions and a draft of this report. `docs/ai_usage_log.md` lists each step with prompts, results, errors found and my own checks.

**What I checked.** I compared the 63 test questions that the AI wrote with their sources. I rejected three of them, because the reference answer did not convince me. I also checked 35 extracted facts (31 were completely correct) and 84 claims for testing the answer check. I scored all 60 answers of the system myself and found 44 correct.

**What I changed.** I labelled 13 pairs of statements as contradiction or no contradiction. I did not accept one label that the AI proposed, and I corrected two of my own first labels before the test. I also labelled 20 pairs of recommendation and government reply. This showed that the refusal check does not work on new text. The AI noticed that two of my scores (Q53 and Q54) did not fit the answers. I read both again and changed them.

**What I tested and decided.** I tried the app with my own documents on other topics. I agreed to the repairs after the test, and I kept 72% as the result, because I already knew the test questions at that time.

**What the AI did.** The AI wrote the code and the first version of this report. I did not check every line of code myself. I relied on the tests and on my own checks of the results.

## References

1. Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval* 4. doi:10.1561/1500000019
2. Cormack, G., Clarke, C., Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR 2009*, 758–759. doi:10.1145/1571941.1572114
3. Broder, A. (1997). On the resemblance and containment of documents. *Compression and Complexity of SEQUENCES 1997*, 21–29. doi:10.1109/SEQUEN.1997.666900
4. Reimers, N., Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP-IJCNLP 2019*. doi:10.18653/v1/D19-1410
5. Wang, W. et al. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. arXiv:2002.10957
6. Liu, Y. et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692
7. Sanh, V. et al. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108
8. Wadden, D. et al. (2020). Fact or Fiction: Verifying Scientific Claims. *EMNLP 2020*, 7534–7550. doi:10.18653/v1/2020.emnlp-main.609
9. Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. arXiv:2005.11401
10. Malkov, Y., Yashunin, D. (2016). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. arXiv:1603.09320
11. Xiao, S. et al. (2023). C-Pack: Packed Resources For General Chinese Embeddings (bge models). arXiv:2309.07597
12. Qwen Team (2024). Qwen2.5 Technical Report. arXiv:2412.15115
13. Ben Allal, L. et al. (2025). SmolLM2: When Smol Goes Big. arXiv:2502.02737
