# IRRS Project – Personalised Answer Retrieval on SE-PQA

Course: Information Retrieval and Recommender Systems (Univ. Milano-Bicocca, prof. Marco Braga, A.Y. 2026-2027).
Team of 3 students. The project is worth up to 3 extra points on top of the written exam.

The team is new to the subject: explain every step in plain language, say why each choice is made,
and keep notebooks readable (markdown cell before each block of code).

## Goal

Given a question posted on StackExchange (communities: gaming, movies, scifi), retrieve the answer that the
asker accepted as best from a pool of ~300k past answers. Then make retrieval **personalised** using the
asker's history, and show the personalised system beats the non-personalised one.

## Official requirements (from the course slides, pp. 68-71)

- Deliverables: code, a report of **max 4 pages in ACL format** (bibliography excluded), an **oral presentation of max 12 minutes**.
- Submission **one week before the written exam**.
- Baselines that MUST be run (at least):
  - BM25
  - Two dense bi-encoder retrievers
  - One dense bi-encoder re-ranker
  - Two cross-encoder re-rankers
  - One learned sparse retriever
  - Doc2Query for document expansion
- Models may be trained on SE-PQA or used zero-shot (team's choice).
- The original SE-PQA personalisation is a TAG-overlap score (set-based). We MUST try **at least one novel
  personalisation approach based on neural representations of TAGs or users**.
- Aim: personalised system > non-personalised system.
- Use the **personalised version** of SE-PQA.

## Data

Dataset folder `data/gaming_movies_scifi_q5/` (unzipped from `gaming_movies_scifi_q5.zip`, NOT committed to git):

```
answer_collection.json      {answer_id: text}  ~303,800 answers (retrieval corpus)
question_collection.json    {question_id: text} ~190,406 questions (used for user histories)
users.jsonl                 3,690 users
manifest.json, statistics.csv, verification.json
train/ val/ test/
    data_pers.jsonl         one query per line: id, text, user_id, user_questions, user_answers,
                            rel_ids, rel_scores, best_answer, timestamps, (inspect for tags/other fields)
    queries_pers.jsonl      same + bm25_doc_ids, bm25_doc_scores (precomputed BM25 candidates, filtered)
    qrels.tsv               query_id, doc_id, relevance (exactly 1 relevant answer per query)
```

Splits: train 55,617 / val 2,153 / test 2,492 queries. Every query's user has >= 5 previous questions.
`user_questions` / `user_answers` are the user's history **before** the query (no future leakage – keep it that way).
First task: inspect the fields of `data_pers.jsonl` and report which personalisation signals exist (tags, timestamps, histories).

## Starting point

`notebooks/00_tfidf_baseline.ipynb` (given by the professor): indexes answers with PyTerrier
(english tokeniser, Terrier stopwords, Porter stemmer), normalises queries, runs TF-IDF on test.

## Evaluation protocol (keep identical for every system)

- Test split, all 2,492 queries; tune any weight/hyperparameter on **val only**.
- Metrics: **P@1, nDCG@3, nDCG@10, Recall@100, MAP@100** (`pt.Experiment`).
- Re-rankers re-rank the **top-100** of a first-stage retriever (state which one).
- Significance: paired t-test vs. the best non-personalised system (mark with * like the SE-PQA paper).
- Save every run's results to `results/results.csv` (one row per system) and runs to `results/runs/`.

## Plan

1. `01_bm25.ipynb` – TF-IDF + BM25 on the same index.
2. `02_learned_sparse.ipynb` – SPLADE (e.g. `naver/splade-cocondenser-ensembledistil`).
3. `03_doc2query.ipynb` – expand answers with generated queries (e.g. `doc2query/msmarco-t5-base-v1`), re-index, BM25.
   Heavy on 300k docs: batch on GPU, few queries per doc, cache the expansions to disk.
4. `04_dense.ipynb` – two bi-encoder retrievers (e.g. `sentence-transformers/all-MiniLM-L6-v2`,
   `sentence-transformers/multi-qa-mpnet-base-dot-v1`) with FAISS; one bi-encoder used as re-ranker of BM25 top-100.
5. `05_cross_encoders.ipynb` – two cross-encoder re-rankers of BM25 top-100
   (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`, MonoT5 `castorini/monot5-base-msmarco`).
6. `06_personalisation.ipynb`
   - Reproduce the TAG-overlap baseline if tags are available.
   - Novel neural approach (at least one), e.g.: user profile = mean embedding of the user's previous questions
     (and/or answers); score each candidate answer by similarity to the profile (or to the answer author's profile,
     if the author is recoverable); final score = linear combination with the base retriever/re-ranker score,
     weights tuned on val.
   - Compare personalised vs. non-personalised on test.
7. `report/` – ACL template, sections: Introduction, Related Work, Methodology, Experimental Setup,
   Results, Discussion, Conclusion. Max 4 pages.
8. `slides/` – 12-minute presentation.

## Compute

Dense models, cross-encoders, SPLADE and Doc2Query need a **GPU**. Write notebooks so they run on Google Colab
(GPU runtime): mount Drive or upload the zip, `pip install` at the top, cache embeddings/expansions to disk
so they are computed once. BM25/TF-IDF run fine on CPU.

## Rules for Claude

- Never invent or round results into the report: only numbers produced by the notebooks.
- Keep the dataset and large artifacts out of git (`.gitignore`).
- Before a long job, estimate its runtime and say so.
- After each step, update `results/results.csv` and a short `PROGRESS.md` (what was done, what is next).
