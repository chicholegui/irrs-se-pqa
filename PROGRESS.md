# PROGRESS

Project language: English (everything in the repo: README, notebooks, report, slides).

## Step 0 – Project setup (2026-12-19) ✅

- Folder structure: `notebooks/`, `data/`, `results/` (+ `results/runs/`), `report/`, `slides/`.
- `.gitignore` excludes the dataset (`data/`, `*.zip`), indexes, embeddings, expansions, model caches and run files.
- Professor's TF-IDF notebook copied to `notebooks/00_tfidf_baseline.ipynb`.
- Professor's reference material in `professor_material/`: dataset builder (`SE_PQA_PERS_Community.ipynb`,
  `pers_community.py`) and Lab 4 (`Lab-4-Upd2/`: SPLADE, dense retrieval, cross-encoders, fusion, RAG).
- Local environment `project/.venv` (Python 3.12, PyTerrier 1.1.2, Java 21), see `requirements.txt`.
  Jupyter kernel: **"IRRS project (.venv)"** (sets `SSL_CERT_FILE` via certifi for the python.org macOS Python).

## Step 0b – Dataset generated (2026-12-19) ✅

- The `gaming_movies_scifi_q5.zip` was not available, so we built it ourselves.
- Downloaded from Zenodo record 10679181 only what `pers_community.py` needs, extracted from `SE-PQA.zip` via HTTP
  range requests (CRC verified): `answer_collection.json`, `question_collection.json`, `{train,val,test}/queries_pers.jsonl`
  → `data/raw/answer_retrieval/` (4.9 GB). Also `tags.csv` (tag names + descriptions) → `data/raw/tags.csv`.
- Ran `pers_community.py --communities gaming movies scifi --min-user-questions 5` → `data/gaming_movies_scifi_q5/`
  (944 MB). Script verification: valid. Counts match the expected ones: 303,800 answers, 190,406 questions,
  3,690 users, 55,617 / 2,153 / 2,492 queries.
- Zipped as `data/gaming_movies_scifi_q5.zip` (289 MB, SHA-256 `0ac9316a…d878`) to share via Google Drive.
- Both zips are on the team Google Drive (`MyDrive/IRRS/`); `data/raw/` was deleted afterwards.

## Step 0c – `00_data_analysis.ipynb` ✅

Key findings (all numbers in the notebook):
- Every query has `tags`, `timestamp`, `user_questions`; `user_answers` is non-empty for 89.69–94.03% of queries.
- Splits are chronological (train ≤ 2019, val 2020, test 2021–2022); no history leakage found.
- History questions are stored as text only; their tags are known for 60.01% of them (via the query files).
- **No link from an answer to its author** → answerer-based personalisation would need extra data.

## Step 1 – `01_bm25.ipynb` (TF-IDF + BM25) ✅

- Persistent Terrier index in `indexes/answers_terrier/` (123 MB); same preprocessing and query normalisation as
  the professor's notebook. Full run: ~39 min on a laptop CPU (mostly the val grid search).
- BM25 tuned on val over k1 ∈ {0.9, 1.2, 1.5, 2.0} × b ∈ {0.3, 0.5, 0.75, 0.9} by nDCG@10 → k1=0.9, b=0.9
  (edge of the grid; not extended – val gain over defaults is small). Grid in `results/bm25_val_tuning.csv`.
- Test (see `results/results.csv`): BM25 tuned is best of the three and significantly better than TF-IDF on all
  metrics; Recall@100 ≈ 0.83 is the ceiling for re-rankers of this run.
- Top-100 runs (val + test) for all three systems in `results/runs/*.res.gz` (committed, used by Colab).
- Proposed first stage for re-rankers: BM25 tuned.

## Step 1b – Companion metadata (`se_pqa_metadata.zip`) ✅

- Built from the original SE-PQA files (before deleting `data/raw/`): `answers_meta.csv` (answer → author, date),
  `questions_meta.csv` (question → author, date, tags), `tags_meta.csv` (tag descriptions). 7.3 MB,
  SHA-256 `e32d7256…977a`, on Drive next to the dataset.
- Leakage-safe by construction: no scores, views or accepted-answer IDs. Rules in the zip's `README.txt`
  (answerer profiles only from answers created before the query timestamp).
- Needed by `06_personalisation` (TAG baseline and answerer features).

## Step 2 – Colab notebooks 02–06 prepared ✅ (not run yet)

- Shared helpers in `notebooks/irrs_common.py` (loading, runs I/O, evaluation, `results.csv` upsert).
- Each notebook mounts Drive (`MyDrive/IRRS`), clones this repo, unzips the dataset and reads the BM25 runs from
  `results/runs/`. Expensive artefacts (encodings, expansions, indexes, scores) are cached on Drive in shards, so a
  disconnected session resumes. `SMOKE_TEST = True` runs a tiny subset in a few minutes.
- All five notebooks passed a CPU smoke test locally (tiny subsets; numbers not meaningful, not reported).
- MonoT5 is loaded from the Hugging Face safetensors revision (`refs/pr/1`) because recent torch refuses the
  legacy `.bin` weights.

| Notebook | Owner | Systems |
|---|---|---|
| 02_learned_sparse | Gabriel | SPLADE (cocondenser-ensembledistil) |
| 03_doc2query | Gabriel | Doc2Query-T5 expansion + BM25 |
| 04_dense | TBD | MiniLM / mpnet bi-encoders, full retrieval and BM25 re-ranking |
| 05_cross_encoders | TBD | MiniLM cross-encoder, MonoT5-base re-ranking BM25 top-100 |
| 06_personalisation | TBD | TAG baseline, asker/answerer neural features, λ tuned on val |

## Step 3 – SPLADE run on Colab (`02_learned_sparse.ipynb`) ✅

- Colab T4. Smoke test passed, then full run: 303,800 answers encoded in 16 shards (~85 min), Terrier index
  3.2 min, retrieval ~24 min (val) + ~27 min (test) – Terrier scores SPLADE's long expanded queries on one CPU thread.
- Test, SPLADE vs BM25 tuned (paired t-test, 2,492 queries): P@1 0.4518 vs 0.4482 (p=0.69), nDCG@3 0.5305 vs
  0.5240 (p=0.40), nDCG@10 0.5741 vs 0.5656 (p=0.21), Recall@100 0.8483 vs 0.8319 (**p=0.012**), MAP@100 0.5385 vs
  0.5316 (p=0.32). Small gains everywhere, significant only for Recall@100 → candidate first stage for re-rankers.
- On val SPLADE is slightly below BM25 tuned on everything except Recall@100 (0.8360 vs 0.8337).
- Row added to `results/results.csv`; runs in `results/runs/{val,test}_splade_cocondenser_ensembledistil.res.gz`.
- Bug found and fixed in 02, 03 and 04: the local Colab index (`/content/...`) had the same name in smoke and full
  mode, so a full run after a smoke test in the same session would silently reuse the small index. The local
  index now has a `_smoke` suffix in smoke mode, and 02/03 assert that the index holds every answer. (For this run
  the smoke index was deleted by hand before the full run; the index above has 303,800 answers.)

## Next

1. Run 03–06 on Colab with GPU (`SMOKE_TEST = False`), commit the outputs and update `results/results.csv`.
2. Report and slides.
