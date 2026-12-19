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
- `data/raw/` is still on disk (can be deleted to free ~4.9 GB; ask first).

## Step 0c – `00_data_analysis.ipynb` ✅

Key findings (all numbers in the notebook):
- Every query has `tags`, `timestamp`, `user_questions`; `user_answers` is non-empty for 89.69–94.03% of queries.
- Splits are chronological (train ≤ 2019, val 2020, test 2021–2022); no history leakage found.
- History questions are stored as text only; their tags are known for 60.01% of them (via the query files).
- **No link from an answer to its author** → answerer-based personalisation would need extra data.

## Step 1 – `01_bm25.ipynb` (TF-IDF + BM25) – running ⏳

- Persistent Terrier index in `indexes/answers_terrier/`; same preprocessing and query normalisation as the professor.
- TF-IDF, BM25 (defaults) and BM25 tuned on val (k1 × b grid, nDCG@10); test evaluation with paired t-test;
  top-100 runs for val/test saved to `results/runs/`.

`results/results.csv` contains no results yet.

## Next

1. Finish step 1, write its takeaways, commit the results.
2. Prepare the GPU notebooks (02 SPLADE, 03 Doc2Query, 04 dense, 05 cross-encoders) for Colab.
