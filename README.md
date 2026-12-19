# IRRS Project – Personalised Answer Retrieval on SE-PQA

Project for the course *Information Retrieval and Recommender Systems* (University of Milano-Bicocca,
prof. Marco Braga, A.Y. 2026-2027).

## What is it about?

Someone posts a question on StackExchange (communities **gaming**, **movies** and **scifi**). Among ~300,000 past
answers, the system has to find the one the asker accepted as best.

1. First **without personalisation**, with several retrievers: BM25, SPLADE, Doc2Query, dense bi-encoders and
   cross-encoders.
2. Then **with personalisation**, using the asker's history (previous questions and answers, tags), and we show
   that the personalised system beats the non-personalised one.

Deliverables: code, a report of max 4 pages (ACL format) and a presentation of max 12 minutes.
Full rules and plan: [`CLAUDE.md`](CLAUDE.md). Progress: [`PROGRESS.md`](PROGRESS.md).

## Structure

```
project/
├── notebooks/            # one notebook per step of the plan + irrs_common.py (shared code)
├── data/                 # the dataset (NOT in git)
├── indexes/              # Terrier indexes, generated automatically (NOT in git)
├── results/
│   ├── results.csv       # one row per system, test metrics
│   └── runs/             # top-100 rankings (val + test) of each system, .res.gz
├── report/               # ACL report
├── slides/               # presentation
├── professor_material/   # professor's material (dataset builder, Lab 4)
└── requirements.txt      # local environment
```

## 1. Set up the environment (local, for TF-IDF / BM25)

Requires **Python 3.12** and **Java 17 or newer** (PyTerrier uses Terrier, which is written in Java).
Check with `python3 --version` and `java -version`.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name irrs-project --display-name "IRRS project (.venv)"
```

Then, in VS Code or Jupyter, open a notebook and select the kernel **"IRRS project (.venv)"**.

**macOS with the python.org Python:** if PyTerrier fails with `CERTIFICATE_VERIFY_FAILED`, install the kernel like
this instead (the notebooks also apply the fix themselves via `certifi`):

```bash
python -m ipykernel install --user --name irrs-project --display-name "IRRS project (.venv)" \
  --env SSL_CERT_FILE "$(python -c 'import certifi; print(certifi.where())')"
```

The first time PyTerrier starts, it downloads Terrier's files (about 100 MB) to `~/.pyterrier`.

## 2. Get the dataset

1. Download `gaming_movies_scifi_q5.zip` from the team's Google Drive.
2. Put it in `data/` and unzip it there:

```bash
cd data
unzip gaming_movies_scifi_q5.zip
```

You should end up with `data/gaming_movies_scifi_q5/answer_collection.json`, `.../train/`, `.../val/`, `.../test/`.

The zip is 289 MB (944 MB unzipped). To check that the download is complete,
`shasum -a 256 gaming_movies_scifi_q5.zip` (macOS/Linux) must print
`0ac9316a375b63a037eef59e07f63f8a1db8b88eeb76c5fd6130ca545044d878`.

The dataset is **not in git** (too large). We built it from the personalised version of SE-PQA
([Zenodo 10679181](https://zenodo.org/records/10679181)) with `professor_material/pers_community.py`, keeping the
gaming, movies and scifi communities and users with at least 5 previous questions:

```bash
# answer_retrieval/ = answer_collection.json, question_collection.json and {train,val,test}/queries_pers.jsonl,
# extracted from SE-PQA.zip (Zenodo)
python professor_material/pers_community.py --source data/raw/answer_retrieval \
  --output data/gaming_movies_scifi_q5 --communities gaming movies scifi --min-user-questions 5
```

This gives 303,800 answers, 190,406 questions, 3,690 users and 55,617 / 2,153 / 2,492 queries (train / val / test).

### Companion metadata (needed by `06_personalisation.ipynb`)

`se_pqa_metadata.zip` (7.3 MB, also on the team's Google Drive) adds, for the three communities: the author and time
of every answer, the author/time/tags of every question, and tag descriptions. It was built by streaming
`answers.csv`, `questions.csv` and `tags.csv` from the same Zenodo record. Its `README.txt` lists the columns and the
**leakage rules** (no votes, no accepted-answer IDs; answerer profiles only from answers posted before the query).

## 3. Running the GPU notebooks on Google Colab (02–06)

1. In Google Drive, the team folder `IRRS` must contain `gaming_movies_scifi_q5.zip` and `se_pqa_metadata.zip`.
   If someone shared it with you: open it and choose *Add shortcut to My Drive*, so it is at `MyDrive/IRRS`.
2. Open the notebook in Colab: *File → Open notebook → GitHub*, paste `chicholegui/irrs-se-pqa`, pick the notebook.
3. *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. The first cell mounts Drive, clones this repo
   into `/content/project` (that is how the notebook gets `irrs_common.py` and the BM25 runs), unzips the data and
   installs the libraries. If pip asks to restart the session, do it and *Run all* again.
4. Long computations are cached in `MyDrive/IRRS/cache/<notebook>/`. If Colab disconnects, just *Run all* again:
   finished parts are loaded from Drive.
5. At the end, results are copied to `MyDrive/IRRS/outputs/<notebook>/`. Download them into your local clone
   (`results/results.csv`, `results/runs/…`) and commit + push (run `git pull` first; keep everyone's rows in
   `results.csv`).

Tip: set `SMOKE_TEST = True` in the first cell to run the notebook end-to-end on a tiny subset (20 queries, a few
thousand answers) in a few minutes, even without GPU. Its numbers are meaningless and nothing is saved.

## 4. Notebooks

Run them in order: later notebooks reuse the indexes and runs produced by earlier ones.

| Notebook | What it does | Where | Owner |
|---|---|---|---|
| `00_tfidf_baseline.ipynb` | The professor's original notebook: indexes the answers with PyTerrier and evaluates TF-IDF. Reference only. | Colab or local | – |
| `00_data_analysis.ipynb` | Dataset analysis: fields, tags, timestamps, user histories, basic statistics, leakage check. | Local (CPU) | done |
| `01_bm25.ipynb` | TF-IDF and BM25 on the same index. Tunes BM25 on val, evaluates on test, saves the top-100 runs used by the re-rankers. | Local (CPU) | done |
| `02_learned_sparse.ipynb` | SPLADE (`naver/splade-cocondenser-ensembledistil`), zero-shot, Terrier index of the learned weights. | Colab (GPU) | Gabriel |
| `03_doc2query.ipynb` | Expands each answer with 3 questions generated by `doc2query/msmarco-t5-base-v1`, then BM25. | Colab (GPU) | Gabriel |
| `04_dense.ipynb` | Bi-encoders `all-MiniLM-L6-v2` and `multi-qa-mpnet-base-dot-v1` as retrievers (FlexIndex) and as re-rankers of BM25 tuned. | Colab (GPU) | TBD |
| `05_cross_encoders.ipynb` | Cross-encoder `ms-marco-MiniLM-L6-v2` and MonoT5 (`monot5-base-msmarco`) re-ranking BM25 tuned top-100. | Colab (GPU) | TBD |
| `06_personalisation.ipynb` | TAG baseline (set-based) and neural personalisation (asker profiles, tag embeddings, answerer expertise) on top of the available base runs; weights tuned on val. | Colab (GPU) | TBD |

`notebooks/irrs_common.py` holds the code shared by 02–06 (loading, evaluation, saving runs and results), so every
system is evaluated in exactly the same way.

**Evaluation protocol (identical for every system):** all 2,492 test queries; weights and hyperparameters are tuned
**on val only**; metrics P@1, nDCG@3, nDCG@10, Recall@100 and MAP@100; significance with a paired t-test.
Every notebook appends its rows to `results/results.csv`.

## Team rules

- Tables and the report only contain numbers produced by the notebooks. No manual rounding.
- Never tune on test.
- Do not commit data, indexes or embeddings (runs `.res.gz` are fine: they are small).
