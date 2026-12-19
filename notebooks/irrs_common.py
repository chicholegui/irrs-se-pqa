"""Shared helpers for the IRRS SE-PQA notebooks (02–06).

Everything that must be *identical* across notebooks lives here, so all systems are loaded, evaluated and saved
in exactly the same way:

- paths (local machine or Google Colab),
- loading answers, questions, queries, qrels and the per-query user data,
- the query normalisation used by Terrier-based retrievers (same as 00/01),
- reading and writing runs (TREC format, top-100),
- evaluation with pt.Experiment (P@1, nDCG@3, nDCG@10, Recall@100, MAP@100, paired t-test),
- updating results/results.csv,
- a "smoke test" subset to check a notebook end-to-end on CPU in a few minutes.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import string
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
TOP_K = 100
METRIC_COLS = ["P@1", "nDCG@3", "nDCG@10", "Recall@100", "MAP@100"]
RESULT_COLUMNS = ["system", "first_stage", *METRIC_COLS, "notebook", "notes"]
BM25_FIRST_STAGE = "bm25_tuned_k1_0_9_b_0_9"     # first stage chosen in 01_bm25.ipynb (tuned on val)
IN_COLAB = "google.colab" in sys.modules


# ---------------------------------------------------------------- paths
class Paths:
    """All project paths. `cache` is where expensive artefacts (embeddings, indexes, generated text) are stored:
    on Google Drive in Colab, so they survive a disconnected runtime."""

    def __init__(self, project_root: Path, notebook: str, cache_root: Path | None = None):
        self.root = Path(project_root)
        self.notebook = notebook
        self.data = self.root / "data" / "gaming_movies_scifi_q5"
        self.metadata = self.root / "data" / "se_pqa_metadata"
        self.runs = self.root / "results" / "runs"
        self.results_csv = self.root / "results" / "results.csv"
        self.cache_root = Path(cache_root) if cache_root else self.root / "cache"
        self.cache = self.cache_root / notebook
        for p in (self.runs, self.cache):
            p.mkdir(parents=True, exist_ok=True)

    def __repr__(self):
        return f"Paths(root={self.root}, data={self.data}, cache={self.cache})"


# ---------------------------------------------------------------- loading
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_answers(paths: Paths) -> dict:
    """{answer_id: text} for the non-empty answers (the retrieval corpus)."""
    answers = json.loads((paths.data / "answer_collection.json").read_text(encoding="utf-8"))
    return {k: v for k, v in answers.items() if isinstance(v, str) and v.strip()}


def load_questions(paths: Paths) -> dict:
    """{question_id: text} – the past questions used for user histories."""
    return json.loads((paths.data / "question_collection.json").read_text(encoding="utf-8"))


def load_data_pers(paths: Paths, split: str) -> pd.DataFrame:
    """One row per query with all its metadata (text, user_id, histories, tags, timestamp, ...)."""
    df = pd.DataFrame(read_jsonl(paths.data / split / "data_pers.jsonl"))
    df["qid"] = df["id"].astype(str)
    return df


def load_topics(paths: Paths, split: str) -> pd.DataFrame:
    """qid + raw query text (title + body). Neural models use the raw text; Terrier needs `normalise_query`."""
    d = load_data_pers(paths, split)
    return pd.DataFrame({"qid": d["qid"], "query": d["text"].map(lambda t: unicodedata.normalize("NFKC", t))})


def load_qrels(paths: Paths, split: str) -> pd.DataFrame:
    return pd.read_csv(paths.data / split / "qrels.tsv", sep="\t",
                       dtype={"query_id": str, "doc_id": str, "relevance": int}
                       ).rename(columns={"query_id": "qid", "doc_id": "docno", "relevance": "label"})


def normalise_query(text: str) -> str:
    """Same as 00/01: ASCII punctuation -> spaces, collapse whitespace (Terrier's parser chokes on punctuation)."""
    if not isinstance(text, str):
        return ""
    text = re.sub(rf"[{re.escape(string.punctuation)}]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- runs
def run_path(paths: Paths, split: str, name: str) -> Path:
    return paths.runs / f"{split}_{slug(name)}.res.gz"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def read_run(paths: Paths, split: str, name: str) -> pd.DataFrame:
    """Read a saved run as a DataFrame with qid, docno, score, rank (rank starts at 0)."""
    path = run_path(paths, split, name)
    run = pd.read_csv(path, sep=r"\s+", header=None, names=["qid", "Q0", "docno", "rank", "score", "name"],
                      dtype={"qid": str, "docno": str})
    return run[["qid", "docno", "score", "rank"]]


def rank_run(run: pd.DataFrame, k: int = TOP_K) -> pd.DataFrame:
    """Sort by score within each query, keep the top k and recompute `rank` (0 = best)."""
    run = run.sort_values(["qid", "score"], ascending=[True, False], kind="stable")
    run = run.groupby("qid", sort=False).head(k).copy()
    run["rank"] = run.groupby("qid", sort=False).cumcount()
    return run.reset_index(drop=True)


def save_run(paths: Paths, run: pd.DataFrame, split: str, name: str) -> Path:
    run = rank_run(run)
    path = run_path(paths, split, name)
    with __import__("gzip").open(path, "wt") as f:
        for r in run[["qid", "docno", "rank", "score"]].itertuples(index=False):
            f.write(f"{r.qid} Q0 {r.docno} {int(r.rank)} {float(r.score)!r} {slug(name)}\n")
    return path


def add_text(run: pd.DataFrame, answers: dict, topics: pd.DataFrame) -> pd.DataFrame:
    """Attach the query text and the answer text to a run (input for re-rankers)."""
    run = run.merge(topics[["qid", "query"]], on="qid", how="left")
    run["text"] = run["docno"].map(answers).fillna("")
    return run


# ---------------------------------------------------------------- evaluation
def evaluate(runs: list, names: list, topics: pd.DataFrame, qrels: pd.DataFrame, baseline=None, perquery=False):
    """pt.Experiment with the project's metrics. `baseline` = index of the system used for the paired t-test."""
    import pyterrier as pt
    from pyterrier.measures import P, nDCG, R, AP

    res = pt.Experiment(runs, topics, qrels, eval_metrics=[P @ 1, nDCG @ 3, nDCG @ 10, R @ 100, AP @ 100],
                        names=names, baseline=baseline, test="t", perquery=perquery)
    rename = {"R@100": "Recall@100", "AP@100": "MAP@100"}
    if perquery:
        return res.replace({"measure": rename})
    return res.rename(columns=lambda c: next((c.replace(k, v) for k, v in rename.items() if c.startswith(k)), c))


def update_results_csv(paths: Paths, rows: list) -> pd.DataFrame:
    """Insert or replace one row per system in results/results.csv (never rounds)."""
    new = pd.DataFrame(rows)[RESULT_COLUMNS]
    if paths.results_csv.is_file() and paths.results_csv.stat().st_size:
        old = pd.read_csv(paths.results_csv)
    else:
        old = pd.DataFrame(columns=RESULT_COLUMNS)
    old = old[~old["system"].isin(new["system"])]
    out = pd.concat([old, new], ignore_index=True)[RESULT_COLUMNS]
    out.to_csv(paths.results_csv, index=False)
    return out


def result_rows(test_results: pd.DataFrame, first_stage: dict | str, notebook: str, notes: dict | str = "") -> list:
    """Rows for results.csv. `first_stage` / `notes`: one string for all systems, or a dict per system name."""
    rows = []
    for _, r in test_results.iterrows():
        note = notes.get(r["name"], "") if isinstance(notes, dict) else notes
        fs = first_stage.get(r["name"], "-") if isinstance(first_stage, dict) else first_stage
        rows.append({"system": r["name"], "first_stage": fs, **{m: r[m] for m in METRIC_COLS},
                     "notebook": notebook, "notes": note})
    return rows


# ---------------------------------------------------------------- outputs to Drive
def export_outputs(paths: Paths, drive_dir: Path | None, files: list):
    """Copy result files to <drive_dir>/outputs/<notebook>/ so they can be downloaded and committed to git."""
    if drive_dir is None:
        return
    out = Path(drive_dir) / "outputs" / paths.notebook
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, out / Path(f).name)
    print("Copied to", out, ":", [Path(f).name for f in files])


# ---------------------------------------------------------------- smoke test
def smoke_subset(topics: dict, qrels: dict, answers: dict, first_stage_runs: dict | None = None,
                 n_queries: int = 20, n_random_docs: int = 2000, seed: int = 0):
    """Shrink the experiment so a notebook runs end-to-end on CPU in minutes (numbers are NOT meaningful).

    Keeps `n_queries` queries per split, and a small corpus made of their relevant answers, their first-stage
    candidates (if given) and `n_random_docs` random answers."""
    rng = np.random.default_rng(seed)
    keep_docs = set()
    for split in topics:
        topics[split] = topics[split].head(n_queries).reset_index(drop=True)
        qids = set(topics[split]["qid"])
        qrels[split] = qrels[split][qrels[split]["qid"].isin(qids)].reset_index(drop=True)
        keep_docs |= set(qrels[split]["docno"])
        if first_stage_runs and split in first_stage_runs:
            r = first_stage_runs[split]
            first_stage_runs[split] = r[r["qid"].isin(qids)].reset_index(drop=True)
            keep_docs |= set(first_stage_runs[split]["docno"])
    ids = list(answers)
    keep_docs |= {ids[i] for i in rng.choice(len(ids), size=min(n_random_docs, len(ids)), replace=False)}
    answers = {k: answers[k] for k in keep_docs if k in answers}
    print(f"SMOKE TEST: {n_queries} queries per split, {len(answers):,} answers – metrics are NOT meaningful")
    return topics, qrels, answers, first_stage_runs


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
