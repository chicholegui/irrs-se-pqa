"""Build and verify a PERS subset using only the Python standard library.

This file can be copied anywhere; no other repository code is required.
Run ``python pers_community.py --help`` for standalone command-line usage.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
import csv
import json
import math
import time


SPLITS = ("train", "val", "test")


def normalize_communities(communities):
    if isinstance(communities, str):
        communities = [communities]
    result = sorted({str(value).strip().lower() for value in communities})
    if not result or any(not value or "/" in value or "\\" in value for value in result):
        raise ValueError("Specify at least one valid community, for example ['gaming'].")
    return result


def community(identifier):
    return identifier.rsplit("_", 1)[0]


def clean_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [clean_json(item) for item in value]
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    return value


def jsonl_rows(path, strict=False):
    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    options = {"parse_constant": invalid_constant} if strict else {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line, **options)


def collection_rows(path):
    # Extracted release format: json.dump(indent=2), one ID/text pair
    # per line. Avoid loading multi-GB collections into memory.
    with Path(path).open(encoding="utf-8") as handle:
        if handle.readline().strip() != "{":
            raise ValueError(f"Collection does not match the release format: {path}")
        for line in handle:
            line = line.strip()
            if line == "}":
                return
            if line:
                item = json.loads("{" + line.rstrip(",") + "}")
                if len(item) != 1:
                    raise ValueError(f"Expected one ID/text pair per line in {path}")
                yield next(iter(item.items()))
    raise ValueError(f"Incomplete JSON collection: {path}")


def write_jsonl(handle, row):
    handle.write(json.dumps(clean_json(row), ensure_ascii=False, allow_nan=False) + "\n")


def save_json(path, value):
    Path(path).write_text(
        json.dumps(clean_json(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def has_answer_text(text):
    """Accept only answer strings containing at least one non-whitespace character."""
    return isinstance(text, str) and bool(text.strip())


def filter_collection(source, target, selected, drop_empty_text=False):
    ids, available, counts, empty_counts = set(), set(), Counter(), Counter()
    with target.open("w", encoding="utf-8") as output:
        output.write("{\n")
        for identifier, text in collection_rows(source):
            forum = community(identifier)
            available.add(forum)
            # Remove empty answers before selecting communities or collecting IDs.
            if drop_empty_text and not has_answer_text(text):
                if forum in selected:
                    empty_counts[forum] += 1
                continue
            if forum not in selected:
                continue
            if identifier in ids:
                raise ValueError(f"Duplicate collection ID: {identifier}")
            if ids:
                output.write(",\n")
            output.write("  " + json.dumps(identifier) + ": " +
                         json.dumps(clean_json(text), ensure_ascii=False, allow_nan=False))
            ids.add(identifier)
            counts[forum] += 1
        output.write("\n}\n")
    return ids, available, dict(counts), dict(empty_counts)


def build_pers_subset(source, output, communities, min_user_questions=5, verbose=True):
    """Apply the PERS threshold to each history; final users author valid queries.

    Find candidate users across all PERS splits: a current question or a
    historical question/answer in the selected communities is sufficient.
    Never extend a query history using later snapshots.
    """
    started = time.perf_counter()
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    selected = normalize_communities(communities)
    if isinstance(min_user_questions, bool) or not isinstance(min_user_questions, int) or min_user_questions < 0:
        raise ValueError("min_user_questions must be an integer >= 0.")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate directories.")
    required = [source / name for name in ("answer_collection.json", "question_collection.json")]
    required += [source / split / "queries_pers.jsonl" for split in SPLITS]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing extracted release files:\n" + "\n".join(missing))

    output.mkdir(parents=True, exist_ok=True)
    # Markers from an earlier run must not certify a new interrupted run.
    # No directories are deleted.
    for name in ("manifest.json", "verification.json"):
        (output / name).unlink(missing_ok=True)
    if verbose:
        print("Filtering both release collections...", flush=True)
    question_ids, available, question_counts, _ = filter_collection(
        source / "question_collection.json", output / "question_collection.json", selected)
    unknown = set(selected) - available
    if unknown:
        raise ValueError(f"Unknown communities: {sorted(unknown)}. Available: {sorted(available)}")
    answer_ids, _, answer_counts, empty_answer_counts = filter_collection(
        source / "answer_collection.json", output / "answer_collection.json", selected,
        drop_empty_text=True)
    if verbose:
        print(f"Removed {sum(empty_answer_counts.values()):,} empty answers from the selected communities.",
              flush=True)

    users, statistics = {}, []
    for split in SPLITS:
        if verbose:
            print(f"Filtering PERS {split}...", flush=True)
        folder = output / split
        folder.mkdir(exist_ok=True)
        counters = {forum: Counter() for forum in selected}
        with ExitStack() as stack:
            data = stack.enter_context((folder / "data_pers.jsonl").open("w", encoding="utf-8"))
            queries = stack.enter_context((folder / "queries_pers.jsonl").open("w", encoding="utf-8"))
            qrels = csv.writer(stack.enter_context((folder / "qrels.tsv").open(
                "w", encoding="utf-8", newline="")), delimiter="\t")
            qrels.writerow(["query_id", "doc_id", "relevance"])
            excluded = csv.writer(stack.enter_context((folder / "excluded_queries.tsv").open(
                "w", encoding="utf-8", newline="")), delimiter="\t")
            excluded.writerow(["query_id", "user_id", "reason", "history_questions", "history_answers"])
            for row in jsonl_rows(source / split / "queries_pers.jsonl"):
                forum, uid = community(row["id"]), row["user_id"]
                in_scope = forum in selected
                uq = [identifier for identifier in row["user_questions"] if identifier in question_ids]
                # The answer IDs already exclude empty documents. Use this same
                # corpus for histories, accepted answers, qrels, and BM25 candidates.
                ua = [identifier for identifier in row["user_answers"] if identifier in answer_ids]
                user = None
                if isinstance(uid, int) and uid >= 0 and (in_scope or uq or ua):
                    user = users.setdefault(uid, {
                        "user_id": uid, "max_history_questions": 0, "max_history_answers": 0,
                        "original_queries": 0, "final_queries": 0,
                        "queries_by_split": {name: 0 for name in SPLITS},
                    })
                    user["max_history_questions"] = max(user["max_history_questions"], len(uq))
                    user["max_history_answers"] = max(user["max_history_answers"], len(ua))
                if not in_scope:
                    continue
                counts = counters[forum]
                counts["original_queries"] += 1
                counts["removed_history_questions"] += len(row["user_questions"]) - len(uq)
                counts["removed_history_answers"] += len(row["user_answers"]) - len(ua)
                if user is not None:
                    user["original_queries"] += 1
                if len(row["rel_ids"]) != 1 or row["rel_scores"] != [1] or row["best_answer"] != row["rel_ids"][0]:
                    raise ValueError(f"Record does not match the PERS schema: {row['id']}")
                reason = None
                if user is None:
                    reason = "invalid_user"
                elif len(uq) < min_user_questions:
                    reason = "history_below_threshold"
                elif row["id"] not in question_ids:
                    reason = "question_outside_collection"
                elif row["rel_ids"][0] not in answer_ids:
                    reason = "qrel_outside_collection"
                if reason:
                    counts[reason] += 1
                    excluded.writerow([row["id"], uid, reason, len(uq), len(ua)])
                    continue

                row["user_questions"], row["user_answers"] = uq, ua
                if len(row["bm25_doc_ids"]) != len(row["bm25_doc_scores"]):
                    raise ValueError(f"Misaligned BM25 candidates: {row['id']}")
                pairs = [(doc, score) for doc, score in zip(row["bm25_doc_ids"], row["bm25_doc_scores"])
                         if doc in answer_ids]
                counts["removed_bm25_candidates"] += len(row["bm25_doc_ids"]) - len(pairs)
                row["bm25_doc_ids"] = [doc for doc, _ in pairs]
                row["bm25_doc_scores"] = [score for _, score in pairs]
                counts["queries_without_bm25_candidates"] += not pairs
                write_jsonl(queries, row)
                write_jsonl(data, {key: value for key, value in row.items()
                                   if key not in ("bm25_doc_ids", "bm25_doc_scores")})
                qrels.writerow([row["id"], row["rel_ids"][0], 1])
                user["final_queries"] += 1
                user["queries_by_split"][split] += 1
                counts["final_queries"] += 1
                counts["qrels"] += 1
        for forum, counts in counters.items():
            statistics.append({"community": forum, "split": split, **counts})
        if verbose:
            print(f"  {sum(c['final_queries'] for c in counters.values()):,} queries retained", flush=True)

    statuses = Counter()
    with (output / "users.jsonl").open("w", encoding="utf-8") as handle, (output / "candidate_users.tsv").open(
        "w", encoding="utf-8", newline="") as audit:
        writer = csv.writer(audit, delimiter="\t")
        writer.writerow(["user_id", "status", "max_history_questions", "max_history_answers", "original_queries", "final_queries"])
        for uid, user in sorted(users.items()):
            if user["final_queries"]:
                status = "retained"
                write_jsonl(handle, user)
            elif user["max_history_questions"] < min_user_questions:
                status = "below_threshold"
            elif not user["original_queries"]:
                status = "no_queries_in_selected_communities"
            else:
                status = "no_valid_queries"
            statuses[status] += 1
            writer.writerow([uid, status, user["max_history_questions"], user["max_history_answers"],
                             user["original_queries"], user["final_queries"]])
    fields = sorted(set().union(*(row.keys() for row in statistics)) - {"community", "split"})
    with (output / "statistics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["community", "split", *fields])
        writer.writeheader()
        writer.writerows(statistics)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source), "output": str(output), "communities": selected,
        "min_user_questions": min_user_questions,
        "threshold_rule": "len(user_questions filtered within each query history) >= X",
        "user_rule": "PERS users with at least one remaining valid query in the selected communities",
        "candidate_user_rule": "current query or at least one historical question/answer in the selected communities",
        "questions_by_community": question_counts, "answers_by_community": answer_counts,
        "answer_text_rule": "Keep only strings containing at least one non-whitespace character.",
        "empty_answers_removed_by_community": {forum: empty_answer_counts.get(forum, 0)
                                               for forum in selected},
        "candidate_users": len(users), "users_by_status": dict(statuses),
        "statistics": statistics,
        "source_files": [{"path": str(path.relative_to(source)), "bytes": path.stat().st_size,
                          "mtime_ns": path.stat().st_mtime_ns} for path in required],
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "notes": ["Original splits and history time boundaries preserved.",
                  "Corpus restricted to the selected communities, regardless of answer authors.",
                  "Empty answers removed before filtering histories, queries, qrels, and BM25 candidates.",
                  "Original BM25 candidates filtered without recomputing or padding the list.",
                  "Original rel_timestamps preserved: not always aligned with rel_ids in the release.",
                  "Non-finite JSON values normalized to null."],
    }
    save_json(output / "manifest.json", manifest)
    return manifest


def verify_pers_subset(output):
    """Read outputs back and check exported histories, users, candidates, and qrels."""
    output = Path(output).expanduser().resolve()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    selected = set(manifest["communities"])
    minimum = manifest["min_user_questions"]
    questions = {identifier for identifier, _ in collection_rows(output / "question_collection.json")}
    answers = set()
    for identifier, text in collection_rows(output / "answer_collection.json"):
        assert has_answer_text(text), f"Empty answer in output collection: {identifier}"
        answers.add(identifier)
    assert all(community(identifier) in selected for identifier in questions | answers)
    assert len(questions) == sum(manifest["questions_by_community"].values())
    assert len(answers) == sum(manifest["answers_by_community"].values())
    users = {row["user_id"]: row for row in jsonl_rows(output / "users.jsonl", strict=True)}
    expected_queries, seen_queries, users_seen = Counter(), set(), set()
    totals = {}
    for split in SPLITS:
        count = 0
        folder = output / split
        with (folder / "qrels.tsv").open(encoding="utf-8", newline="") as handle:
            qrels = csv.reader(handle, delimiter="\t")
            assert next(qrels) == ["query_id", "doc_id", "relevance"]
            for row, data, qrel in zip_longest(
                    jsonl_rows(folder / "queries_pers.jsonl", strict=True),
                    jsonl_rows(folder / "data_pers.jsonl", strict=True), qrels):
                assert row is not None and data is not None and qrel is not None
                assert data == {key: value for key, value in row.items()
                                if key not in ("bm25_doc_ids", "bm25_doc_scores")}
                assert row["id"] in questions and row["id"] not in seen_queries
                assert row["user_id"] in users
                assert len(row["user_questions"]) >= minimum
                assert set(row["user_questions"]) <= questions
                assert set(row["user_answers"]) <= answers
                assert row["id"] not in row["user_questions"]
                assert row["rel_ids"] == [row["best_answer"]] and row["rel_scores"] == [1]
                assert set(row["rel_ids"]) <= answers
                assert qrel == [row["id"], row["best_answer"], "1"]
                assert len(row["bm25_doc_ids"]) == len(row["bm25_doc_scores"])
                assert set(row["bm25_doc_ids"]) <= answers
                seen_queries.add(row["id"])
                users_seen.add(row["user_id"])
                expected_queries[row["user_id"], split] += 1
                count += 1
        assert count == sum(row.get("final_queries", 0) for row in manifest["statistics"] if row["split"] == split)
        totals[split] = count
    assert users_seen == set(users)
    assert len(users) == manifest["users_by_status"].get("retained", 0)
    for uid, user in users.items():
        assert user["final_queries"] == sum(expected_queries[uid, split] for split in SPLITS)
        assert user["queries_by_split"] == {split: expected_queries[uid, split] for split in SPLITS}
    report = {"valid": True, "questions": len(questions), "answers": len(answers),
              "users": len(users), "queries_and_qrels_by_split": totals,
              "total_queries_and_qrels": sum(totals.values())}
    save_json(output / "verification.json", report)
    return report


def main(argv=None):
    """Build and verify a subset from explicit paths without repository imports."""
    parser = argparse.ArgumentParser(
        description="Build and verify a PERS community subset. No repository code is required.",
        epilog="Paths may be absolute or relative to the current working directory.",
    )
    parser.add_argument("--source", type=Path, required=True,
                        help="Extracted release directory containing both collections and train/val/test.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Exact output directory, for example final_pers_community/gaming_movies_scifi_q5.")
    parser.add_argument("--communities", nargs="+", required=True,
                        help="Community names, for example gaming movies scifi.")
    parser.add_argument("--min-user-questions", type=int, default=5,
                        help="Minimum filtered question history length (default: 5).")
    args = parser.parse_args(argv)
    build_pers_subset(args.source, args.output, args.communities, args.min_user_questions)
    report = verify_pers_subset(args.output)
    print(json.dumps(report, indent=2))
    print(f"Dataset saved in: {args.output.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
