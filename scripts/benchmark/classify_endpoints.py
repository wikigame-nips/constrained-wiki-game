#!/usr/bin/env python3
"""
Classify benchmark start/target pages into DBpedia Level 2 classes
using GPT-OSS via Ollama.

Usage:
    python classify_endpoints.py --model gpt_oss_20b --base-url http://localhost:8777/v1
"""

import argparse
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from navigator.llm.judge import DBpediaCategoryJudge
from navigator.database.fetcher import WikiContentFetcher


def init_results_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS page_classifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            page_title TEXT NOT NULL,
            role TEXT NOT NULL,  -- 'start' or 'target'
            benchmark_id INTEGER NOT NULL,
            dbpedia_classes TEXT NOT NULL,  -- comma-separated Level 2 classes
            UNIQUE(page_title, role, benchmark_id)
        )
    """)
    conn.commit()


def main():
    parser = argparse.ArgumentParser(description="Classify benchmark endpoints into DBpedia classes")
    parser.add_argument("--model", default="gpt_oss_20b")
    parser.add_argument("--base-url", default="http://localhost:8777/v1")
    parser.add_argument("--benchmarks-db", default="data/tests.sqlite")
    parser.add_argument("--results-db", default="data/agent_results.sqlite")
    args = parser.parse_args()

    # Get the 100 benchmark IDs actually used
    res_conn = sqlite3.connect(args.results_db)
    benchmark_ids = [r[0] for r in res_conn.execute(
        "SELECT DISTINCT benchmark_id FROM agent_results"
    ).fetchall()]
    res_conn.close()

    # Get start/target pages
    bench_conn = sqlite3.connect(args.benchmarks_db)
    bench_conn.row_factory = sqlite3.Row
    init_results_table(bench_conn)

    placeholders = ",".join("?" * len(benchmark_ids))
    rows = bench_conn.execute(
        f"SELECT id, start_page, target_page FROM benchmark_endpoints WHERE id IN ({placeholders})",
        benchmark_ids,
    ).fetchall()

    print(f"Found {len(rows)} benchmarks to classify")

    # Collect unique pages to avoid duplicate classification
    pages_to_classify = {}  # page_title -> [(benchmark_id, role), ...]
    for row in rows:
        for role, col in [("start", "start_page"), ("target", "target_page")]:
            title = row[col]
            pages_to_classify.setdefault(title, []).append((row["id"], role))

    print(f"Unique pages to classify: {len(pages_to_classify)}")

    # Check which are already classified
    existing = set()
    for r in bench_conn.execute("SELECT page_title, benchmark_id, role FROM page_classifications").fetchall():
        existing.add((r[0], r[1], r[2]))

    # Init judge and fetcher
    judge = DBpediaCategoryJudge(
        model_name=args.model,
        backend="ollama",
        ollama_base_url=args.base_url,
        verbose=True,
    )
    fetcher = WikiContentFetcher()

    classified = 0
    skipped = 0
    cache = {}  # page_title -> dbpedia_classes list

    for i, (title, entries) in enumerate(pages_to_classify.items(), 1):
        # Check if all entries for this page are already done
        all_done = all((title, bid, role) in existing for bid, role in entries)
        if all_done:
            skipped += len(entries)
            continue

        # Classify once per unique page
        if title not in cache:
            intro = fetcher.fetch_introduction(title)
            if not intro:
                intro = "No introduction available."
            classes = judge.classify(title, intro)
            cache[title] = classes
        else:
            classes = cache[title]

        classes_str = ",".join(classes) if classes else "Unknown"

        # Insert for each (benchmark_id, role)
        for bid, role in entries:
            if (title, bid, role) in existing:
                continue
            bench_conn.execute(
                "INSERT OR IGNORE INTO page_classifications (page_title, role, benchmark_id, dbpedia_classes) VALUES (?, ?, ?, ?)",
                (title, role, bid, classes_str),
            )
            classified += 1

        bench_conn.commit()

        if i % 10 == 0 or i == len(pages_to_classify):
            print(f"Progress: {i}/{len(pages_to_classify)} unique pages")

    print(f"\nDone: {classified} classifications stored, {skipped} skipped (already existed)")
    bench_conn.close()


if __name__ == "__main__":
    main()
