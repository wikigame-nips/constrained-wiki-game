#!/usr/bin/env python3
"""
Pre-populate page introductions for all benchmark start/target pages.

Looks up each page in sdow's page_content cache first.  For pages without
a cached introduction, fetches from the Wikipedia API and stores the result
back in sdow's page_content table.

Usage:
    python fetch_intros.py
    python fetch_intros.py --benchmarks-db data/tests.sqlite --sdow-db data/sdow.sqlite
    python fetch_intros.py --batch-size 20 --verbose
"""

import argparse
import sqlite3
import sys
from pathlib import Path

from tqdm import tqdm

from navigator.database.sdow import ExtendedSDOWDatabase
from navigator.database.fetcher import WikiContentFetcher


def get_benchmark_pages(benchmarks_db_path: str) -> set:
    """Return the set of all unique start_page and target_page values."""
    conn = sqlite3.connect(benchmarks_db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT DISTINCT start_page FROM benchmark_endpoints "
        "UNION "
        "SELECT DISTINCT target_page FROM benchmark_endpoints"
    )
    pages = {row[0] for row in cursor.fetchall()}
    conn.close()
    return pages


def get_cached_page_ids(sdow_db: ExtendedSDOWDatabase) -> set:
    """Return the set of page_ids that already have content cached."""
    sdow_db.cursor.execute("SELECT page_id FROM page_content")
    return {row[0] for row in sdow_db.cursor.fetchall()}


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Wikipedia introductions for all benchmark pages",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--benchmarks-db", default="data/tests.sqlite",
        help="Path to benchmarks database",
    )
    parser.add_argument(
        "--sdow-db", default="data/sdow.sqlite",
        help="Path to SDOW database",
    )
    parser.add_argument(
        "--batch-size", type=int, default=20,
        help="Wikipedia API batch size (max 50, default 20)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print per-page progress",
    )
    args = parser.parse_args()

    sdow_db = ExtendedSDOWDatabase(Path(args.sdow_db))
    fetcher = WikiContentFetcher(sdow_db=sdow_db)

    # Get all benchmark pages
    all_pages = get_benchmark_pages(args.benchmarks_db)
    print(f"Benchmark pages: {len(all_pages)}")

    # Find which pages still need fetching — bulk lookup instead of per-page queries
    cached_ids = get_cached_page_ids(sdow_db)

    # Build title→id map in one query using batched IN clauses
    title_to_id = {}
    sorted_pages = sorted(all_pages)
    batch_sz = 500
    for i in range(0, len(sorted_pages), batch_sz):
        batch = sorted_pages[i:i + batch_sz]
        placeholders = ",".join("?" * len(batch))
        sdow_db.cursor.execute(
            f"SELECT id, title FROM pages WHERE title IN ({placeholders})",
            batch,
        )
        for row in sdow_db.cursor.fetchall():
            title_to_id[row[1]] = row[0]

    to_fetch = []
    already_cached = 0
    not_in_sdow = 0

    for title in sorted_pages:
        page_id = title_to_id.get(title)
        if page_id is None:
            not_in_sdow += 1
            continue
        if page_id in cached_ids:
            already_cached += 1
            continue
        to_fetch.append((title, page_id))

    print(f"Already cached: {already_cached}")
    print(f"Not in sdow pages table: {not_in_sdow}")
    print(f"To fetch from Wikipedia API: {len(to_fetch)}")

    if not to_fetch:
        print("Nothing to fetch.")
        return 0

    # Fetch in batches via the Wikipedia API
    batch_size = args.batch_size
    fetched = 0
    failed = 0

    pbar = tqdm(total=len(to_fetch), desc="Fetching intros", unit="page")

    for i in range(0, len(to_fetch), batch_size):
        batch = to_fetch[i:i + batch_size]
        titles = [t for t, _ in batch]
        id_map = {t: pid for t, pid in batch}

        results = fetcher.batch_fetch_introductions(titles)

        for title, intro in results.items():
            page_id = id_map[title]
            if intro:
                sdow_db.cache_page_content(page_id, intro, fetch_method="wikipedia_api")
                fetched += 1
                if args.verbose:
                    tqdm.write(f"  OK: {title} ({len(intro)} chars)")
            else:
                failed += 1
                if args.verbose:
                    tqdm.write(f"  FAIL: {title}")

        pbar.update(len(batch))
        pbar.set_postfix(fetched=fetched, failed=failed)

    pbar.close()
    print(f"\nDone: {fetched} fetched, {failed} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
