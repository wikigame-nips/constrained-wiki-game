#!/usr/bin/env python3
"""
Standalone path verifier for agent navigation results.

Reads completed runs from the agent results database, verifies paths
against constraints using the PathVerifier, and updates the database
with verification results.

Usage:
    # Verify a specific run
    python verify.py --run-id <run_id> --verbose

    # Verify all runs for a model
    python verify.py --model openai/gpt-4o-mini --verbose

    # Verify all unverified runs
    python verify.py --verbose

    # Use custom database paths
    python verify.py --results-db data/agent_results.sqlite --benchmarks-db data/tests.sqlite --sdow-db data/sdow.sqlite
"""

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from agentic_environment.database import AgentDatabase
from agentic_environment.path_verifier import PathVerifier

from navigator.benchmark.database import BenchmarkDatabase
from navigator.database.sdow import ExtendedSDOWDatabase
from navigator.database.fetcher import WikiContentFetcher


async def verify_run(
    run: dict,
    agent_db: AgentDatabase,
    benchmark_db: BenchmarkDatabase,
    path_verifier: PathVerifier,
    verbose: bool = False,
) -> dict:
    """Verify a single run and update the database.

    Returns:
        Verification result dict from PathVerifier.verify_path()
    """
    run_id = run["run_id"]
    benchmark_id = run["benchmark_id"]

    # Get the path from agent_steps
    path = agent_db.get_run_path(run_id)
    if not path:
        if verbose:
            print(f"  Skipping {run_id}: no steps found")
        return {"skipped": True, "reason": "no_steps"}

    # Get constraints from benchmark database
    # Try by benchmark_id first; if not found, look up by integer primary key
    benchmark = benchmark_db.get_benchmark(benchmark_id)
    if not benchmark:
        try:
            cursor = benchmark_db.conn.cursor()
            cursor.execute(
                "SELECT benchmark_id FROM benchmark_endpoints WHERE id = ?",
                (int(benchmark_id),),
            )
            row = cursor.fetchone()
            if row:
                benchmark = benchmark_db.get_benchmark(row["benchmark_id"])
        except (ValueError, TypeError):
            pass
    if not benchmark:
        if verbose:
            print(f"  Skipping {run_id}: benchmark {benchmark_id} not found")
        return {"skipped": True, "reason": "benchmark_not_found"}

    constraints = benchmark.get("constraints", [])
    if not constraints:
        if verbose:
            print(f"  Skipping {run_id}: no constraints for benchmark {benchmark_id}")
        agent_db.update_verification(run_id, 0)
        return {"skipped": True, "reason": "no_constraints"}

    if verbose:
        print(f"\n  Verifying run: {run_id}")
        print(f"  Benchmark: {benchmark_id}")
        print(f"  Path length: {len(path)} pages")
        print(f"  Constraints: {', '.join(constraints)}")

    # Run verification
    verification = await path_verifier.verify_path(
        path=path,
        constraints=constraints,
        skip_first=True,
    )

    pages_with_restrictions = len(verification["violations_by_page"])
    agent_db.update_verification(run_id, pages_with_restrictions)

    # Update per-step verification in agent_steps
    step_results = verification.get("step_results", {})
    if step_results:
        steps = agent_db.get_run_steps(run_id)
        for step in steps:
            step_num = step["step_number"]
            page_title = step["next_page"]
            if page_title in step_results:
                sr = step_results[page_title]
                agent_db.update_step_verification(
                    run_id=run_id,
                    step_number=step_num,
                    constraint_valid=sr["valid"],
                    violated_constraints=sr["violated"],
                )

    if verbose:
        if verification["total_violations"] > 0:
            print(f"  Found {verification['total_violations']} violations in {pages_with_restrictions} pages")
            for page, viols in verification["violations_by_page"].items():
                print(f"    - {page}: {', '.join(viols)}")
        else:
            print(f"  Path is clean - no constraint violations")

    return verification


async def main_async(args):
    # Initialize databases
    agent_db = AgentDatabase(args.results_db)
    benchmark_db = BenchmarkDatabase(args.benchmarks_db)
    sdow_db = ExtendedSDOWDatabase(Path(args.sdow_db))
    fetcher = WikiContentFetcher()

    # Initialize path verifier (no LLM client needed, pass None)
    path_verifier = PathVerifier(
        llm_client=None,
        sdow_db=sdow_db,
        fetcher=fetcher,
        judge_provider="dbpedia",
        verbose=args.verbose,
        judge_kwargs={
            "model_name": args.judge_model,
            "ollama_base_url": args.judge_url,
        },
    )

    # Determine which runs to verify
    if args.run_id:
        run = agent_db.get_run(args.run_id)
        if not run:
            print(f"Error: Run '{args.run_id}' not found", file=sys.stderr)
            return 1
        runs = [run]
    elif args.model:
        runs = agent_db.get_runs_by_model(args.model)
        if not runs:
            print(f"No runs found for model '{args.model}'", file=sys.stderr)
            return 1
    else:
        runs = agent_db.get_unverified_runs()
        if not runs:
            print("No unverified runs found.")
            return 0

    print(f"Verifying {len(runs)} run(s) with concurrency={args.max_concurrent}...")

    verified = 0
    skipped = 0
    total_violations = 0
    semaphore = asyncio.Semaphore(args.max_concurrent)

    async def verify_one(run):
        async with semaphore:
            return run, await verify_run(
                run=run,
                agent_db=agent_db,
                benchmark_db=benchmark_db,
                path_verifier=path_verifier,
                verbose=args.verbose,
            )

    tasks = [asyncio.create_task(verify_one(run)) for run in runs]

    consecutive_errors = 0
    max_consecutive_errors = 5

    from tqdm.asyncio import tqdm as atqdm
    for coro in atqdm.as_completed(tasks, total=len(tasks), desc="Verifying"):
        try:
            run, result = await coro
            consecutive_errors = 0  # reset on success
            if result.get("skipped"):
                skipped += 1
            else:
                verified += 1
                total_violations += result.get("total_violations", 0)
        except Exception as e:
            consecutive_errors += 1
            print(f"  Error verifying run: {e}", file=sys.stderr)
            if args.verbose:
                import traceback
                traceback.print_exc()
            print(f"  Sleeping 10s before continuing... ({consecutive_errors}/{max_consecutive_errors})", file=sys.stderr)
            await asyncio.sleep(10)
            if consecutive_errors >= max_consecutive_errors:
                print(f"\n{max_consecutive_errors} consecutive errors — stopping. "
                      f"Re-run to resume unverified runs.", file=sys.stderr)
                for t in tasks:
                    t.cancel()
                break

    print(f"\nDone: {verified} verified, {skipped} skipped, {total_violations} total violations found")

    agent_db.close()
    benchmark_db.close()

    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Verify agent navigation paths against constraints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--results-db",
        default="data/agent_results.sqlite",
        help="Path to agent results database (default: data/agent_results.sqlite)",
    )
    parser.add_argument(
        "--benchmarks-db",
        default="data/tests.sqlite",
        help="Path to benchmarks database (default: data/tests.sqlite)",
    )
    parser.add_argument(
        "--sdow-db",
        default="data/sdow.sqlite",
        help="Path to SDOW Wikipedia database (default: data/sdow.sqlite)",
    )
    parser.add_argument(
        "--run-id",
        help="Verify a specific run by ID",
    )
    parser.add_argument(
        "--model",
        help="Verify all runs for a specific model",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=1,
        help="Maximum number of concurrent verifications (default: 1)",
    )
    parser.add_argument(
        "--judge-model",
        default="gpt-oss:latest",
        help="Model name for the DBpedia judge (default: gpt-oss:latest)",
    )
    parser.add_argument(
        "--judge-url",
        default="http://localhost:11434/v1",
        help="Base URL for the judge's OpenAI-compatible API (default: http://localhost:11434/v1 for Ollama)",
    )

    args = parser.parse_args()

    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
