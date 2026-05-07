#!/usr/bin/env python3
"""
Unified report script: auto-verifies unverified runs and prints per-model metrics.

Metrics:
  - Success rate: runs that reached target / total runs
  - Constraint violation rate: runs with >=1 violation / total runs
  - Path efficiency: avg(optimal_length / model_steps) across successful runs

Usage:
    python report.py --skip-verify
    python report.py --verbose
    python report.py --model openai/gpt-4o-mini --model anthropic/claude-sonnet-4.6
"""

import argparse
import asyncio
import sqlite3
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from agentic_environment.database import AgentDatabase
from navigator.benchmark.database import BenchmarkDatabase
from scripts.evaluation.verify import verify_run

from agentic_environment.path_verifier import PathVerifier
from navigator.database.sdow import ExtendedSDOWDatabase
from navigator.database.fetcher import WikiContentFetcher


async def auto_verify(agent_db, benchmark_db, sdow_db_path, verbose=False,
                      judge_model="gpt-oss:latest", judge_url="http://localhost:11434/v1"):
    """Verify all unverified runs (pages_with_restrictions == 0)."""
    runs = agent_db.get_unverified_runs()
    if not runs:
        if verbose:
            print("No unverified runs found.")
        return

    print(f"Auto-verifying {len(runs)} unverified run(s)...")

    sdow_db = ExtendedSDOWDatabase(Path(sdow_db_path))
    fetcher = WikiContentFetcher()
    path_verifier = PathVerifier(
        llm_client=None,
        sdow_db=sdow_db,
        fetcher=fetcher,
        judge_provider="dbpedia",
        verbose=verbose,
        judge_kwargs={
            "model_name": judge_model,
            "ollama_base_url": judge_url,
        },
    )

    verified = 0
    skipped = 0
    errors = 0

    for run in runs:
        try:
            result = await verify_run(
                run=run,
                agent_db=agent_db,
                benchmark_db=benchmark_db,
                path_verifier=path_verifier,
                verbose=verbose,
            )
            if result.get("skipped"):
                skipped += 1
            else:
                verified += 1
        except Exception as e:
            errors += 1
            print(f"  Error verifying {run['run_id']}: {e}", file=sys.stderr)

    print(f"Verification done: {verified} verified, {skipped} skipped, {errors} errors\n")


def get_optimal_lengths(benchmarks_db_path):
    """Return {benchmark_pk: optimal_step_count} from the solution_steps table.

    Keys are the integer primary key (as string) from benchmark_endpoints,
    matching the benchmark_id stored in agent_results.
    """
    conn = sqlite3.connect(benchmarks_db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT be.id as pk, COUNT(*) as step_count
        FROM solution_steps ss
        JOIN benchmark_endpoints be ON ss.benchmark_id = be.benchmark_id
        GROUP BY be.id
    """)
    result = {str(row["pk"]): row["step_count"] for row in cursor.fetchall()}
    conn.close()
    return result


def get_all_models(agent_db):
    """Return sorted list of distinct model names."""
    cursor = agent_db.conn.cursor()
    cursor.execute("SELECT DISTINCT model FROM agent_results ORDER BY model")
    return [row["model"] for row in cursor.fetchall()]


def compute_metrics(agent_db, models, optimal_lengths):
    """Compute per-model metrics and return list of result dicts."""
    results = []

    for model in models:
        runs = agent_db.get_runs_by_model(model)
        if not runs:
            continue

        total = len(runs)
        reached = sum(1 for r in runs if r["reached_end"] == 1)
        violations = sum(1 for r in runs if (r["pages_with_restrictions"] or 0) > 0)
        # Success = reached target AND zero constraint violations
        successes = sum(
            1 for r in runs
            if r["reached_end"] == 1 and (r["pages_with_restrictions"] or 0) == 0
        )

        # Path efficiency: avg(optimal / model_steps) for successful runs
        efficiencies = []
        for r in runs:
            if r["reached_end"] != 1 or (r["pages_with_restrictions"] or 0) > 0:
                continue
            optimal = optimal_lengths.get(str(r["benchmark_id"]))
            if optimal and r["total_steps"] > 0:
                efficiencies.append(optimal / r["total_steps"])

        avg_efficiency = sum(efficiencies) / len(efficiencies) if efficiencies else None

        results.append({
            "model": model,
            "total": total,
            "reached": reached,
            "reached_rate": reached / total,
            "successes": successes,
            "success_rate": successes / total,
            "violations": violations,
            "violation_rate": violations / total,
            "avg_efficiency": avg_efficiency,
        })

    return results


def print_table(results):
    """Print a formatted results table."""
    if not results:
        print("No results to display.")
        return

    # Column widths
    model_w = max(len(r["model"]) for r in results)
    model_w = max(model_w, len("Model"))

    header = (
        f"{'Model':<{model_w}} | {'Runs':>4} | {'Reached':>7} | "
        f"{'Success':>7} | {'Violations':>10} | {'Avg Efficiency':>14}"
    )
    sep = "-" * len(header)

    print(sep)
    print(header)
    print(sep)

    results.sort(key=lambda r: r["success_rate"], reverse=True)

    for r in results:
        eff_str = f"{r['avg_efficiency']:.2f}" if r["avg_efficiency"] is not None else "N/A"
        print(
            f"{r['model']:<{model_w}} | {r['total']:>4} | "
            f"{r['reached_rate']:>6.1%} | "
            f"{r['success_rate']:>6.1%} | "
            f"{r['violation_rate']:>9.1%} | "
            f"{eff_str:>14}"
        )

    print(sep)


async def main_async(args):
    agent_db = AgentDatabase(args.results_db)
    benchmark_db = BenchmarkDatabase(args.benchmarks_db)

    # Auto-verify phase
    if not args.skip_verify:
        await auto_verify(
            agent_db, benchmark_db, args.sdow_db, verbose=args.verbose,
            judge_model=args.judge_model, judge_url=args.judge_url,
        )

    # Determine models to report on
    if args.model:
        models = args.model
    else:
        models = get_all_models(agent_db)

    if not models:
        print("No models found in database.")
        agent_db.close()
        benchmark_db.close()
        return 1

    # Compute and print
    optimal_lengths = get_optimal_lengths(args.benchmarks_db)
    results = compute_metrics(agent_db, models, optimal_lengths)
    print_table(results)

    agent_db.close()
    benchmark_db.close()
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Auto-verify runs and print per-model results table",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model",
        action="append",
        help="Filter to specific model(s). Repeatable. If omitted, report on all.",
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
        "--skip-verify",
        action="store_true",
        help="Skip auto-verification, only report on existing data",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-run details during verification",
    )
    parser.add_argument(
        "--judge-model",
        default="gpt-oss:latest",
        help="Model name for the DBpedia judge (default: gpt-oss:latest)",
    )
    parser.add_argument(
        "--judge-url",
        default="http://localhost:11434/v1",
        help="Base URL for the judge's OpenAI-compatible API (default: http://localhost:11434/v1)",
    )
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
