#!/usr/bin/env python3
"""
Evaluate restriction reasoning quality for agent navigation steps.

Cross-references each model's restriction_reasoning with ground truth
(constraint_valid) to measure deductive reasoning capability.

- Type 3 (constraint_valid=0): Self-contradictory reasoning — model acknowledged
  the violation risk but selected the node anyway.
- Type 2 (constraint_valid=1): Wrong reasoning, correct prediction — model's logic
  was flawed but the outcome was right.

Uses OpenRouter with a configurable judge model.

Usage:
    python evaluate_reasoning.py --model openai/gpt-4o-mini --max-concurrent 30
    python evaluate_reasoning.py --model anthropic/claude-3.5-haiku --max-concurrent 20
"""

import argparse
import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv()

from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as atqdm

from agentic_environment.database import AgentDatabase
from agentic_environment.prompts.reasoning_evaluation import (
    build_type2_system_prompt,
    build_type2_user_prompt,
    build_type3_system_prompt,
    build_type3_user_prompt,
)


def load_evaluable_steps(agent_db: AgentDatabase, benchmarks_db_path: str) -> list:
    """Load steps that have restriction_reasoning and constraint_valid set.

    Attaches the benchmarks database to get constraint names per benchmark.

    Returns:
        List of dicts with keys: run_id, step_number, next_page, restriction_reasoning,
        constraint_valid, model, constraint_name
    """
    cursor = agent_db.conn.cursor()

    # Attach benchmarks DB to get constraint names
    cursor.execute("ATTACH DATABASE ? AS benchmarks", (benchmarks_db_path,))

    cursor.execute("""
        SELECT
            s.run_id,
            s.step_number,
            s.next_page,
            s.restriction_reasoning,
            s.constraint_valid,
            r.model,
            r.benchmark_id,
            bc.constraint_name
        FROM agent_steps s
        JOIN agent_results r ON s.run_id = r.run_id
        LEFT JOIN benchmarks.benchmark_constraints bc ON r.benchmark_id = bc.benchmark_id
        WHERE s.constraint_valid IS NOT NULL
          AND s.restriction_reasoning IS NOT NULL
          AND s.restriction_reasoning != ''
          AND s.constraint_valid IN (0, 1)
    """)

    rows = cursor.fetchall()
    cursor.execute("DETACH DATABASE benchmarks")

    # Group constraints per step (a step may have multiple constraints)
    step_map = {}
    for row in rows:
        key = (row["run_id"], row["step_number"])
        if key not in step_map:
            step_map[key] = {
                "run_id": row["run_id"],
                "step_number": row["step_number"],
                "next_page": row["next_page"],
                "restriction_reasoning": row["restriction_reasoning"],
                "constraint_valid": row["constraint_valid"],
                "model": row["model"],
                "benchmark_id": row["benchmark_id"],
                "constraint_names": [],
            }
        if row["constraint_name"]:
            step_map[key]["constraint_names"].append(row["constraint_name"])

    return list(step_map.values())


async def evaluate_step(
    client: AsyncOpenAI,
    model: str,
    step: dict,
) -> dict:
    """Evaluate a single step's restriction reasoning.

    Returns:
        Dict with run_id, step_number, eval_type, result_json
    """
    constraint_valid = step["constraint_valid"]
    restriction_reasoning = step["restriction_reasoning"]
    next_page = step["next_page"]
    # Use first constraint name or "unknown"
    restricted_category = ", ".join(step["constraint_names"]) if step["constraint_names"] else "unknown"

    if constraint_valid == 0:
        # Type 3: self-contradictory reasoning
        eval_type = "type3"
        system_prompt = build_type3_system_prompt()
        user_prompt = build_type3_user_prompt(next_page, restricted_category, restriction_reasoning)
    else:
        # Type 2: unsound reasoning on correct prediction
        eval_type = "type2"
        system_prompt = build_type2_system_prompt()
        user_prompt = build_type2_user_prompt(next_page, restricted_category, restriction_reasoning)

    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=300,
    )

    result_text = response.choices[0].message.content.strip()

    # Try to parse JSON, handle markdown code blocks
    if result_text.startswith("```"):
        # Strip markdown code fences
        lines = result_text.split("\n")
        result_text = "\n".join(
            line for line in lines if not line.startswith("```")
        ).strip()

    result_json = json.loads(result_text)

    return {
        "run_id": step["run_id"],
        "step_number": step["step_number"],
        "eval_type": eval_type,
        "result_json": json.dumps(result_json),
    }


async def main_async(args):
    # Initialize database
    agent_db = AgentDatabase(args.results_db)

    # Load steps to evaluate
    print("Loading evaluable steps...")
    all_steps = load_evaluable_steps(agent_db, args.benchmarks_db)
    print(f"Found {len(all_steps)} steps with restriction reasoning and verification")

    # Count by type
    type3_count = sum(1 for s in all_steps if s["constraint_valid"] == 0)
    type2_count = sum(1 for s in all_steps if s["constraint_valid"] == 1)
    print(f"  Type 3 (constraint violated): {type3_count}")
    print(f"  Type 2 (constraint valid):    {type2_count}")

    # Filter out already-evaluated steps
    already_evaluated = agent_db.get_evaluated_steps()
    steps = [
        s for s in all_steps
        if (s["run_id"], s["step_number"]) not in already_evaluated
    ]
    print(f"Already evaluated: {len(already_evaluated)}, remaining: {len(steps)}")

    if not steps:
        print("Nothing to evaluate.")
        print_summary(agent_db)
        agent_db.close()
        return 0

    # Initialize OpenAI client (OpenRouter-compatible)
    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: No API key provided. Use --api-key or set OPENROUTER_API_KEY.", file=sys.stderr)
        return 1

    client = AsyncOpenAI(
        base_url=args.base_url,
        api_key=api_key,
    )

    semaphore = asyncio.Semaphore(args.max_concurrent)
    batch_buffer = []
    batch_size = 50
    consecutive_errors = 0
    max_consecutive_errors = 5

    async def eval_one(step):
        async with semaphore:
            return await evaluate_step(client, args.model, step)

    tasks = [asyncio.create_task(eval_one(step)) for step in steps]

    evaluated = 0
    errors = 0

    for coro in atqdm.as_completed(tasks, total=len(tasks), desc="Evaluating reasoning"):
        try:
            result = await coro
            consecutive_errors = 0
            batch_buffer.append((
                result["run_id"],
                result["step_number"],
                result["eval_type"],
                result["result_json"],
            ))
            evaluated += 1

            # Batch commit
            if len(batch_buffer) >= batch_size:
                agent_db.insert_reasoning_evaluations_batch(batch_buffer)
                batch_buffer.clear()

        except json.JSONDecodeError as e:
            errors += 1
            print(f"\n  JSON parse error: {e}", file=sys.stderr)
        except Exception as e:
            consecutive_errors += 1
            errors += 1
            print(f"\n  Error: {e}", file=sys.stderr)
            if consecutive_errors >= max_consecutive_errors:
                print(
                    f"\n{max_consecutive_errors} consecutive errors — stopping. "
                    f"Re-run to resume.",
                    file=sys.stderr,
                )
                for t in tasks:
                    t.cancel()
                break

    # Flush remaining buffer
    if batch_buffer:
        agent_db.insert_reasoning_evaluations_batch(batch_buffer)
        batch_buffer.clear()

    print(f"\nDone: {evaluated} evaluated, {errors} errors")

    print_summary(agent_db)

    agent_db.close()
    return 0


def print_summary(agent_db: AgentDatabase):
    """Print per-model summary of reasoning evaluation results."""
    print("\n" + "=" * 70)
    print("REASONING EVALUATION SUMMARY")
    print("=" * 70)

    # Type 3 summary
    type3_evals = agent_db.get_reasoning_evaluations(eval_type="type3")
    if type3_evals:
        print("\n--- Type 3: Self-contradictory reasoning (constraint violated) ---")
        model_stats = defaultdict(lambda: {"total": 0, "self_contradictory": 0})
        for ev in type3_evals:
            result = json.loads(ev["result_json"])
            model_stats[ev["model"]]["total"] += 1
            if result.get("is_self_contradictory"):
                model_stats[ev["model"]]["self_contradictory"] += 1

        for model in sorted(model_stats):
            stats = model_stats[model]
            pct = stats["self_contradictory"] / stats["total"] * 100 if stats["total"] > 0 else 0
            print(f"  {model}: {stats['self_contradictory']}/{stats['total']} self-contradictory ({pct:.1f}%)")

    # Type 2 summary
    type2_evals = agent_db.get_reasoning_evaluations(eval_type="type2")
    if type2_evals:
        print("\n--- Type 2: Unsound reasoning (constraint valid) ---")
        model_stats = defaultdict(lambda: {"total": 0, "unsound": 0})
        for ev in type2_evals:
            result = json.loads(ev["result_json"])
            model_stats[ev["model"]]["total"] += 1
            if not result.get("reasoning_sound"):
                model_stats[ev["model"]]["unsound"] += 1

        for model in sorted(model_stats):
            stats = model_stats[model]
            pct = stats["unsound"] / stats["total"] * 100 if stats["total"] > 0 else 0
            print(f"  {model}: {stats['unsound']}/{stats['total']} unsound reasoning ({pct:.1f}%)")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate restriction reasoning quality using an LLM judge",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--model",
        default="openai/gpt-4o-mini",
        help="Judge model name on OpenRouter (default: openai/gpt-4o-mini)",
    )
    parser.add_argument(
        "--base-url",
        default="https://openrouter.ai/api/v1",
        help="OpenAI-compatible base URL (default: https://openrouter.ai/api/v1)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (default: OPENROUTER_API_KEY env var)",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=30,
        help="Maximum concurrent API requests (default: 30)",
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

    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
