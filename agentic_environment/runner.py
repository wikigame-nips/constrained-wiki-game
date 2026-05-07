"""
Async benchmark runner for parallel execution.
"""

import asyncio
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from tqdm.asyncio import tqdm

from .models.vllm_client import VLLMClient, create_client
from .models.openrouter_client import create_openrouter_client
from .models.schemas import AgentRunResult
from .agent import run_agent_on_benchmark


async def run_benchmark(
    benchmark: Dict[str, Any],
    provider: str = "openai",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    sdow_db_path: str = "data/sdow.sqlite",
    agent_db_path: str = "data/agent_results.sqlite",
    verbose: bool = False,
    continue_on_retry_exhaustion: bool = False,
) -> AgentRunResult:
    """
    Run a single benchmark.

    Args:
        benchmark: Benchmark dict with start_page, target_page, constraints
        provider: 'vllm', 'openai', or 'anthropic'
        model: Model name
        base_url: Base URL for vLLM server
        sdow_db_path: Path to SDOW database
        agent_db_path: Path to agent results database
        verbose: Print progress

    Returns:
        AgentRunResult
    """
    client = create_client(provider=provider, model=model, base_url=base_url)

    try:
        result = await run_agent_on_benchmark(
            benchmark=benchmark,
            llm_client=client,
            sdow_db_path=sdow_db_path,
            agent_db_path=agent_db_path,
            verbose=verbose,
            continue_on_retry_exhaustion=continue_on_retry_exhaustion,
        )
        return result
    finally:
        await client.close()


async def run_benchmarks_parallel(
    benchmarks: List[Dict[str, Any]],
    provider: str = "openai",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_concurrent: int = 5,
    sdow_db_path: str = "data/sdow.sqlite",
    agent_db_path: str = "data/agent_results.sqlite",
    verbose: bool = False,
    continue_on_retry_exhaustion: bool = False,
) -> List[AgentRunResult]:
    """
    Run multiple benchmarks in parallel.

    Args:
        benchmarks: List of benchmark dicts
        provider: 'vllm', 'openai', or 'anthropic'
        model: Model name
        base_url: Base URL for vLLM server
        max_concurrent: Maximum number of concurrent runs
        sdow_db_path: Path to SDOW database
        agent_db_path: Path to agent results database
        verbose: Print individual run progress

    Returns:
        List of AgentRunResults
    """
    # Create semaphore to limit concurrency
    semaphore = asyncio.Semaphore(max_concurrent)

    async def run_with_semaphore(benchmark: Dict[str, Any]) -> AgentRunResult:
        async with semaphore:
            return await run_benchmark(
                benchmark=benchmark,
                provider=provider,
                model=model,
                base_url=base_url,
                sdow_db_path=sdow_db_path,
                agent_db_path=agent_db_path,
                verbose=verbose,
                continue_on_retry_exhaustion=continue_on_retry_exhaustion,
            )

    # Run all benchmarks with progress bar
    print(f"Running {len(benchmarks)} benchmarks with max {max_concurrent} concurrent...")

    tasks = [run_with_semaphore(b) for b in benchmarks]

    # Use tqdm for progress tracking
    results = []
    for coro in tqdm.as_completed(tasks, total=len(benchmarks), desc="Benchmarks"):
        result = await coro
        results.append(result)

    return results


async def run_evaluation_range(
    benchmark_source: str,
    model: str = "openai/gpt-4o-mini",
    start_index: int = 0,
    end_index: Optional[int] = None,
    max_concurrent: int = 5,
    sdow_db_path: str = "data/sdow.sqlite",
    agent_db_path: str = "data/agent_results.sqlite",
    verbose: bool = False,
    save_logs: bool = False,
    backend: str = "openrouter",
    ollama_url: str = "http://localhost:11434",
    force_rerun: bool = False,
    reasoning: bool = False,
    table: Optional[str] = None,
    vllm_url: str = "http://localhost:8788/v1",
):
    """
    Run evaluation on a range of benchmarks.

    Args:
        benchmark_source: Path to benchmark database (SQLite) or JSON file
        model: Model identifier (e.g., 'openai/gpt-4o-mini' for OpenRouter, 'gpt-oss:latest' for Ollama)
        start_index: Starting benchmark index
        end_index: Ending benchmark index (exclusive). If None, runs to end
        max_concurrent: Maximum concurrent runs
        sdow_db_path: Path to SDOW database
        agent_db_path: Path to agent results database
        verbose: Print individual run details
        save_logs: If True, save JSON log file to logs/runs/ directory
        backend: 'openrouter' or 'ollama'
        ollama_url: Base URL for Ollama's native API
        force_rerun: If True, re-run benchmarks even if results already exist
        reasoning: Enable reasoning/thinking traces for OpenRouter models
    """
    import time
    evaluation_start_time = time.time()
    
    # Load benchmarks
    if benchmark_source.endswith('.json'):
        benchmarks = load_benchmarks_from_json(benchmark_source)
    else:
        # Load from database
        from navigator.benchmark.database import BenchmarkDatabase
        db = BenchmarkDatabase(benchmark_source)
        if table:
            # Load benchmark_ids from a custom table (e.g. 'final')
            import sqlite3
            cursor = db.conn.cursor()
            cursor.execute(f"SELECT DISTINCT benchmark_id FROM [{table}]")
            bids = [row["benchmark_id"] for row in cursor.fetchall()]
            all_benchmarks = [db.get_benchmark(bid) for bid in bids]
            all_benchmarks = [b for b in all_benchmarks if b is not None]
        else:
            all_benchmarks = db.get_all_benchmarks()
        benchmarks = [{'id': b['benchmark_id'], **b} for b in all_benchmarks]
        db.close()
    
    # Slice benchmarks by index range
    if end_index is None:
        end_index = len(benchmarks)
    
    benchmarks_to_run = benchmarks[start_index:end_index]

    print(f"Loaded {len(benchmarks)} total benchmarks")
    print(f"Running indices {start_index} to {end_index} ({len(benchmarks_to_run)} benchmarks)")

    # Skip already-completed benchmarks unless --force-rerun
    if not force_rerun:
        from .database import AgentDatabase
        agent_db = AgentDatabase(agent_db_path)
        completed_ids = agent_db.get_completed_benchmark_ids(model)
        agent_db.close()

        if completed_ids:
            before_count = len(benchmarks_to_run)
            benchmarks_to_run = [
                b for b in benchmarks_to_run
                if b.get('id', b.get('benchmark_id')) not in completed_ids
            ]
            skipped = before_count - len(benchmarks_to_run)
            if skipped > 0:
                print(f"Skipping {skipped} already-completed benchmarks (use --force-rerun to override)")

    if not benchmarks_to_run:
        print("All benchmarks in this range already have results. Nothing to run.")
        return []

    print(f"\nUsing {backend} model: {model}")

    # Create tasks with appropriate client
    semaphore = asyncio.Semaphore(max_concurrent)

    def _create_client_for_backend():
        """Create the appropriate client based on backend."""
        if backend == "ollama":
            from .models.ollama_client import OllamaClient
            return OllamaClient(model=model, base_url=ollama_url, stream=verbose)
        elif backend == "vllm":
            return create_client(provider="vllm", model=model, base_url=vllm_url)
        else:
            return create_openrouter_client(model=model, reasoning=reasoning)

    async def run_single(benchmark: Dict[str, Any]) -> AgentRunResult:
        async with semaphore:
            client = _create_client_for_backend()
            try:
                result = await run_agent_on_benchmark(
                    benchmark=benchmark,
                    llm_client=client,
                    sdow_db_path=sdow_db_path,
                    agent_db_path=agent_db_path,
                    verbose=verbose,
                    continue_on_retry_exhaustion=False,
                )
                return result
            finally:
                await client.close()

    # Run all benchmarks with progress bar
    tasks = [run_single(b) for b in benchmarks_to_run]
    results = []
    for coro in tqdm.as_completed(tasks, total=len(benchmarks_to_run), desc="Benchmarks"):
        result = await coro
        results.append(result)

    total_evaluation_time = time.time() - evaluation_start_time
    print_summary(results, total_evaluation_time)
    
    # Optionally save JSON logs
    if save_logs:
        from datetime import datetime
        log_dir = Path("logs/runs")
        log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = model.replace("/", "_")
        log_file = log_dir / f"run_{model_name}_{timestamp}.json"
        
        # Convert results to JSON-serializable format
        results_data = [
            {
                "benchmark_id": r.benchmark_id,
                "success": r.success,
                "steps_taken": r.steps_taken,
                "total_time_seconds": r.total_time_seconds,
                "tokens_used": r.tokens_used,
                "error_message": r.error_message,
                "path": r.path,
            }
            for r in results
        ]
        
        log_data = {
            "metadata": {
                "model": model,
                "backend": backend,
                "start_index": start_index,
                "end_index": end_index,
                "timestamp": datetime.now().isoformat(),
                "total_runs": len(results),
            },
            "results": results_data,
        }
        
        with open(log_file, 'w') as f:
            json.dump(log_data, f, indent=2)
        
        print(f"\n📁 Saved evaluation log: {log_file}")
    
    return results


def load_benchmarks_from_json(json_path: str) -> List[Dict[str, Any]]:
    """
    Load benchmarks from a JSON file.

    Args:
        json_path: Path to JSON file with benchmarks

    Returns:
        List of benchmark dicts
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    # Handle different JSON structures
    if "samples" in data:
        return data["samples"]
    elif isinstance(data, list):
        return data
    else:
        raise ValueError(f"Unexpected JSON structure in {json_path}")


def print_summary(results: List[AgentRunResult], total_evaluation_time: Optional[float] = None):
    """
    Print summary statistics for benchmark results.

    Args:
        results: List of AgentRunResults
        total_evaluation_time: Total wall-clock time for entire evaluation run
    """
    total = len(results)
    successful = sum(1 for r in results if r.success)
    failed = total - successful

    total_steps = sum(r.steps_taken for r in results)
    avg_steps = total_steps / total if total > 0 else 0

    successful_steps = sum(r.steps_taken for r in results if r.success)
    avg_successful_steps = (
        successful_steps / successful if successful > 0 else 0
    )

    avg_time = sum(r.total_time_seconds for r in results) / total if total > 0 else 0

    total_tokens = sum(r.tokens_used for r in results if r.tokens_used)
    avg_tokens = total_tokens / total if total > 0 else 0

    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"Total runs:           {total}")
    print(f"Successful:           {successful} ({successful/total*100:.1f}%)")
    print(f"Failed:               {failed} ({failed/total*100:.1f}%)")
    print(f"")
    print(f"Average steps:        {avg_steps:.1f}")
    print(f"Avg steps (success):  {avg_successful_steps:.1f}")
    print(f"Average time/run:     {avg_time:.1f}s")
    print(f"Average tokens:       {avg_tokens:.0f}")
    print(f"")
    if total_evaluation_time:
        print(f"Total time:           {total_evaluation_time:.1f}s ({total_evaluation_time/60:.1f}m)")
    print(f"Total tokens:         {total_tokens:,}")

    # Failure reasons
    if failed > 0:
        print(f"\nFailure reasons:")
        error_counts: Dict[str, int] = {}
        for r in results:
            if not r.success and r.error_message:
                # Simplify error message
                if "Exceeded maximum" in r.error_message:
                    error_counts["Max steps exceeded"] = (
                        error_counts.get("Max steps exceeded", 0) + 1
                    )
                elif "invalid page" in r.error_message.lower():
                    error_counts["Invalid page choice"] = (
                        error_counts.get("Invalid page choice", 0) + 1
                    )
                elif "No outgoing links" in r.error_message:
                    error_counts["No outgoing links"] = (
                        error_counts.get("No outgoing links", 0) + 1
                    )
                else:
                    error_counts["Other"] = error_counts.get("Other", 0) + 1

        for error, count in sorted(
            error_counts.items(), key=lambda x: x[1], reverse=True
        ):
            print(f"  - {error}: {count}")

    print("=" * 70 + "\n")


# Convenience function for CLI usage
async def run_evaluation(
    benchmark_file: str,
    provider: str = "openai",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_concurrent: int = 5,
    verbose: bool = False,
):
    """
    Run evaluation from command line.

    Args:
        benchmark_file: Path to JSON file with benchmarks
        provider: 'vllm', 'openai', or 'anthropic'
        model: Model name
        base_url: Base URL for vLLM
        max_concurrent: Maximum concurrent runs
        verbose: Print individual run details
    """
    print(f"Loading benchmarks from {benchmark_file}...")
    benchmarks = load_benchmarks_from_json(benchmark_file)
    print(f"Loaded {len(benchmarks)} benchmarks")

    print(f"\nUsing provider: {provider}")
    if model:
        print(f"Model: {model}")
    if base_url:
        print(f"Base URL: {base_url}")

    results = await run_benchmarks_parallel(
        benchmarks=benchmarks,
        provider=provider,
        model=model,
        base_url=base_url,
        max_concurrent=max_concurrent,
        verbose=verbose,
    )

    print_summary(results)

    return results
