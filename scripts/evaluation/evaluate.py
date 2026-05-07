#!/usr/bin/env python3
"""
Evaluate LLM models on Wikipedia navigation benchmarks.

Supports two backends:
  - openrouter (default): Uses OpenRouter API for cloud models
  - ollama: Uses local Ollama instance for small/local models

Usage:
    # Evaluate with OpenRouter (default)
    python evaluate.py --model openai/gpt-4o-mini --start-index 0 --end-index 10

    # Evaluate with local Ollama model
    python evaluate.py --model gpt-oss:latest --backend ollama --start-index 0 --end-index 5

    # Evaluate all benchmarks
    python evaluate.py --model anthropic/claude-3-5-haiku

    # Use specific benchmark file
    python evaluate.py --benchmarks outputs/my_benchmarks.json --model openai/gpt-4o-mini

    # Run with custom parameters
    python evaluate.py --model meta-llama/llama-3.1-8b-instruct --max-concurrent 10 --verbose

Available models via OpenRouter:
    - openai/gpt-4o-mini (default, fast & cheap)
    - openai/gpt-4o
    - anthropic/claude-3-5-haiku
    - anthropic/claude-3-5-sonnet
    - meta-llama/llama-3.1-8b-instruct
    - google/gemini-2.0-flash-exp

    See https://openrouter.ai/models for full list
"""

import argparse
import asyncio
import sys
import json
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from agentic_environment.models.openrouter_client import create_openrouter_client
from agentic_environment.runner import run_evaluation_range


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate LLM models on Wikipedia navigation benchmarks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--benchmarks",
        default="data/tests.sqlite",
        help="Path to benchmark database or JSON file (default: data/tests.sqlite)",
    )

    parser.add_argument(
        "--model",
        default="openai/gpt-4o-mini",
        help="Model identifier from OpenRouter (default: openai/gpt-4o-mini). "
             "See https://openrouter.ai/models for available models",
    )

    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Starting benchmark index (default: 0)",
    )

    parser.add_argument(
        "--end-index",
        type=int,
        help="Ending benchmark index (exclusive). If not specified, runs all benchmarks from start-index",
    )

    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=5,
        help="Maximum number of concurrent benchmark runs (default: 5)",
    )

    parser.add_argument(
        "--sdow-db",
        default="data/sdow.sqlite",
        help="Path to SDOW Wikipedia database (default: data/sdow.sqlite)",
    )

    parser.add_argument(
        "--results-db",
        default="data/agent_results.sqlite",
        help="Path to results database (default: data/agent_results.sqlite)",
    )

    parser.add_argument(
        "--backend",
        choices=["openrouter", "ollama", "vllm"],
        default="openrouter",
        help="Backend to use: 'openrouter' for cloud models, 'ollama' for local models, 'vllm' for vLLM server (default: openrouter)",
    )

    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Base URL for Ollama's native API (default: http://localhost:11434)",
    )

    parser.add_argument(
        "--vllm-url",
        default="http://localhost:8788/v1",
        help="Base URL for vLLM OpenAI-compatible API (default: http://localhost:8788/v1)",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress for each benchmark run",
    )

    parser.add_argument(
        "--logs",
        action="store_true",
        help="Enable JSON log file output to logs/runs/ directory (default: disabled)",
    )

    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Re-run benchmarks even if results already exist for this model (default: skip completed)",
    )

    parser.add_argument(
        "--reasoning",
        action="store_true",
        help="Enable reasoning/thinking traces for supported OpenRouter models (e.g., deepseek-r1, qwen3)",
    )

    parser.add_argument(
        "--table",
        default=None,
        help="Load benchmarks from a specific table in the database instead of benchmark_endpoints (e.g., 'final')",
    )

    args = parser.parse_args()

    # Validate arguments
    if not Path(args.benchmarks).exists():
        print(f"Error: Benchmark file not found: {args.benchmarks}", file=sys.stderr)
        print("\nGenerate benchmarks first:", file=sys.stderr)
        print("  python generate_benchmarks.py --num-samples 10", file=sys.stderr)
        return 1

    if not Path(args.sdow_db).exists():
        print(f"Error: SDOW database not found: {args.sdow_db}", file=sys.stderr)
        print("\nPlease ensure the SDOW database exists at data/sdow.sqlite", file=sys.stderr)
        return 1

    # Run evaluation
    try:
        print(f"\n🚀 Evaluating model: {args.model}")
        print(f"📊 Benchmarks: {args.benchmarks}")
        print(f"📍 Index range: {args.start_index} to {args.end_index or 'end'}")
        print(f"⚡ Concurrency: {args.max_concurrent}")
        print(f"🔧 Backend: {args.backend}")
        if args.backend == "ollama":
            print(f"🌐 Ollama URL: {args.ollama_url}")
        print()

        asyncio.run(
            run_evaluation_range(
                benchmark_source=args.benchmarks,
                model=args.model,
                start_index=args.start_index,
                end_index=args.end_index,
                max_concurrent=args.max_concurrent,
                sdow_db_path=args.sdow_db,
                agent_db_path=args.results_db,
                verbose=args.verbose,
                save_logs=args.logs,
                backend=args.backend,
                ollama_url=args.ollama_url,
                force_rerun=args.force_rerun,
                reasoning=args.reasoning,
                table=args.table,
                vllm_url=args.vllm_url,
            )
        )
        
        print("\n✅ Evaluation complete!")
        print(f"📁 Results saved to: {args.results_db}")
        return 0

    except KeyboardInterrupt:
        print("\n\n⏸️  Evaluation interrupted by user")
        return 130

    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
