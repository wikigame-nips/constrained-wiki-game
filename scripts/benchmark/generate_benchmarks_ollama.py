#!/usr/bin/env python3
"""
Generate benchmarks using Ollama backend with gpt-oss:20b model.

Usage:
    python generate_benchmarks_ollama.py --num-samples 10
"""

import sys
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from navigator.benchmark.generator import BenchmarkGenerator
from navigator.llm import create_judge


def main():
    parser = argparse.ArgumentParser(
        description="Generate benchmarks using Ollama backend"
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/sdow.sqlite"),
        help="Path to SDOW Wikipedia database",
    )
    parser.add_argument(
        "--benchmark-db",
        type=str,
        default="data/tests.sqlite",
        help="Path to benchmark storage database",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of benchmark samples to generate",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/benchmark.json"),
        help="Path to output JSON file",
    )
    parser.add_argument(
        "--min-indegree",
        type=int,
        default=10,
        help="Minimum incoming links for target pages (default: 10). "
        "Higher = easier benchmarks (50-100), lower = harder (10-20)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-oss:20b",
        help="Ollama model name (default: gpt-oss:20b)",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default="http://localhost:11434/v1",
        help="Ollama API URL (default: http://localhost:11434/v1)",
    )
    parser.add_argument(
        "--logs",
        action="store_true",
        help="Enable JSON log file output to logs/benchmark/ directory",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=1,
        help="Number of samples to generate in parallel (default: 1)",
    )
    args = parser.parse_args()

    if not args.database.exists():
        print(f"Error: Database not found: {args.database}", file=sys.stderr)
        return 1

    try:
        print(f"\n🚀 Starting benchmark generation with Ollama")
        print(f"📦 Model: {args.model}")
        print(f"🔗 Ollama URL: {args.ollama_url}")
        print(f"📊 Samples: {args.num_samples}")
        print(f"🎯 Min indegree: {args.min_indegree}")
        print(f"⚡ Concurrency: {args.max_concurrent}")
        print()

        # Create judge with Ollama backend
        judge = create_judge(
            provider="dbpedia",
            model_name=args.model,
            backend="ollama",
            ollama_base_url=args.ollama_url,
            verbose=True,
        )

        # Create generator with the Ollama judge
        generator = BenchmarkGenerator(
            db_path=args.database,
            benchmark_db_path=args.benchmark_db,
            verbose=True,
            min_target_indegree=args.min_indegree,
            judge=judge,
        )

        # Generate benchmarks
        generator.generate_dataset(
            num_samples=args.num_samples,
            output_file=args.output,
            save_logs=args.logs,
            max_concurrent=args.max_concurrent,
        )

        return 0

    except KeyboardInterrupt:
        print("\n\n⏸️  Benchmark generation interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Error during benchmark generation: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
