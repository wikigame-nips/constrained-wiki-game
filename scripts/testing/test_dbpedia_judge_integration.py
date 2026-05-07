#!/usr/bin/env python3
"""
Test DBpedia judge integration with the benchmark generator.

This script tests:
1. DBpedia judge can be created
2. DBpedia judge can classify pages
3. Benchmark generator can use DBpedia judge
4. Comparison between OpenAI and DBpedia judges (optional)

Usage:
    python test_dbpedia_judge_integration.py --model gpt-oss:latest
    python test_dbpedia_judge_integration.py --model llama3.2
"""

import argparse
import asyncio
import time
from pathlib import Path


async def test_dbpedia_judge(model_name: str):
    """Test DBpedia judge classification."""
    print("=" * 70)
    print("Test 1: DBpedia Judge Classification")
    print("=" * 70)

    from navigator.llm.judge import create_judge

    # Create DBpedia judge
    print(f"\nCreating DBpedia judge with model: {model_name}...")
    judge = create_judge("dbpedia", verbose=True, model_name=model_name)
    print(f"✓ Created judge: {type(judge).__name__}")

    # Test classifications
    test_cases = [
        {
            'title': 'Pizza',
            'intro': 'Pizza is a dish of Italian origin consisting of a usually round, flat base of leavened wheat-based dough topped with tomatoes, cheese, and often various other ingredients.',
            'constraint': 'Determine if this Wikipedia page is primarily about food, dishes, ingredients, beverages, or culinary topics.',
            'expected_match': True,
            'category': 'food'
        },
        {
            'title': 'Michael_Jordan',
            'intro': 'Michael Jeffrey Jordan, also known by his initials MJ, is an American former professional basketball player and businessman.',
            'constraint': 'Determine if this Wikipedia page is primarily about people, persons, individuals, or biographical subjects.',
            'expected_match': True,
            'category': 'persons'
        },
        {
            'title': 'Paris',
            'intro': 'Paris is the capital and largest city of France. With an official estimated population of 2,102,650 residents as of 1 January 2023.',
            'constraint': 'Determine if this Wikipedia page is primarily about places, locations, geographic entities, or cities.',
            'expected_match': True,
            'category': 'places'
        },
        {
            'title': 'Computer_science',
            'intro': 'Computer science is the study of computation, information, and automation.',
            'constraint': 'Determine if this Wikipedia page is primarily about food, dishes, ingredients, beverages, or culinary topics.',
            'expected_match': False,
            'category': 'food (negative test)'
        }
    ]

    print("\nRunning test cases...")
    case_times = []
    test_start = time.perf_counter()
    for i, test in enumerate(test_cases, 1):
        print(f"\n{i}. Testing: {test['title']} -> {test['category']}")

        t0 = time.perf_counter()
        result = await judge.judge_category(
            page_title=test['title'],
            page_intro=test['intro'],
            constraint_prompt=test['constraint']
        )
        elapsed = time.perf_counter() - t0
        case_times.append((test['title'], elapsed))

        match_status = "✓" if result.is_match == test['expected_match'] else "✗"
        print(f"   {match_status} is_match={result.is_match} (expected {test['expected_match']})")
        print(f"   Confidence: {result.confidence:.2f}")
        print(f"   Time: {elapsed:.2f}s")
        print(f"   Reasoning: {result.reasoning}")

        if result.is_match != test['expected_match']:
            print(f"   ⚠️  MISMATCH: Expected {test['expected_match']}, got {result.is_match}")

    test_total = time.perf_counter() - test_start
    print("\n" + "-" * 70)
    print("Timing Summary:")
    for title, t in case_times:
        print(f"   {title:<25} {t:.2f}s")
    print(f"   {'TOTAL':<25} {test_total:.2f}s")
    print(f"   {'Average per case':<25} {test_total / len(case_times):.2f}s")

    print("\n" + "=" * 70)
    print("✓ DBpedia judge test complete!")
    print("=" * 70)


async def test_judge_comparison(model_name: str):
    """Compare OpenAI and DBpedia judges (requires OpenAI API key)."""
    import os

    if not os.getenv('OPENAI_API_KEY'):
        print("\n⚠️  Skipping OpenAI comparison (OPENAI_API_KEY not set)")
        return

    print("\n" + "=" * 70)
    print("Test 2: Judge Comparison (OpenAI vs DBpedia)")
    print("=" * 70)

    from navigator.llm.judge import create_judge

    # Create both judges
    openai_judge = create_judge("openai")
    dbpedia_judge = create_judge("dbpedia", verbose=False, model_name=model_name)

    test_page = {
        'title': 'Pizza',
        'intro': 'Pizza is a dish of Italian origin consisting of a usually round, flat base.',
        'constraint': 'Determine if this Wikipedia page is primarily about food, dishes, ingredients, beverages, or culinary topics.'
    }

    print(f"\nComparing judges on: {test_page['title']}")

    # Test OpenAI
    print("\n1. OpenAI Judge:")
    openai_result = await openai_judge.judge_category(
        test_page['title'], test_page['intro'], test_page['constraint']
    )
    print(f"   is_match={openai_result.is_match}, confidence={openai_result.confidence:.2f}")
    print(f"   {openai_result.reasoning}")

    # Test DBpedia
    print("\n2. DBpedia Judge:")
    dbpedia_result = await dbpedia_judge.judge_category(
        test_page['title'], test_page['intro'], test_page['constraint']
    )
    print(f"   is_match={dbpedia_result.is_match}, confidence={dbpedia_result.confidence:.2f}")
    print(f"   {dbpedia_result.reasoning}")

    # Compare
    agreement = openai_result.is_match == dbpedia_result.is_match
    print(f"\n{'✓' if agreement else '✗'} Judges {'agree' if agreement else 'disagree'}")
    print("=" * 70)


async def test_benchmark_generator_integration(model_name: str):
    """Test that benchmark generator can use DBpedia judge."""
    print("\n" + "=" * 70)
    print("Test 3: Benchmark Generator Integration")
    print("=" * 70)

    from navigator.benchmark.generator import BenchmarkGenerator
    from navigator.llm.judge import create_judge

    # Check if database exists
    db_path = Path("data/sdow.sqlite")
    if not db_path.exists():
        print(f"\n⚠️  Skipping benchmark test (database not found: {db_path})")
        print("   To run this test, ensure the SDOW database is available.")
        return

    # Create custom judge
    custom_judge = create_judge("dbpedia", verbose=True, model_name=model_name)

    print("\nCreating BenchmarkGenerator with DBpedia judge...")
    generator = BenchmarkGenerator(
        db_path=db_path,
        benchmark_db_path="data/test_dbpedia.sqlite",
        verbose=False,
        min_target_indegree=50,
        judge=custom_judge
    )

    print(f"✓ Generator created with judge: {type(generator.judge).__name__}")
    print("=" * 70)


async def test_factory_function(model_name: str):
    """Test the judge factory function."""
    print("\n" + "=" * 70)
    print("Test 4: Judge Factory Function")
    print("=" * 70)

    from navigator.llm.judge import create_judge, CategoryJudge, DBpediaCategoryJudge, OpenAICategoryJudge

    # Test DBpedia creation (default)
    print("\n1. Creating default judge (dbpedia)...")
    judge1 = create_judge(model_name=model_name)
    print(f"   ✓ Type: {type(judge1).__name__}")
    assert isinstance(judge1, CategoryJudge), "Should be CategoryJudge instance"
    assert isinstance(judge1, DBpediaCategoryJudge), "Should be DBpediaCategoryJudge instance"

    # Test explicit DBpedia
    print("\n2. Creating explicit DBpedia judge...")
    judge2 = create_judge("dbpedia", model_name=model_name)
    print(f"   ✓ Type: {type(judge2).__name__}")
    assert isinstance(judge2, DBpediaCategoryJudge)

    # Test OpenAI (if key available)
    import os
    if os.getenv('OPENAI_API_KEY'):
        print("\n3. Creating OpenAI judge...")
        judge3 = create_judge("openai")
        print(f"   ✓ Type: {type(judge3).__name__}")
        assert isinstance(judge3, OpenAICategoryJudge)
    else:
        print("\n3. Skipping OpenAI judge (no API key)")

    # Test invalid provider
    print("\n4. Testing invalid provider...")
    try:
        create_judge("invalid")
        print("   ✗ Should have raised ValueError")
    except ValueError as e:
        print(f"   ✓ Correctly raised ValueError: {e}")

    print("\n" + "=" * 70)
    print("✓ Factory function test complete!")
    print("=" * 70)


async def main(model_name: str):
    """Run all tests."""
    print("\n" + "=" * 70)
    print(f"DBpedia Judge Integration Tests (model: {model_name})")
    print("=" * 70)

    overall_start = time.perf_counter()

    try:
        # Test 1: Basic DBpedia judge functionality
        await test_dbpedia_judge(model_name)

        # Test 2: Factory function
        await test_factory_function(model_name)

        # Test 3: Judge comparison (optional, needs OpenAI key)
        await test_judge_comparison(model_name)

        # Test 4: Benchmark generator integration
        await test_benchmark_generator_integration(model_name)

        overall_elapsed = time.perf_counter() - overall_start
        print("\n" + "=" * 70)
        print(f"✅ All tests completed in {overall_elapsed:.2f}s")
        print("=" * 70)
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print(f"2. Run benchmark generator: python -m navigator.benchmark.generator --judge dbpedia --num-samples 1")
        print(f"3. Compare judges: python -m navigator.benchmark.generator --judge openai --num-samples 1")

    except ImportError as e:
        print(f"\n❌ Import error: {e}")
        print("\nPlease install required dependencies:")
        print("  pip install -r requirements.txt")
        return 1
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test DBpedia judge integration")
    parser.add_argument(
        "--model", default="llama3.2",
        help="Ollama model name to use (default: llama3.2)"
    )
    args = parser.parse_args()

    import sys
    sys.exit(asyncio.run(main(args.model)))
