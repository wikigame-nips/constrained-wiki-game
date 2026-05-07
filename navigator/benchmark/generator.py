#!/usr/bin/env python3
"""
Generate benchmark samples for constrained Wikipedia path finding.

For each sample:
1. Find random page pair with 4+ hop BFS path
2. Classify intermediate nodes into categories using LLM
3. Use those categories as banned constraints
4. Run iterative path validator to find the optimal constrained path (the solution)
5. Store everything: start, end, constraints, baseline, solution
"""

import random
import json
import asyncio
import time
from pathlib import Path
from typing import List, Optional, Tuple
from collections import deque
from dataclasses import dataclass, asdict
from datetime import datetime

from navigator.database.sdow import ExtendedSDOWDatabase
from navigator.database.fetcher import WikiContentFetcher
from navigator.llm import Judge, create_judge
from navigator.pathfinding.iterative import IterativePathValidator, bfs_path
from navigator.benchmark.database import BenchmarkDatabase


@dataclass
class BenchmarkSample:
    """A single benchmark sample with solution."""
    id: int
    start_page: str
    target_page: str
    baseline_path: List[str]
    baseline_length: int
    constraints: List[str]
    node_categories: dict  # {page_title: [categories]}
    solution_path: List[str]
    solution_length: int
    solution_iterations: int
    solution_llm_calls: int
    created_at: str


def sample_random_pair(db_path: Path, min_target_indegree: int = 30) -> Optional[Tuple[str, str]]:
    """
    Sample a random pair of well-connected non-redirect pages.
    Picks random page IDs in Python, then queries for pages near those IDs.

    Args:
        db_path: Path to SDOW database
        min_target_indegree: Minimum incoming links for target page

    Returns:
        (start_page_title, target_page_title) or None
    """
    with ExtendedSDOWDatabase(db_path) as db:
        # Get ID range once
        db.cursor.execute("SELECT MIN(id), MAX(id) FROM pages WHERE is_redirect = 0")
        min_id, max_id = db.cursor.fetchone()
        
        # Pick random start page
        start = None
        for _ in range(20):  # Try up to 20 times
            random_id = random.randint(min_id, max_id)
            db.cursor.execute("""
                SELECT p.id, p.title FROM pages p
                INNER JOIN links l ON p.id = l.id
                WHERE p.id >= ? AND p.is_redirect = 0
                  AND LENGTH(p.title) > 3
                  AND LENGTH(l.outgoing_links) > 50
                LIMIT 1
            """, (random_id,))
            row = db.cursor.fetchone()
            if row and '(' not in row[1][:20]:
                start = row
                break
        
        # Pick random target page
        target = None
        for _ in range(20):
            random_id = random.randint(min_id, max_id)
            db.cursor.execute("""
                SELECT p.id, p.title FROM pages p
                INNER JOIN links l ON p.id = l.id
                WHERE p.id >= ? AND p.is_redirect = 0
                  AND LENGTH(p.title) > 3
                  AND LENGTH(l.outgoing_links) > 50
                  AND l.incoming_links_count >= ?
                LIMIT 1
            """, (random_id, min_target_indegree))
            row = db.cursor.fetchone()
            if row and '(' not in row[1][:20] and row[0] != start[0]:
                target = row
                break
        
        if not start or not target:
            return None
        
        return start[1], target[1]


class BenchmarkGenerator:
    """Generate benchmark samples with solutions."""

    def __init__(
        self,
        db_path: Path,
        benchmark_db_path: str = "data/tests.sqlite",
        verbose: bool = True,
        min_target_indegree: int = 30,
        judge: Optional[Judge] = None,
        judge_provider: str = "dbpedia"
    ):
        """
        Initialize benchmark generator.

        Args:
            db_path: Path to SDOW database
            benchmark_db_path: Path to benchmark storage database
            verbose: Print progress messages
            min_target_indegree: Minimum incoming links for target pages (default: 30)
                                Higher = easier benchmarks, lower = harder benchmarks
                                Recommended: 30 (challenging), 50 (moderate), 100 (easier)
            judge: Optional Judge instance. If None, creates one using judge_provider
            judge_provider: Judge provider to use if judge not provided (default: "dbpedia")
        """
        self.db_path = db_path
        self.benchmark_db = BenchmarkDatabase(benchmark_db_path)
        self.verbose = verbose
        self.min_target_indegree = min_target_indegree
        self.fetcher = WikiContentFetcher()

        # Use provided judge or create one
        if judge is not None:
            self.judge = judge
        else:
            self.judge = create_judge(judge_provider, verbose=verbose)

        # Load redirects into memory for fast BFS
        print(f"Generating benchmarks with min_target_indegree >= {min_target_indegree}", flush=True)
        print(f"Storing benchmarks to: {benchmark_db_path}", flush=True)
        print("Loading redirects into memory...", flush=True)
        with ExtendedSDOWDatabase(db_path) as db:
            self.redirects = db.load_redirects()
        print(f"Loaded {len(self.redirects)} redirects", flush=True)

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    def _fetch_intros(self, path_titles: List[str], path_ids: List[int]) -> List[Tuple[str, str]]:
        """Fetch introductions for intermediate pages (skip start/end)."""
        pages_with_intros = []
        with ExtendedSDOWDatabase(self.db_path) as db:
            for i in range(1, len(path_titles) - 1):
                page_id = path_ids[i]
                title = path_titles[i]

                content = db.get_page_content(page_id)
                if content:
                    pages_with_intros.append((title, content['introduction']))
                else:
                    intro = self.fetcher.fetch_introduction(title)
                    if intro:
                        db.cache_page_content(page_id, intro, 'wikipedia_api')
                        pages_with_intros.append((title, intro))
                    else:
                        self._log(f"      ✗ Skipping {title} (can't fetch)")
        return pages_with_intros

    def generate_sample(self, sample_id: int, max_attempts: int = 50) -> Optional[BenchmarkSample]:
        """
        Generate one benchmark sample with solution.

        1. Find random pair with 4+ hop BFS path
        2. Randomly select DBpedia constraints
        3. Run iterative validator → get optimal constrained path (solution)
        """
        for attempt in range(max_attempts):
            attempt_start = time.time()
            self._log(f"\n{'=' * 60}")
            self._log(f"  Attempt {attempt + 1}/{max_attempts}")
            self._log(f"{'=' * 60}")

            # Step 1: Sample random page pair
            self._log(f"\n[STEP 1] Sampling random page pair...")
            sample_start = time.time()
            pair = sample_random_pair(self.db_path, min_target_indegree=self.min_target_indegree)
            if not pair:
                self._log(f"  ✗ Failed to sample pair")
                continue

            start, target = pair
            self._log(f"  ✓ Sampled: {start} → {target} ({time.time() - sample_start:.2f}s)")

            # Log target in-degree for verification
            with ExtendedSDOWDatabase(self.db_path) as db:
                target_page = db.find_page_by_title(target)
                if target_page:
                    links_data = db.get_page_links(target_page['id'])
                    target_indegree = links_data.get('incoming_links_count', 0) if links_data else 0
                    self._log(f"  Target in-degree: {target_indegree}")
                else:
                    self._log(f"  ⚠ Could not find target page in DB")
                    target_indegree = 0

            # Step 2: Find BFS path
            self._log(f"\n[STEP 2] Finding BFS path...")
            bfs_start = time.time()
            result = bfs_path(self.db_path, start, target, redirects=self.redirects)
            if not result:
                self._log(f"  ✗ No path found ({time.time() - bfs_start:.2f}s)")
                continue

            path_ids, path_titles = result
            hop_count = len(path_ids) - 1
            self._log(f"  ✓ Found path with {hop_count} hops ({time.time() - bfs_start:.2f}s)")
            self._log(f"  Path: {' → '.join(path_titles)}")

            # IMPORTANT: Check length
            if hop_count < 4:
                self._log(f"  ✗ Path too short ({hop_count} < 4 hops)")
                continue

            # Step 3: Get neighbors of goal page and select constraint based on highest in-degree neighbor
            self._log(f"\n[STEP 3] Finding constraint from goal page neighbors...")
            with ExtendedSDOWDatabase(self.db_path) as db:
                # Get goal page
                target_page = db.find_page_by_title(target)
                if not target_page:
                    self._log(f"  ✗ Could not find target page in DB")
                    continue
                
                # Get neighbors (incoming links)
                links_data = db.get_page_links(target_page['id'])
                if not links_data or not links_data.get('incoming_links_list'):
                    self._log(f"  ✗ No incoming links for target page")
                    continue
                
                incoming_neighbor_ids = links_data['incoming_links_list']
                self._log(f"  Found {len(incoming_neighbor_ids)} incoming neighbors")
                
                # Find neighbor with highest in-degree
                highest_indegree = -1
                highest_indegree_page = None
                
                for neighbor_id in incoming_neighbor_ids:
                    neighbor_links = db.get_page_links(neighbor_id)
                    if neighbor_links:
                        indegree = neighbor_links.get('incoming_links_count', 0)
                        if indegree > highest_indegree:
                            highest_indegree = indegree
                            highest_indegree_page = db.get_page_by_id(neighbor_id)
                
                if not highest_indegree_page:
                    self._log(f"  ✗ Could not find neighbor with valid in-degree")
                    continue
                
                neighbor_title = highest_indegree_page['title']
                self._log(f"  ✓ Highest in-degree neighbor: {neighbor_title} (in-degree: {highest_indegree})")
                
                # Get or fetch introduction for this neighbor
                neighbor_content = db.get_page_content(highest_indegree_page['id'])
                if neighbor_content:
                    neighbor_intro = neighbor_content['introduction']
                else:
                    neighbor_intro = self.fetcher.fetch_introduction(neighbor_title)
                    if neighbor_intro:
                        db.cache_page_content(highest_indegree_page['id'], neighbor_intro, 'wikipedia_api')
                    else:
                        self._log(f"  ✗ Could not fetch introduction for {neighbor_title}")
                        continue
                
                # Classify the neighbor page
                self._log(f"  Classifying {neighbor_title}...")
                categories = self.judge.categorize_page(neighbor_title, neighbor_intro)
                
                if not categories:
                    self._log(f"  ✗ No categories found for {neighbor_title}, using random constraint")
                    # Fallback: use a random constraint from available categories
                    available_categories = self.judge.get_categories()
                    constraints = [random.choice(available_categories)]
                    self._log(f"  ✓ Fallback constraint: {constraints}")
                else:
                    self._log(f"  ✓ Categories for {neighbor_title}: {categories}")
                    # Select one random category as the constraint
                    constraints = [random.choice(categories)]
                    self._log(f"  ✓ Selected constraint: {constraints}")

            # Step 4: Find constrained optimal path - reduce constraints if too restrictive
            self._log(f"\n[STEP 4] Finding constrained path...")
            pathfind_start = time.time()
            solution = None
            used_constraints = constraints[:]
            constraint_attempt = 0

            while used_constraints:
                constraint_attempt += 1
                self._log(f"\n  Path-finding attempt {constraint_attempt} with {len(used_constraints)} constraint(s): {used_constraints}")
                validator_start = time.time()
                
                validator = IterativePathValidator(
                    db_path=self.db_path,
                    judge=self.judge,
                    constraints=used_constraints,
                    max_iterations=5,  # Increased from 20 to give more attempts
                    max_depth=8,
                    verbose=self.verbose  # Use same verbose setting as generator
                )

                try:
                    result = validator.find_valid_path(start, target)
                    self._log(f"  Validator finished in {time.time() - validator_start:.2f}s")
                except Exception as e:
                    self._log(f"  ✗ Error finding path: {e}")
                    break

                if result.found:
                    solution = result
                    self._log(f"  ✓ Solution found!")
                    break

                if len(used_constraints) > 1:
                    removed = used_constraints.pop()
                    self._log(f"  ✗ Too restricted, removing '{removed}' constraint")
                else:
                    self._log("  ✗ No path even with 1 constraint")
                    break

            if not solution:
                self._log(f"  ✗ No constrained path found after {time.time() - pathfind_start:.2f}s")
                continue

            self._log(f"\n  ✓ Solution: {solution.path_length} hops ({time.time() - pathfind_start:.2f}s total)")
            self._log(f"  Path: {' → '.join(solution.path)}")
            self._log(f"  Stats: {solution.iterations} iterations, {solution.llm_calls} LLM calls")
            self._log(f"  Initial constraints: {used_constraints}")
            self._log(f"  Categories in path: {solution.categories_in_path}")
            
            # Step 4b: Don't add extra constraints (set to 0)
            self._log(f"  Not adding extra constraints (set to 0)")
            self._log(f"  Final constraints: {used_constraints}")

            # Step 5: Save to database
            self._log(f"\n[STEP 5] Saving to database...")
            save_start = time.time()
            
            # Create benchmark sample
            sample = BenchmarkSample(
                id=sample_id,
                start_page=start,
                target_page=target,
                baseline_path=path_titles,
                baseline_length=hop_count,
                constraints=used_constraints,
                node_categories={},  # No longer classifying nodes
                solution_path=solution.path,
                solution_length=solution.path_length,
                solution_iterations=solution.iterations,
                solution_llm_calls=solution.llm_calls,
                created_at=datetime.now().isoformat()
            )

            # Use timestamp to ensure unique IDs across runs
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            benchmark_id = f"benchmark_{sample_id}_{timestamp}"
            self._log(f"  Benchmark ID: {benchmark_id}")

            # Insert benchmark
            self.benchmark_db.insert_benchmark(
                benchmark_id=benchmark_id,
                start_page=start,
                target_page=target,
            )

            # Insert constraints
            self.benchmark_db.insert_constraints(benchmark_id, used_constraints)

            # Insert solution
            self.benchmark_db.insert_solution(
                benchmark_id=benchmark_id,
                solution_path=solution.path,
            )
            
            self._log(f"  ✓ Saved to database ({time.time() - save_start:.2f}s)")
            
            attempt_time = time.time() - attempt_start
            self._log(f"\n{'=' * 60}")
            self._log(f"✓ Sample {sample_id} COMPLETE in {attempt_time:.2f}s (attempt {attempt + 1})")
            self._log(f"{'=' * 60}")

            return sample

        self._log(f"\n✗ Failed to generate sample after {max_attempts} attempts")
        return None

    def generate_dataset(self, num_samples: int, output_file: Path, save_logs: bool = False) -> List[BenchmarkSample]:
        """Generate multiple benchmark samples and optionally save to JSON.
        
        Args:
            num_samples: Number of samples to generate
            output_file: Path to output JSON file (only used if save_logs=True)
            save_logs: If True, save JSON log files to logs/benchmark/ directory
        """
        self._log(f"\nGenerating {num_samples} benchmark samples...")
        self._log(f"{'=' * 70}")
        start_time = time.time()
        samples = []
        for i in range(num_samples):
            self._log(f"\nSample {i + 1}/{num_samples}")
            self._log(f"{'-' * 70}")

            sample = self.generate_sample(sample_id=i + 1)
            if sample:
                samples.append(sample)
                self._log(f"\n  ✓ Sample {i + 1} complete!")
            else:
                self._log(f"\n  ✗ Sample {i + 1} failed")

        # Print summary stats
        stats = self.benchmark_db.get_summary_stats()
        total_time = time.time() - start_time
        self._log(f"\n{'=' * 70}")
        self._log(f"✓ Generated {len(samples)}/{num_samples} samples")
        self._log(f"✓ Saved to database: {self.benchmark_db.db_path}")
        self._log(f"   Total time: {total_time:.2f}s")
        # Optionally save JSON logs
        if save_logs:
            # Save to logs/benchmark/ directory
            log_dir = Path("logs/benchmark")
            log_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            json_file = log_dir / f"benchmark_{timestamp}.json"
            legacy_file = log_dir / f"benchmark_{timestamp}_legacy.json"
            
            self._log(f"\nExporting benchmarks to JSON logs...")
            self.benchmark_db.export_to_json(json_file)
            
            # Also save legacy format for compatibility
            data = {
                "metadata": {
                    "generated_at": datetime.now().isoformat(),
                    "total_samples": len(samples),
                    "categories": self.judge.get_categories(),
                    "min_target_indegree": self.min_target_indegree,
                },
                "samples": [asdict(s) for s in samples]
            }
            with open(legacy_file, 'w') as f:
                json.dump(data, f, indent=2)
            
            self._log(f"✓ Exported to JSON: {json_file}")
            self._log(f"✓ Legacy format: {legacy_file}")

        self._log(f"\n📊 Database Statistics:")
        self._log(f"   Total benchmarks: {stats['total_benchmarks']}")
        self._log(f"   With solutions: {stats['with_solutions']}")
        if stats['avg_solution_length']:
            self._log(f"   Avg solution length: {stats['avg_solution_length']:.1f}")

        return samples


def main():
    """CLI entry point."""
    import argparse
    import sys
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(description="Generate benchmark samples")
    parser.add_argument("--database", type=Path, default=Path("data/sdow.sqlite"),
                        help="Path to SDOW Wikipedia database")
    parser.add_argument("--benchmark-db", type=str, default="data/tests.sqlite",
                        help="Path to benchmark storage database (default: data/tests.sqlite)")
    parser.add_argument("--num-samples", type=int, default=10,
                        help="Number of benchmark samples to generate")
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark.json"),
                        help="Path to output JSON file")
    parser.add_argument(
        "--min-indegree",
        type=int,
        default=10,
        help="Minimum incoming links for target pages (default: 10). "
             "Higher = easier benchmarks (50-100), lower = harder (10-20)"
    )
    parser.add_argument(
        "--judge",
        type=str,
        default="dbpedia",
        choices=["dbpedia"],
        help="Judge provider to use for classification (default: dbpedia)"
    )
    parser.add_argument(
        "--logs",
        action="store_true",
        help="Enable JSON log file output to logs/benchmark/ directory (default: disabled)"
    )
    args = parser.parse_args()

    if not args.database.exists():
        print(f"Error: Database not found: {args.database}", file=sys.stderr)
        return 1

    try:
        generator = BenchmarkGenerator(
            db_path=args.database,
            benchmark_db_path=args.benchmark_db,
            verbose=True,
            min_target_indegree=args.min_indegree,
            judge_provider=args.judge
        )
        generator.generate_dataset(
            num_samples=args.num_samples,
            output_file=args.output,
            save_logs=args.logs
        )
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
