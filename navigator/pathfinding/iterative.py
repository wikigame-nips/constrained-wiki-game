#!/usr/bin/env python3
"""
Iterative path validation with parallel constraint checking.

Algorithm:
1. Find shortest path with BFS (no LLM, fast)
2. Fetch content for all intermediate pages
3. Fire ALL constraint checks in parallel with asyncio.gather
4. Mark rejected pages, repeat BFS avoiding them
"""

from pathlib import Path
from typing import List, Optional, Tuple
from collections import deque
from dataclasses import dataclass
import time
import asyncio
from datetime import datetime

from navigator.database.sdow import ExtendedSDOWDatabase
from navigator.database.fetcher import WikiContentFetcher
from navigator.llm import Judge


def _resolve_redirect(redirects: dict, pid: int) -> int:
    """Resolve redirect using in-memory dict."""
    seen = set()
    while pid in redirects and pid not in seen:
        seen.add(pid)
        pid = redirects[pid]
    return pid


def bfs_path(
    db_path: Path,
    start_title: str,
    target_title: str,
    redirects: dict = None,
    max_depth: int = 6,
    rejected_page_ids: set = None
) -> Optional[Tuple[List[int], List[str]]]:
    """
    Bidirectional BFS to find shortest path.
    Searches from both start and target simultaneously, meeting in the middle.
    
    Args:
        db_path: Path to SDOW database
        start_title: Starting page title
        target_title: Target page title
        redirects: Optional pre-loaded redirects dict for faster lookups
        max_depth: Maximum search depth
        rejected_page_ids: Optional set of page IDs to avoid in the path
    
    Returns:
        (path_ids, path_titles) or None
    """
    if rejected_page_ids is None:
        rejected_page_ids = set()
    
    with ExtendedSDOWDatabase(db_path) as db:
        start = db.find_page_by_title(start_title)
        target = db.find_page_by_title(target_title)
        if not start or not target:
            return None

        def resolve(pid):
            if redirects is None:
                return db.resolve_redirect(pid)
            return _resolve_redirect(redirects, pid)

        start_id = resolve(start['id'])
        target_id = resolve(target['id'])

        if start_id == target_id:
            page = db.get_page_by_id(start_id)
            title = page['title'] if page else str(start_id)
            return [start_id], [title]

        # Forward: parent[id] = parent_id (None for start)
        forward_parent = {start_id: None}
        forward_queue = deque([start_id])

        # Backward: parent[id] = child_id (None for target)
        backward_parent = {target_id: None}
        backward_queue = deque([target_id])

        def _build_path(meeting_id):
            """Build full path from forward and backward parent chains."""
            # Forward: trace from meeting back to start
            forward_part = []
            pid = meeting_id
            while pid is not None:
                forward_part.append(pid)
                pid = forward_parent.get(pid)
            forward_part.reverse()

            # Backward: trace from meeting to target (skip meeting itself)
            backward_part = []
            pid = backward_parent.get(meeting_id)
            while pid is not None:
                backward_part.append(pid)
                pid = backward_parent.get(pid)

            path_ids = forward_part + backward_part
            titles = []
            for pid in path_ids:
                page = db.get_page_by_id(pid)
                titles.append(page['title'] if page else str(pid))
            return path_ids, titles

        def _expand_forward():
            """Expand one level of forward BFS. Returns meeting point or None."""
            next_queue = deque()
            while forward_queue:
                current_id = forward_queue.popleft()

                links = db.get_page_links(current_id)
                if not links:
                    continue

                for link_id in links['outgoing_links_list']:
                    resolved_id = resolve(link_id)
                    if resolved_id in forward_parent or resolved_id in rejected_page_ids:
                        continue

                    forward_parent[resolved_id] = current_id

                    if resolved_id in backward_parent:
                        return resolved_id

                    next_queue.append(resolved_id)

            forward_queue.extend(next_queue)
            return None

        def _expand_backward():
            """Expand one level of backward BFS (using incoming links). Returns meeting point or None."""
            next_queue = deque()
            while backward_queue:
                current_id = backward_queue.popleft()

                links = db.get_page_links(current_id)
                if not links:
                    continue

                for link_id in links.get('incoming_links_list', []):
                    resolved_id = resolve(link_id)
                    if resolved_id in backward_parent or resolved_id in rejected_page_ids:
                        continue

                    backward_parent[resolved_id] = current_id

                    if resolved_id in forward_parent:
                        return resolved_id

                    next_queue.append(resolved_id)

            backward_queue.extend(next_queue)
            return None

        # Alternate expanding forward and backward
        for _ in range(max_depth):
            # Expand the smaller frontier first
            if len(forward_queue) <= len(backward_queue):
                meeting = _expand_forward()
                if meeting is not None:
                    return _build_path(meeting)
                meeting = _expand_backward()
                if meeting is not None:
                    return _build_path(meeting)
            else:
                meeting = _expand_backward()
                if meeting is not None:
                    return _build_path(meeting)
                meeting = _expand_forward()
                if meeting is not None:
                    return _build_path(meeting)

            if not forward_queue and not backward_queue:
                break

    return None


@dataclass
class PathResult:
    """Result of iterative path finding."""
    found: bool
    path: List[str]
    path_length: int
    iterations: int
    pages_validated: int
    pages_rejected: int
    llm_calls: int
    cache_hits: int
    time_elapsed: float
    rejected_pages: List[Tuple[str, str]]  # (page_title, constraint) pairs
    categories_in_path: List[str] = None  # All unique categories found in the solution path


class IterativePathValidator:
    """
    Find shortest valid path using iterative validation.

    Fires ALL LLM constraint checks in parallel using asyncio.gather.
    """

    def __init__(
        self,
        db_path: Path,
        judge: Judge,
        constraints: List[str],
        max_iterations: int = 20,
        max_depth: int = 8,
        verbose: bool = True
    ):
        self.db_path = db_path
        self.judge = judge
        self.constraints = constraints
        self.max_iterations = max_iterations
        self.max_depth = max_depth
        self.verbose = verbose
        self.fetcher = WikiContentFetcher()

        # Load redirects into memory for fast BFS
        self._log("Loading redirects into memory...")
        with ExtendedSDOWDatabase(db_path) as db:
            self.redirects = db.load_redirects()
        self._log(f"Loaded {len(self.redirects)} redirects")

        # State
        self.rejected_page_ids: set = set()
        self.total_llm_calls = 0
        self.total_cache_hits = 0
        self.pages_validated = 0
        self.rejected_history: List[Tuple[str, str]] = []
        self.all_categories_found: set = set()  # Track all categories found

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    def _bfs(self, start_title: str, target_title: str) -> Optional[Tuple[List[int], List[str]]]:
        """
        Bidirectional BFS to find shortest path, skipping rejected page IDs.
        Wrapper around bfs_path that uses this instance's redirects and rejected pages.
        """
        return bfs_path(
            self.db_path,
            start_title,
            target_title,
            redirects=self.redirects,
            max_depth=self.max_depth,
            rejected_page_ids=self.rejected_page_ids
        )

    async def _validate_path(
        self,
        path_ids: List[int],
        path_titles: List[str]
    ) -> List[Tuple[int, str, bool, Optional[str]]]:
        """
        Validate all intermediate pages against all constraints IN PARALLEL.

        Returns list of (page_id, page_title, is_valid, rejected_by) for each intermediate page.
        """
        # Collect intermediate pages (skip start and end)
        intermediates = [
            (path_ids[i], path_titles[i])
            for i in range(1, len(path_ids) - 1)
        ]

        if not intermediates:
            return []

        # Step 1: Fetch all content (synchronous, but fast with cache)
        self._log(f"    Fetching content for {len(intermediates)} pages...")
        fetch_start = time.time()
        page_intros = {}
        cached_content = 0
        fetched_content = 0
        failed_content = 0
        
        with ExtendedSDOWDatabase(self.db_path) as db:
            for page_id, page_title in intermediates:
                content = db.get_page_content(page_id)
                if content:
                    page_intros[page_id] = content['introduction']
                    cached_content += 1
                else:
                    intro = self.fetcher.fetch_introduction(page_title)
                    if intro:
                        db.cache_page_content(page_id, intro, 'wikipedia_api')
                        page_intros[page_id] = intro
                        fetched_content += 1
                    else:
                        self._log(f"      ✗ Can't fetch content for {page_title}")
                        page_intros[page_id] = None
                        failed_content += 1
        
        fetch_time = time.time() - fetch_start
        self._log(f"    ✓ Content ready ({fetch_time:.2f}s): {cached_content} cached, {fetched_content} fetched, {failed_content} failed")

        # Step 2: Classify all pages using the judge
        self._log(f"    Classifying {len(intermediates)} pages...")
        classify_start = time.time()
        
        page_classifications = {}  # page_id -> list of categories
        for page_id, page_title in intermediates:
            intro = page_intros.get(page_id)
            if intro is None:
                # Mark as matching all constraints for unfetchable pages
                page_classifications[page_id] = self.constraints
                continue
            
            # Classify the page
            categories = self.judge.classify(page_title, intro)
            page_classifications[page_id] = categories
            self.total_llm_calls += 1
            
            if self.verbose:
                self._log(f"      {page_title}: {', '.join(categories) if categories else 'No categories'}")
        
        classify_time = time.time() - classify_start
        self._log(f"    ✓ Classification complete ({classify_time:.2f}s)")

        # Step 3: Determine validity for each page and collect all categories
        results = []
        for page_id, page_title in intermediates:
            self.pages_validated += 1
            rejected_by = None
            
            categories = page_classifications.get(page_id, [])
            
            # Add all categories to our collection
            self.all_categories_found.update(categories)
            
            # Check if any category matches our constraints
            for constraint in self.constraints:
                if constraint in categories:
                    rejected_by = constraint
                    break

            results.append((page_id, page_title, rejected_by is None, rejected_by))

        return results

    def find_valid_path(self, start_title: str, target_title: str) -> PathResult:
        """Find shortest valid path using iterative validation."""
        start_time = time.time()

        self._log(f"\n{'=' * 70}")
        self._log(f"ITERATIVE PATH VALIDATION")
        self._log(f"{'=' * 70}")
        self._log(f"From: {start_title}")
        self._log(f"To:   {target_title}")
        self._log(f"Constraints: {', '.join(self.constraints)}")
        self._log(f"{'=' * 70}\n")

        for iteration in range(1, self.max_iterations + 1):
            iteration_start = time.time()
            self._log(f"\n--- Iteration {iteration}/{self.max_iterations} ---")
            self._log(f"Rejected pages so far: {len(self.rejected_page_ids)}")

            # Phase 1: BFS
            self._log(f"\n[Phase 1] Running BFS (avoiding {len(self.rejected_page_ids)} rejected pages)...")
            bfs_start = time.time()
            bfs_result = self._bfs(start_title, target_title)
            bfs_time = time.time() - bfs_start

            if not bfs_result:
                self._log(f"  ✗ No path found ({bfs_time:.2f}s)")
                self._log(f"  Total pages rejected: {len(self.rejected_page_ids)}")
                return PathResult(
                    found=False, path=[], path_length=0, iterations=iteration,
                    pages_validated=self.pages_validated,
                    pages_rejected=len(self.rejected_page_ids),
                    llm_calls=self.total_llm_calls, cache_hits=self.total_cache_hits,
                    time_elapsed=time.time() - start_time,
                    rejected_pages=self.rejected_history,
                    categories_in_path=[]
                )

            path_ids, path_titles = bfs_result
            hop_count = len(path_ids) - 1
            intermediate_count = len(path_ids) - 2
            self._log(f"  ✓ Found path with {hop_count} hops ({bfs_time:.2f}s)")
            self._log(f"  Path: {' → '.join(path_titles)}")

            # Phase 2: Validate ALL intermediate pages in parallel
            self._log(f"\n[Phase 2] Validating {intermediate_count} intermediate pages against {len(self.constraints)} constraints...")
            validation_start = time.time()
            validation = asyncio.run(self._validate_path(path_ids, path_titles))
            validation_time = time.time() - validation_start

            # Log and process results
            self._log(f"  Validation complete ({validation_time:.2f}s)")
            self._log(f"\n  Results:")
            path_valid = True
            newly_rejected = []
            for page_id, page_title, is_valid, rejected_by in validation:
                status = "✓ Valid" if is_valid else f"✗ Rejected ({rejected_by})"
                self._log(f"    • {page_title}: {status}")

                if not is_valid:
                    path_valid = False
                    self.rejected_page_ids.add(page_id)
                    self.rejected_history.append((page_title, rejected_by))
                    newly_rejected.append((page_title, rejected_by))

            if newly_rejected:
                self._log(f"\n  Rejected {len(newly_rejected)} page(s) this iteration")
            
            iteration_time = time.time() - iteration_start
            self._log(f"  Iteration completed in {iteration_time:.2f}s")

            if path_valid:
                elapsed = time.time() - start_time
                self._log(f"\n  ✓✓✓ VALID PATH FOUND! ✓✓✓")
                self._log(f"\n{'=' * 70}")
                self._log(f"FINAL RESULTS")
                self._log(f"{'=' * 70}")
                self._log(f"Path: {' → '.join(path_titles)}")
                self._log(f"Length: {len(path_ids)} hops")
                self._log(f"\nPerformance:")
                self._log(f"  Iterations: {iteration}")
                self._log(f"  Pages validated: {self.pages_validated}")
                self._log(f"  Pages rejected: {len(self.rejected_page_ids)}")
                self._log(f"  LLM calls: {self.total_llm_calls}")
                self._log(f"  Cache hits: {self.total_cache_hits}")
                cache_rate = (self.total_cache_hits / (self.total_llm_calls + self.total_cache_hits) * 100) if (self.total_llm_calls + self.total_cache_hits) > 0 else 0
                self._log(f"  Cache hit rate: {cache_rate:.1f}%")
                self._log(f"  Total time: {elapsed:.2f}s")
                self._log(f"{'=' * 70}\n")

                self._log(f"Categories found in path: {sorted(self.all_categories_found)}")
                self._log(f"{'=' * 70}\n")
                
                return PathResult(
                    found=True, path=path_titles, path_length=len(path_ids),
                    iterations=iteration, pages_validated=self.pages_validated,
                    pages_rejected=len(self.rejected_page_ids),
                    llm_calls=self.total_llm_calls, cache_hits=self.total_cache_hits,
                    time_elapsed=elapsed, rejected_pages=self.rejected_history,
                    categories_in_path=sorted(self.all_categories_found)
                )

            self._log("")

        self._log(f"✗ Max iterations ({self.max_iterations}) reached\n")
        return PathResult(
            found=False, path=[], path_length=0, iterations=self.max_iterations,
            pages_validated=self.pages_validated,
            pages_rejected=len(self.rejected_page_ids),
            llm_calls=self.total_llm_calls, cache_hits=self.total_cache_hits,
            time_elapsed=time.time() - start_time,
            rejected_pages=self.rejected_history,
            categories_in_path=[]
        )


def save_run_log(
    start: str, target: str, constraints: List[str],
    result: PathResult, output_dir: Path = Path("outputs")
):
    """Save run log to outputs folder."""
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = output_dir / f"{timestamp}_{start}_to_{target}.txt"

    with open(filepath, 'w') as f:
        f.write(f"{'=' * 70}\n")
        f.write(f"WIKIPEDIA PATH FINDING RUN LOG\n")
        f.write(f"{'=' * 70}\n\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Start: {start}\n")
        f.write(f"Target: {target}\n")
        f.write(f"Constraints: {', '.join(constraints)}\n\n")

        if result.found:
            f.write(f"Status: SUCCESS\n")
            f.write(f"Path: {' -> '.join(result.path)}\n")
            f.write(f"Length: {result.path_length} hops\n")
        else:
            f.write(f"Status: FAILED\n")

        f.write(f"\nIterations: {result.iterations}\n")
        f.write(f"LLM calls: {result.llm_calls}\n")
        f.write(f"Cache hits: {result.cache_hits}\n")
        f.write(f"Pages rejected: {result.pages_rejected}\n")
        f.write(f"Time: {result.time_elapsed:.2f}s\n")

        if result.rejected_pages:
            f.write(f"\nRejected pages:\n")
            for page, constraint in result.rejected_pages:
                f.write(f"  - {page} ({constraint})\n")

    print(f"\n✓ Log saved to: {filepath}", flush=True)


def main():
    """CLI entry point."""
    import argparse
    import sys
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(description="Find path with category constraints")
    parser.add_argument("--database", type=Path, default=Path("data/sdow.sqlite"))
    parser.add_argument("--start", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--constraints", nargs="+", required=True)
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--clear-cache", action="store_true", help="Clear cached judgments before running")
    args = parser.parse_args()

    if args.clear_cache:
        print("Clearing cached category judgments...", flush=True)
        with ExtendedSDOWDatabase(args.database) as db:
            cleared = db.clear_category_judgments()
            print(f"✓ Cleared {cleared} cached judgments\n", flush=True)

    from navigator.llm.judge import create_judge
    from navigator.constraints.manager import ConstraintManager

    # Initialize constraints if needed
    manager = ConstraintManager(args.database)
    manager.initialize_default_constraints()

    print("Initializing LLM judge...", flush=True)
    try:
        judge = create_judge("openai")
        print(f"✓ Using {judge.model}\n", flush=True)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    validator = IterativePathValidator(
        db_path=args.database, judge=judge,
        constraints=args.constraints,
        max_iterations=args.max_iterations, verbose=True
    )

    result = validator.find_valid_path(args.start, args.target)
    save_run_log(args.start, args.target, args.constraints, result)

    return 0 if result.found else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
