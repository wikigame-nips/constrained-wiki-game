"""
Path Verifier - Validates navigation paths against constraints using LLM judge.
"""

import asyncio
from typing import List, Dict, Any, Optional
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from navigator.database.sdow import ExtendedSDOWDatabase
from navigator.database.fetcher import WikiContentFetcher
from navigator.llm import create_judge, Judge

from .models.vllm_client import VLLMClient


class PathVerifier:
    """Verifies that a navigation path doesn't violate category constraints."""

    def __init__(
        self,
        llm_client: VLLMClient,
        sdow_db: ExtendedSDOWDatabase,
        fetcher: WikiContentFetcher,
        judge_provider: str = "dbpedia",
        verbose: bool = False,
    ):
        """
        Initialize path verifier.

        Args:
            llm_client: LLM client (not used for judging, kept for compatibility)
            sdow_db: Extended SDOW database
            fetcher: Wikipedia content fetcher
            judge_provider: Judge provider to use (default: "dbpedia")
            verbose: Print progress messages
        """
        self.llm_client = llm_client
        self.sdow_db = sdow_db
        self.fetcher = fetcher
        self.verbose = verbose

        # Initialize category judge
        self.judge = create_judge(judge_provider)

    async def verify_path(
        self,
        path: List[str],
        constraints: List[str],
        skip_first: bool = True,
    ) -> Dict[str, Any]:
        """
        Verify that a path doesn't violate constraints.

        Args:
            path: List of page titles in the navigation path
            constraints: List of DBpedia category names to avoid (constraints)
            skip_first: Skip verifying the first page (start page)

        Returns:
            Dict with verification results:
            - valid: bool - whether path is valid
            - invalid_steps: List[dict] - steps that violate constraints
            - violations_by_page: Dict[str, List[str]] - constraints violated per page
            - total_violations: int - total number of constraint violations
        """
        if self.verbose:
            print(f"\n{'='*70}")
            print(f"PATH VERIFICATION")
            print(f"{'='*70}")
            print(f"Pages: {len(path)}")
            print(f"Constraints (forbidden categories): {', '.join(constraints)}")
            print(f"{'='*70}\n")

        invalid_steps = []
        violations_by_page = {}
        total_violations = 0

        if not constraints:
            if self.verbose:
                print("⚠ No constraints to check")
            return {
                "valid": True,
                "invalid_steps": [],
                "violations_by_page": {},
                "total_violations": 0,
            }

        # Verify each page in path
        start_idx = 1 if skip_first else 0

        for i, page_title in enumerate(path[start_idx:], start_idx):
            if self.verbose:
                print(f"Checking page {i}/{len(path)-1}: {page_title}")

            # Get page data
            page_data = self.sdow_db.find_page_by_title(page_title)
            if not page_data:
                if self.verbose:
                    print(f"  ⚠ Page not found in database: {page_title}")
                continue

            # Fetch introduction
            intro = self.fetcher.fetch_introduction(page_title)
            if not intro:
                intro = "No introduction available."

            # Classify page into DBpedia categories
            # Run in thread pool since classifier is synchronous
            import asyncio
            loop = asyncio.get_event_loop()
            page_categories = await loop.run_in_executor(
                None,
                lambda: self.judge.classify(page_title, intro)
            )

            if self.verbose:
                print(f"  Categories: {', '.join(page_categories)}")

            # Check if any category matches a constraint (violation)
            page_violations = []
            for category in page_categories:
                if category in constraints:
                    page_violations.append(category)
                    total_violations += 1
                    if self.verbose:
                        print(f"    ✗ VIOLATION: {category}")

            if page_violations:
                violations_by_page[page_title] = page_violations
                invalid_steps.append({
                    "step": i,
                    "page": page_title,
                    "violations": page_violations,
                })

        valid = len(invalid_steps) == 0

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"VERIFICATION RESULT")
            print(f"{'='*70}")
            print(f"Valid path: {'✓ YES' if valid else '✗ NO'}")
            print(f"Invalid steps: {len(invalid_steps)}")
            print(f"Total violations: {total_violations}")
            if invalid_steps:
                print(f"\nViolations by page:")
                for page, viols in violations_by_page.items():
                    print(f"  • {page}: {', '.join(viols)}")
            print(f"{'='*70}\n")

        return {
            "valid": valid,
            "invalid_steps": invalid_steps,
            "violations_by_page": violations_by_page,
            "total_violations": total_violations,
        }


async def verify_agent_result(
    result_data: Dict[str, Any],
    llm_provider: str = "openai",
    llm_model: str = "gpt-4o-mini",
    sdow_db_path: str = "data/sdow.sqlite",
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Verify an agent result and add verification data.

    Args:
        result_data: Agent result dict (from JSON)
        llm_provider: LLM provider for judgment
        llm_model: LLM model for judgment
        sdow_db_path: Path to SDOW database
        verbose: Print progress

    Returns:
        Enhanced result dict with verification data
    """
    from .models.vllm_client import create_client

    # Initialize components
    llm_client = create_client(provider=llm_provider, model=llm_model)
    sdow_db = ExtendedSDOWDatabase(Path(sdow_db_path))
    fetcher = WikiContentFetcher()

    verifier = PathVerifier(
        llm_client=llm_client,
        sdow_db=sdow_db,
        fetcher=fetcher,
        verbose=verbose,
    )

    # Verify the path
    verification = await verifier.verify_path(
        path=result_data["path"],
        constraints=result_data.get("constraints", []),
        skip_first=True,  # Don't check start page
    )

    # Close client
    await llm_client.close()

    # Add verification data to result
    result_with_verification = result_data.copy()
    result_with_verification["verification"] = verification

    return result_with_verification
