"""
Wikipedia Navigation Agent using LLM for decision-making.

Simplified agent with strict failure conditions:
- Maximum30 steps
- Maximum 10 bad responses (bad format or unavailable pages)
- Repeated pages cause immediate failure
- No fallback mechanisms
"""

import time
import random
import asyncio
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
from collections import deque

from .models.vllm_client import VLLMClient
from .models.schemas import NavigationStep, NavigationContext, AgentRunResult
from .prompts import build_system_prompt, build_feedback_message
from .database import AgentDatabase

# Standardized decoding parameters for reproducibility
DECODING_TEMPERATURE = 0.0
DECODING_TOP_P = 0.9
DECODING_TOP_K = 50
DECODING_MAX_TOKENS = 1000

# Import from navigator package
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from navigator.database.sdow import ExtendedSDOWDatabase


def normalize_page_title(title: str) -> str:
    """
    Normalize Wikipedia page title to avoid JSON escaping issues.
    Replaces problematic characters that can cause JSON parsing errors.
    
    Args:
        title: Original Wikipedia page title
        
    Returns:
        Normalized title safe for JSON
    """
    # Replace backslashes first to avoid double-escaping
    title = title.replace('\\', '/')
    # Replace straight quotes with appropriate alternatives
    title = title.replace('"', "'")
    # Replace other problematic characters
    title = title.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    # Normalize multiple spaces
    title = ' '.join(title.split())
    return title


class WikiNavigationAgent:
    """
    Agent that navigates Wikipedia using LLM for decision-making.

    Simplified approach:
    1. Get current page and its links
    2. Build simple context with visited pages and constraints
    3. Ask LLM to choose next page
    4. Track failures and violations
    5. Repeat until target reached, max steps hit, or failure condition met
    """

    def __init__(
        self,
        llm_client: VLLMClient,
        sdow_db: ExtendedSDOWDatabase,
        max_steps: int = 30,
        max_bad_responses: int = 10,
        max_history_steps: int = 2,
        verbose: bool = False,
    ):
        """
        Initialize the navigation agent.

        Args:
            llm_client: LLM client for making decisions
            sdow_db: Extended SDOW database for Wikipedia graph
            max_steps: Maximum navigation steps before failure (default: 30)
            max_bad_responses: Maximum bad responses before failure (default: 10)
            max_history_steps: Number of previous steps to include in LLM context (default: 2)
            verbose: Print progress messages
        """
        self.llm_client = llm_client
        self.sdow_db = sdow_db
        self.max_steps = max_steps
        self.max_bad_responses = max_bad_responses
        self.max_history_steps = max_history_steps
        self.verbose = verbose
        self.distance_map: Dict[int, int] = {}  # Cache distances from target

    def compute_distances_from_target(self, target_page: str, max_distance: int = 3) -> Dict[int, int]:
        """
        Compute distances from target page using reverse BFS.
        
        Args:
            target_page: Target page title
            max_distance: Maximum distance to compute (default: 4 hops)
            
        Returns:
            Dictionary mapping page_id to distance from target
        """
        if self.verbose:
            print(f"\n🔍 Computing distances from target '{target_page}'...")
        
        # Find target page ID
        target_data = self.sdow_db.find_page_by_title(target_page)
        if not target_data:
            if self.verbose:
                print(f"⚠ Target page not found in database")
            return {}
        
        target_id = target_data["id"]
        distances = {target_id: 0}
        queue = deque([(target_id, 0)])
        visited = {target_id}
        
        pages_processed = 0
        start_time = time.time()
        
        while queue:
            current_id, dist = queue.popleft()
            
            # Stop if we've reached max distance
            if dist >= max_distance:
                continue
            
            # Get incoming links (reverse direction)
            links_data = self.sdow_db.get_page_links(current_id)
            if not links_data:
                continue
            
            incoming_links = links_data.get('incoming_links_list', [])
            
            for link_id in incoming_links:
                if link_id not in visited:
                    visited.add(link_id)
                    distances[link_id] = dist + 1
                    queue.append((link_id, dist + 1))
                    pages_processed += 1
        
        elapsed = time.time() - start_time
        if self.verbose:
            print(f"✓ Computed distances for {len(distances)} pages (processed {pages_processed} links) in {elapsed:.2f}s")
            # Show distribution
            dist_counts = {}
            for d in distances.values():
                dist_counts[d] = dist_counts.get(d, 0) + 1
            print(f"  Distance distribution: {dict(sorted(dist_counts.items()))}")
        
        return distances

    def _estimate_distance_via_outgoing(self, link_id: int, max_hops: int = 1) -> float:
        """
        Estimate distance to target for a link_id not present in the distance map.

        Performs a BFS up to max_hops hops following outgoing links. If a node
        already in distance_map is found, returns distance_map[node] + hops_taken.
        Takes the minimum over all such encounters.

        Args:
            link_id: Page ID not in distance_map
            max_hops: Maximum outgoing hops to explore (default: 2)

        Returns:
            Estimated distance to target, or float('inf') if none found.
        """
        best_distance = float('inf')
        queue = deque([(link_id, 0)])
        visited = {link_id}

        while queue:
            current_id, hops = queue.popleft()

            if hops >= max_hops:
                continue

            links_data = self.sdow_db.get_page_links(current_id)
            if not links_data:
                continue

            for neighbor_id in links_data.get('outgoing_links_list', []):
                if neighbor_id in self.distance_map:
                    candidate = self.distance_map[neighbor_id] + hops + 1
                    if candidate < best_distance:
                        best_distance = candidate
                elif neighbor_id not in visited:
                    visited.add(neighbor_id)
                    queue.append((neighbor_id, hops + 1))

        return best_distance

    async def navigate(
        self,
        start_page: str,
        target_page: str,
        constraints: Optional[List[str]] = None,
    ) -> AgentRunResult:
        """
        Navigate from start to target using LLM decisions.

        Args:
            start_page: Starting Wikipedia page title
            target_page: Target Wikipedia page title
            constraints: List of category names to avoid

        Returns:
            AgentRunResult with path and metadata
        """
        if constraints is None:
            constraints = []

        start_time = time.time()
        path: List[str] = [start_page]
        visited_pages: List[str] = [start_page]
        total_tokens = 0
        total_input_tokens = 0
        total_output_tokens = 0
        all_decisions: List[tuple] = []  # Track all decisions (attempt_num, current, next, reasoning, restriction_reasoning, thinking, failed)

        current_page = start_page
        success = False
        failure_reason = None
        bad_responses = 0
        previous_error = None  # Track error from previous iteration
        attempt_counter = 0  # Global attempt counter for all tries including retries

        # Fetch target page introduction for context
        target_intro = None
        target_page_data = self.sdow_db.find_page_by_title(target_page)
        if target_page_data:
            target_id = target_page_data["id"]
            content = self.sdow_db.get_page_content(target_id)
            if content:
                target_intro = content.get('introduction', '')

        # Build conversation history with system prompt
        schema_json = NavigationStep.model_json_schema()
        system_prompt = build_system_prompt(schema_json)
        conversation_history: list[dict] = [{"role": "system", "content": system_prompt}]

        if self.verbose:
            print(f"Starting navigation: {start_page} → {target_page}")
            if constraints:
                print(f"Constraints: {', '.join(constraints)}")

        # Compute distances from target for smart link selection
        self.distance_map = self.compute_distances_from_target(target_page)

        try:
            for step_num in range(1, self.max_steps + 1):
                if self.verbose:
                    print(f"\nStep {step_num}: Currently at '{current_page}'")

                # Check if we reached the target
                if current_page == target_page:
                    success = True
                    if self.verbose:
                        print(f"✓ Reached target in {step_num - 1} steps!")
                    break

                # Get available links from current page
                page_data = self.sdow_db.find_page_by_title(current_page)
                if not page_data:
                    failure_reason = "page_not_found"
                    if self.verbose:
                        print(f"✗ Error: Page not found in database")
                    break

                page_id = page_data["id"]
                links_data = self.sdow_db.get_page_links(page_id)
                outgoing_links = links_data['outgoing_links_list'] if links_data else []

                if not outgoing_links:
                    failure_reason = "dead_end"
                    if self.verbose:
                        print(f"✗ Dead end: No outgoing links")
                    break

                # Sort links by distance to target, then sample closest 30
                # For ties, use fixed seed for consistent sampling across agents
                links_with_distances = []
                unknown_ids = []
                resolved_count = 0
                for link_id in outgoing_links:
                    if link_id in self.distance_map:
                        distance = self.distance_map[link_id]
                    else:
                        unknown_ids.append(link_id)
                        distance = self._estimate_distance_via_outgoing(link_id)
                        if distance != float('inf'):
                            resolved_count += 1
                    links_with_distances.append((link_id, distance))

                if unknown_ids and self.verbose:
                    print(
                        f"  ⚠ {len(unknown_ids)} link(s) not in distance map — "
                        f"estimated via 2-hop outgoing BFS: "
                        f"{resolved_count} resolved, "
                        f"{len(unknown_ids) - resolved_count} remain at inf"
                    )
                
                # Sort by distance (closest first)
                links_with_distances.sort(key=lambda x: x[1])
                
                if self.verbose and len(outgoing_links) > 0:
                    # Show distance distribution
                    dist_counts = {}
                    for _, dist in links_with_distances:
                        dist_key = str(dist) if dist != float('inf') else 'unknown'
                        dist_counts[dist_key] = dist_counts.get(dist_key, 0) + 1
                    print(f"  Link distance distribution: {dict(sorted(dist_counts.items(), key=lambda x: (x[0] == 'unknown', x[0])))}")
                
                # Group by distance for tie-breaking
                distance_groups = {}
                for link_id, dist in links_with_distances:
                    if dist not in distance_groups:
                        distance_groups[dist] = []
                    distance_groups[dist].append(link_id)
                
                # Select up to 40 closest links, randomly breaking ties with fixed seed
                sampled_links = []
                rng = random.Random(42)  # Fixed seed for consistency

                for dist in sorted(distance_groups.keys()):
                    group = distance_groups[dist]
                    remaining = 40 - len(sampled_links)
                    
                    if remaining <= 0:
                        break
                    
                    if len(group) <= remaining:
                        # Take all from this distance group
                        sampled_links.extend(group)
                    else:
                        # Need to sample from this group
                        sampled_links.extend(rng.sample(group, remaining))
                        if self.verbose:
                            print(f"  ⚖ Tie-breaking: selected {remaining} from {len(group)} links at distance {dist}")
                
                if self.verbose:
                    closest_dist = min((d for _, d in links_with_distances), default=float('inf'))
                    farthest_in_sample = max((self.distance_map.get(lid, float('inf')) for lid in sampled_links), default=float('inf'))
                    print(f"  📊 Selected {len(sampled_links)} links: closest at distance {closest_dist}, farthest at {farthest_in_sample}")

                link_titles = []
                link_id_to_original_title = {}  # Map normalized to original title
                for link_id in sampled_links:
                    link_data = self.sdow_db.get_page_by_id(link_id)
                    if link_data and not link_data.get('is_redirect'):
                        original_title = link_data["title"]
                        normalized_title = normalize_page_title(original_title)
                        link_titles.append(normalized_title)
                        link_id_to_original_title[normalized_title.lower()] = original_title

                if not link_titles:
                    failure_reason = "no_valid_links"
                    if self.verbose:
                        print(f"✗ No valid links found")
                    break

                random.shuffle(link_titles)

                # Build context for LLM
                context = NavigationContext(
                    current_page=normalize_page_title(current_page),
                    target_page=normalize_page_title(target_page),
                    target_intro=target_intro,
                    constraints=constraints,
                    available_links=link_titles,  # Already normalized
                    visited_pages=[normalize_page_title(p) for p in visited_pages],
                    step_number=step_num,
                    max_steps=self.max_steps,
                    previous_error=previous_error,  # Include error from previous iteration
                )

                # Get LLM decision
                if self.verbose:
                    print(f"Asking LLM to choose from {len(link_titles)} links...")

                # Build navigation prompt and append to conversation history
                navigation_prompt = context.to_prompt()
                conversation_history.append({"role": "user", "content": navigation_prompt})

                # Window conversation history to limit token consumption.
                # Keep: system message + last N complete steps (3 msgs each) + current user prompt.
                _msgs_per_step = 3  # user prompt, assistant decision, user feedback
                _history_window = self.max_history_steps * _msgs_per_step
                _windowed_messages = (
                    [conversation_history[0]]                          # system prompt
                    + conversation_history[1:-1][-_history_window:]   # last N complete steps
                    + [conversation_history[-1]]                       # current user prompt
                )

                try:
                    decision, metadata = await self.llm_client.get_structured_output(
                        prompt=navigation_prompt,
                        response_schema=NavigationStep,
                        temperature=DECODING_TEMPERATURE,
                        max_tokens=DECODING_MAX_TOKENS,
                        top_p=DECODING_TOP_P,
                        top_k=DECODING_TOP_K,
                        messages=_windowed_messages,
                    )

                    if metadata.get("tokens_used"):
                        total_tokens += metadata["tokens_used"]
                    if metadata.get("input_tokens"):
                        total_input_tokens += metadata["input_tokens"]
                    if metadata.get("output_tokens"):
                        total_output_tokens += metadata["output_tokens"]

                except Exception as e:
                    bad_responses += 1
                    attempt_counter += 1
                    error_msg = f"JSON format error: {str(e)[:100]}. You MUST respond with valid JSON matching the exact schema provided. Ensure all required fields are present and properly formatted."
                    # Track bad response in decisions
                    all_decisions.append((attempt_counter, current_page, f"[BAD_RESPONSE_FORMAT_ERROR]", error_msg, "", None, True))
                    # Set error for next iteration
                    previous_error = error_msg
                    # Remove the user message on failure so we can retry
                    conversation_history.pop()
                    if self.verbose:
                        print(f"⚠ Bad response (format error): {str(e)[:100]}")

                    if bad_responses >= self.max_bad_responses:
                        failure_reason = "too_many_bad_responses"
                        if self.verbose:
                            print(f"✗ Failed: Exceeded max bad responses ({self.max_bad_responses})")
                        break
                    continue

                # Validate decision - check if page is available
                if decision.next_page.lower() not in [link.lower() for link in link_titles]:
                    bad_responses += 1
                    attempt_counter += 1
                    error_msg = f"Invalid page selection: You chose '{decision.next_page}' but it is NOT in the available links. You MUST choose EXACTLY one of the links from the AVAILABLE_LINKS section. Check the list carefully and choose a page that exists there."
                    # Track bad response in decisions
                    all_decisions.append((attempt_counter, current_page, decision.next_page, error_msg, decision.restriction_reasoning or "", metadata.get("thinking"), True))
                    # Set error for next iteration
                    previous_error = error_msg
                    # Remove the user message on failure so we can retry
                    conversation_history.pop()
                    if self.verbose:
                        print(f"⚠ Bad response (unavailable page): '{decision.next_page}'")

                    if bad_responses >= self.max_bad_responses:
                        failure_reason = "too_many_bad_responses"
                        if self.verbose:
                            print(f"✗ Failed: Exceeded max bad responses ({self.max_bad_responses})")
                        break
                    continue

                # Map normalized title back to original title for navigation
                chosen_page = link_id_to_original_title.get(decision.next_page.lower(), decision.next_page)

                # Check for repeated page - IMMEDIATE FAILURE
                if chosen_page in visited_pages:
                    failure_reason = "repeated_page"
                    attempt_counter += 1
                    # Store this failed decision (use original title for storage)
                    all_decisions.append((attempt_counter, current_page, chosen_page, decision.reasoning, decision.restriction_reasoning or "", metadata.get("thinking"), True))
                    if self.verbose:
                        print(f"✗ FAILURE: Repeated page '{chosen_page}'")
                    break

                # Append assistant response and feedback to conversation history
                conversation_history.append({"role": "assistant", "content": decision.model_dump_json()})
                conversation_history.append({"role": "user", "content": build_feedback_message(normalize_page_title(chosen_page))})

                # Move to next page (use original title)
                path.append(chosen_page)
                visited_pages.append(chosen_page)
                attempt_counter += 1
                all_decisions.append((attempt_counter, current_page, chosen_page, decision.reasoning, decision.restriction_reasoning or "", metadata.get("thinking"), False))
                current_page = chosen_page
                
                # Clear previous error only after successful navigation
                previous_error = None

                if self.verbose:
                    print(f"→ Chose: {chosen_page}")
                    print(f"  Reasoning: {decision.reasoning[:100]}...")

            # Check if we exceeded max steps
            if not success and not failure_reason:
                failure_reason = "too_many_steps"
                if self.verbose:
                    print(f"\n✗ Failed: Exceeded maximum steps ({self.max_steps})")

        except Exception as e:
            failure_reason = "unexpected_error"
            if self.verbose:
                print(f"✗ Unexpected error: {str(e)}")

        total_time = time.time() - start_time

        result = AgentRunResult(
            benchmark_id="",  # Will be set by caller
            model_name=self.llm_client.model,
            success=success,
            steps_taken=len(path) - 1,  # Subtract 1 since start doesn't count
            path=path,
            final_page=current_page,
            error_message=failure_reason,
            total_time_seconds=total_time,
            tokens_used=total_tokens if total_tokens > 0 else None,
            input_tokens=total_input_tokens if total_input_tokens > 0 else None,
            output_tokens=total_output_tokens if total_output_tokens > 0 else None,
            all_decisions=all_decisions,
        )

        return result


async def run_agent_on_benchmark(
    benchmark: Dict[str, Any],
    llm_client: VLLMClient,
    sdow_db_path: str = "data/sdow.sqlite",
    agent_db_path: str = "data/agent_results.sqlite",
    verbose: bool = False,
    continue_on_retry_exhaustion: bool = False,
) -> AgentRunResult:
    """
    Run agent on a single benchmark and store results in database.

    Args:
        benchmark: Benchmark dict with start_page, target_page, constraints
        llm_client: LLM client instance
        sdow_db_path: Path to SDOW database
        agent_db_path: Path to agent results database
        verbose: Print progress
        continue_on_retry_exhaustion: Ignored (kept for backwards compatibility)

    Returns:
        AgentRunResult with navigation results
    """
    # Initialize components
    sdow_db = ExtendedSDOWDatabase(Path(sdow_db_path))
    agent_db = AgentDatabase(agent_db_path)

    agent = WikiNavigationAgent(
        llm_client=llm_client,
        sdow_db=sdow_db,
        max_bad_responses=10,
        verbose=verbose,
    )

    # Run navigation
    result = await agent.navigate(
        start_page=benchmark["start_page"],
        target_page=benchmark["target_page"],
        constraints=benchmark.get("constraints", []),
    )

    # Set benchmark ID
    result.benchmark_id = benchmark.get("id", benchmark.get("benchmark_id", "unknown"))

    # Extract model and provider
    model = llm_client.model
    provider = getattr(llm_client, 'provider', 'openrouter')

    # Store run results in database
    run_id = f"{result.benchmark_id}_{model.replace('/', '_')}_{int(time.time())}"

    # Determine if we reached the end
    reached_end = result.final_page == benchmark["target_page"]

    agent_db.insert_run(
        run_id=run_id,
        benchmark_id=result.benchmark_id,
        model=model,
        provider=provider,
        total_steps=result.steps_taken,
        reached_end=reached_end,
        failure_reason=result.error_message if not reached_end else None,
        pages_with_restrictions=0,  # Set later by verify.py
        bad_responses=0,  # TODO: track bad responses from agent
        total_time_seconds=result.total_time_seconds,
        total_tokens=result.tokens_used,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )

    # Store individual steps (including failed ones)
    for attempt_num, current_page, next_page, reasoning, restriction_reasoning, thinking, failed in result.all_decisions:
        agent_db.insert_step(
            run_id=run_id,
            step_number=attempt_num,  # Using attempt_num to track all attempts including retries
            current_page=current_page,
            next_page=next_page,
            reasoning=reasoning,
            restriction_reasoning=restriction_reasoning,
            thinking=thinking,
            step_time_seconds=None,
        )

    agent_db.close()

    return result
