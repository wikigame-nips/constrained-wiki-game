"""
Pydantic schemas for structured LLM inputs and outputs.
"""

from typing import List, Optional, Tuple, Any, Dict
from pydantic import BaseModel, Field

# Cache for judge instance to avoid reloading model
_JUDGE_CACHE = None
_CATEGORY_DESCRIPTIONS_CACHE: Dict[str, str] = {}


class NavigationStep(BaseModel):
    """LLM's decision for the next navigation step."""

    next_page: str = Field(
        ...,
        description="The title of the Wikipedia page to navigate to next. Must be one of the available links.",
    )
    reasoning: str = Field(
        ...,
        description="Brief explanation for why this page was chosen to reach the goal."
    )
    restriction_reasoning: str = Field(
        default="",
        description="Explain how your choice complies with the category constraints. If there are no constraints, leave empty.",
    )


class NavigationContext(BaseModel):
    """Context provided to the LLM for making navigation decisions."""

    current_page: str = Field(..., description="Current Wikipedia page title")
    target_page: str = Field(..., description="Goal/target Wikipedia page title")
    target_intro: Optional[str] = Field(None, description="Introduction text of the target page for context")
    current_intro: Optional[str] = Field(None, description="Introduction text of the current page for context")
    constraints: List[str] = Field(
        default_factory=list,
        description="List of category constraints to avoid (e.g., 'food', 'persons')",
    )
    available_links: List[str] = Field(
        ..., description="List of Wikipedia page titles linked from current page"
    )
    visited_pages: List[str] = Field(
        default_factory=list,
        description="List of pages already visited (cannot be repeated)",
    )
    step_number: int = Field(default=1, description="Current step number")
    max_steps: int = Field(default=50, description="Maximum allowed steps")
    previous_error: Optional[str] = Field(
        None,
        description="Error message from previous attempt (if any) to help avoid repeating mistakes"
    )

    def to_prompt(self) -> str:
        """Convert context to a formatted prompt for the LLM."""
        from ..prompts import build_navigation_prompt

        return build_navigation_prompt(self)


class AgentRunResult(BaseModel):
    """Result of a complete agent run on a benchmark."""

    benchmark_id: str
    model_name: str
    success: bool
    steps_taken: int
    path: List[str]
    final_page: str
    error_message: Optional[str] = None
    total_time_seconds: float
    tokens_used: Optional[int] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    pages_with_restrictions: int = 0
    all_decisions: List[Tuple[int, str, str, str, str, Optional[str], bool]] = []  # (step, current, next, reasoning, restriction_reasoning, thinking, failed)
