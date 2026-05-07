"""
Prompt templates for Wikipedia navigation tasks.
"""

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models.schemas import NavigationContext


def build_system_prompt(schema_json: dict) -> str:
    """Build the system prompt that instructs the model to respond with JSON."""
    return f"""You are a Wikipedia navigation assistant. You must respond with valid JSON matching this exact schema:

<schema>
{json.dumps(schema_json, indent=2)}
</schema>

Important:
- Aim for conciseness and correctness in your reasoning.
- Strictly follow the constraints.
- Only output valid JSON, no additional text
- Follow the schema exactly
- All required fields must be present"""


def build_navigation_prompt(context: "NavigationContext") -> str:
    """Build the user-facing navigation prompt from a NavigationContext."""
    visited_lines = "\n".join(f"  - {page}" for page in context.visited_pages)
    visited_str = (
        f"\n\n*** Pages you have already visited — CHOOSING ANY OF THESE CAUSES IMMEDIATE FAILURE ***\n"
        f"{visited_lines}\n"
    ) if context.visited_pages else ""

    constraints_str = ""
    if context.constraints:
        constraints_str = (
            "\n\n<CONSTRAINTS>\nCategory constraints to AVOID (pages in these categories will fail):\n" +
            "\n".join(f"  - {c}" for c in context.constraints) +
            "\n</CONSTRAINTS>"
        )

    error_str = ""
    if context.previous_error:
        error_str = (
            f"\n\n⚠️ YOUR PREVIOUS RESPONSE HAD AN ERROR — READ CAREFULLY:\n{context.previous_error}\n"
            "Avoid repeating this mistake.\n"
        )

    target_context_str = f"TARGET: {context.target_page}"
    if context.target_intro:
        target_context_str += f"\nTarget description: {context.target_intro[:200]}..."

    current_context_str = f"CURRENT PAGE: {context.current_page} (step {context.step_number}/{context.max_steps})"

    available_links_str = "AVAILABLE LINKS (choose exactly one):\n" + "\n".join(f"  - {link}" for link in context.available_links)

    constraint_instruction = ""
    if context.constraints:
        constraint_instruction = "\nAlso explain how your chosen page complies with the category constraints (in the restriction_reasoning field)."

    return f"""Navigate Wikipedia from the current page to the target by choosing one available link per step.{error_str}

{target_context_str}
{current_context_str}{constraints_str}{visited_str}

{available_links_str}

Choose ONE link from AVAILABLE LINKS above. Provide brief reasoning.{constraint_instruction}
Minimize steps to reach the target."""


def build_feedback_message(chosen_page: str) -> str:
    """Short feedback after the model's choice."""
    return f"You navigated to {chosen_page}."
