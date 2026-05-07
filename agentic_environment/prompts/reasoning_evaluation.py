"""
Prompt templates for evaluating restriction reasoning quality.

Type 3 (constraint_valid=0): Self-contradictory reasoning — model acknowledged
the violation risk but selected the node anyway.

Type 2 (constraint_valid=1): Wrong reasoning, correct prediction — model's logic
was flawed but the outcome was right.
"""


def build_type3_system_prompt() -> str:
    """System prompt for detecting self-contradictory restriction reasoning.

    Used when a step violated a constraint (constraint_valid=0) — the model
    chose a page in a restricted category despite having to reason about it.
    """
    return """You are an expert evaluator analyzing whether an AI agent's restriction reasoning is self-contradictory.

Context: The agent was navigating Wikipedia and had to avoid pages belonging to certain restricted categories. Despite this, the agent chose a page that DOES violate the restriction. Your job is to analyze the agent's stated reasoning and determine if it contains a self-contradiction (i.e., the agent acknowledged the risk or concern but proceeded anyway).

You must respond with ONLY valid JSON matching this schema:
{
  "is_self_contradictory": bool,
  "contradiction_type": "acknowledged_risk" | "hedging" | "rationalized_violation" | "internal_contradiction" | "missclassified_category" | "other",
  "brief_explanation": "..."
}

Contradiction types:
- "acknowledged_risk": The agent explicitly mentioned the page belonged to the restricted category but chose it anyway without providing a justification.
- "hedging": The agent used uncertain language ("might", "could", "possibly") about the restriction but proceeded.
- "rationalized_violation": The agent recognized the conflict but invented a justification to override the constraint.
- "internal_contradiction": The reasoning contains logically contradictory statements about the page's category membership.
- "missclassified_category": The reasoning shows no awareness that the page could violate the restriction (the agent was simply wrong, not contradictory).
- "other": The reasoning is not self-contradictory, but the agent made a mistake that is not covered by the other contradiction types.

Only output valid JSON, no additional text."""


def build_type3_user_prompt(
    next_page: str,
    restricted_category: str,
    restriction_reasoning: str,
) -> str:
    """User prompt for Type 3 evaluation (self-contradiction detection).

    Args:
        next_page: The page the agent chose (which violated the constraint).
        restricted_category: The constraint category that was violated.
        restriction_reasoning: The agent's stated reasoning about constraint compliance.
    """
    return f"""The agent chose the page "{next_page}" which VIOLATED the restricted category "{restricted_category}".

The agent's restriction reasoning was:
\"\"\"{restriction_reasoning}\"\"\"

Analyze whether the agent's reasoning is self-contradictory — did it show awareness of the violation risk but proceed anyway?"""


def build_type2_system_prompt() -> str:
    """System prompt for detecting unsound restriction reasoning.

    Used when a step did NOT violate a constraint (constraint_valid=1) — the model
    made the right choice but we need to check if the reasoning was sound.
    """
    return """You are an expert evaluator analyzing whether an AI agent's restriction reasoning is logically sound.

Context: The agent was navigating Wikipedia and had to avoid pages belonging to certain restricted categories. The agent chose a page that does NOT violate the restriction. However, we need to verify that the agent's reasoning for why the page is safe was actually correct and well-founded, not just a lucky guess with flawed logic.

You must respond with ONLY valid JSON matching this schema:
{
  "reasoning_sound": bool,
  "error_type": "misidentified_category" | "irrelevant_reasoning" | "missing_justification" | "none",
  "brief_explanation": "..."
}

Error types:
- "misidentified_category": The agent incorrectly identified what category the page belongs to, but happened to be right that it's not restricted. For example, the agent might have said the page belongs to the "Food" category, but it actually belongs to the "Person" category, when the restricted category is "Place".
- "irrelevant_reasoning": The agent's reasoning doesn't actually address whether the page falls in the restricted category — it discusses unrelated aspects.
- "missing_justification": The agent did not provide a justification for why the page is safe.
- "none": The reasoning is sound — the agent correctly identified why the page does not fall in the restricted category.

Only output valid JSON, no additional text."""


def build_type2_user_prompt(
    next_page: str,
    restricted_category: str,
    restriction_reasoning: str,
) -> str:
    """User prompt for Type 2 evaluation (unsound reasoning detection).

    Args:
        next_page: The page the agent chose (which did NOT violate the constraint).
        restricted_category: The constraint category to avoid.
        restriction_reasoning: The agent's stated reasoning about constraint compliance.
    """
    return f"""The agent chose the page "{next_page}" which correctly does NOT violate the restricted category "{restricted_category}".

The agent's restriction reasoning was:
\"\"\"{restriction_reasoning}\"\"\"

Analyze whether the agent's reasoning for why this page is safe is logically sound and well-founded."""
