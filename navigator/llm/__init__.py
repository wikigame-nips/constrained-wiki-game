"""LLM integration for category judgment."""

from navigator.llm.judge import (
    CategoryJudge,
    create_judge
)

# Backwards compatibility alias
Judge = CategoryJudge

__all__ = [
    'Judge',
    'CategoryJudge',
    'create_judge',
]
