#!/usr/bin/env python3
"""
Manage constraint definitions for category filtering.

This module provides functionality to create, store, and retrieve constraint
definitions that specify which Wikipedia page categories should be avoided.
"""

from pathlib import Path
from typing import List, Optional
from navigator.database.sdow import ExtendedSDOWDatabase


class ConstraintManager:
    """Manage constraint definitions."""

    # Default constraints with clear, specific definitions
    DEFAULT_CONSTRAINTS = {
        "food": {
            "description": "Pages about food, dishes, ingredients, beverages, or culinary topics",
            "prompt_template": (
                "Determine if this Wikipedia page is primarily about food, dishes, "
                "ingredients, beverages, recipes, restaurants, or culinary topics. "
                "This includes specific foods (pizza, sushi), ingredients (flour, tomatoes), "
                "beverages (wine, coffee), and food-related concepts (cooking techniques, cuisines).\n\n"
                "Title: {title}\n"
                "Introduction: {intro}\n\n"
                "Is this page primarily about food or culinary topics?"
            )
        },
        "persons": {
            "description": "Pages that are biographies of individual people",
            "prompt_template": (
                "Determine if this Wikipedia page is a biography of a specific individual person. "
                "This includes historical figures, celebrities, politicians, scientists, artists, etc. "
                "Do NOT match pages about groups of people, organizations, or fictional characters.\n\n"
                "Title: {title}\n"
                "Introduction: {intro}\n\n"
                "Is this page a biography of a real individual person?"
            )
        },
        "places": {
            "description": "Pages about geographic locations (cities, countries, regions, landmarks)",
            "prompt_template": (
                "Determine if this Wikipedia page is primarily about a geographic location "
                "such as a city, country, state, region, landmark, building, or physical place. "
                "This includes both natural features (mountains, rivers) and human-made locations "
                "(cities, monuments, buildings).\n\n"
                "Title: {title}\n"
                "Introduction: {intro}\n\n"
                "Is this page primarily about a geographic location or place?"
            )
        },
        "music": {
            "description": "Pages about music, musicians, bands, albums, songs, or musical concepts",
            "prompt_template": (
                "Determine if this Wikipedia page is primarily about music. "
                "This includes musicians (solo artists, band members), bands/groups, "
                "albums, songs, musical instruments, music genres, music theory, "
                "and music-related concepts.\n\n"
                "Title: {title}\n"
                "Introduction: {intro}\n\n"
                "Is this page primarily about music or music-related topics?"
            )
        },
        "sports": {
            "description": "Pages about sports, athletes, teams, competitions, or sporting events",
            "prompt_template": (
                "Determine if this Wikipedia page is primarily about sports. "
                "This includes specific sports (basketball, soccer), athletes, "
                "sports teams, competitions, tournaments, sporting events, "
                "and sports-related concepts (rules, equipment, venues).\n\n"
                "Title: {title}\n"
                "Introduction: {intro}\n\n"
                "Is this page primarily about sports or sports-related topics?"
            )
        },
        "organizations": {
            "description": "Pages about companies, corporations, institutions, or organizations",
            "prompt_template": (
                "Determine if this Wikipedia page is primarily about an organization, "
                "company, corporation, institution, non-profit, government agency, "
                "or any organized group. This includes businesses, universities, "
                "government bodies, NGOs, and international organizations.\n\n"
                "Title: {title}\n"
                "Introduction: {intro}\n\n"
                "Is this page primarily about an organization or institution?"
            )
        },
        "events": {
            "description": "Pages about specific historical events, wars, battles, or incidents",
            "prompt_template": (
                "Determine if this Wikipedia page is primarily about a specific event, "
                "incident, war, battle, crisis, disaster, or historical occurrence. "
                "This includes wars, revolutions, natural disasters, accidents, "
                "and other time-specific events.\n\n"
                "Title: {title}\n"
                "Introduction: {intro}\n\n"
                "Is this page primarily about a specific event or incident?"
            )
        }
    }

    def __init__(self, db_path: Path):
        """
        Initialize constraint manager.

        Args:
            db_path: Path to the SQLite database
        """
        self.db_path = db_path

    def initialize_default_constraints(self) -> int:
        """
        Add default constraints to database if not present.

        Returns:
            Number of constraints added
        """
        added_count = 0

        with ExtendedSDOWDatabase(self.db_path) as db:
            for name, config in self.DEFAULT_CONSTRAINTS.items():
                existing = db.get_constraint(name)
                if not existing:
                    db.add_constraint(
                        name=name,
                        description=config["description"],
                        prompt_template=config["prompt_template"]
                    )
                    added_count += 1

        return added_count

    def list_constraints(self) -> List[dict]:
        """
        List all active constraints.

        Returns:
            List of constraint dictionaries with id, name, description
        """
        with ExtendedSDOWDatabase(self.db_path) as db:
            return db.list_active_constraints()

    def get_constraint(self, name: str) -> Optional[dict]:
        """
        Get a specific constraint by name.

        Args:
            name: Constraint name

        Returns:
            Constraint dictionary or None if not found
        """
        with ExtendedSDOWDatabase(self.db_path) as db:
            return db.get_constraint(name)

    def add_custom_constraint(
        self,
        name: str,
        description: str,
        prompt_template: str
    ) -> int:
        """
        Add a custom constraint definition.

        Args:
            name: Unique constraint name (lowercase, no spaces)
            description: Human-readable description
            prompt_template: LLM prompt template with {title} and {intro} placeholders

        Returns:
            ID of the newly created constraint

        Raises:
            ValueError: If constraint name already exists or is invalid
        """
        # Validate name
        if not name or ' ' in name or not name.islower():
            raise ValueError(
                "Constraint name must be lowercase without spaces"
            )

        # Validate prompt template
        if '{title}' not in prompt_template or '{intro}' not in prompt_template:
            raise ValueError(
                "Prompt template must contain {title} and {intro} placeholders"
            )

        with ExtendedSDOWDatabase(self.db_path) as db:
            # Check if exists
            existing = db.get_constraint(name)
            if existing:
                raise ValueError(f"Constraint '{name}' already exists")

            return db.add_constraint(name, description, prompt_template)

    def generate_constraint_from_examples(
        self,
        name: str,
        positive_examples: List[str],
        negative_examples: List[str],
        llm_judge
    ) -> dict:
        """
        Generate a new constraint definition using LLM and examples.

        This is an advanced feature for creating custom constraints
        using few-shot learning with positive and negative examples.

        Args:
            name: Name for the new constraint
            positive_examples: List of page titles that SHOULD match
            negative_examples: List of page titles that should NOT match
            llm_judge: An instance of CategoryJudge to use for generation

        Returns:
            Dictionary with generated constraint definition

        Note:
            This is a placeholder for future implementation.
            Currently not implemented - manual constraint creation is recommended.
        """
        raise NotImplementedError(
            "Automatic constraint generation from examples is not yet implemented. "
            "Please use add_custom_constraint() to manually define constraints."
        )


def main():
    """CLI for managing constraints."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Manage category constraints for Wikipedia BFS navigation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/sdow.sqlite"),
        help="Path to SDOW database (default: data/sdow.sqlite)"
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to execute')

    # List command
    subparsers.add_parser('list', help='List all active constraints')

    # Init command
    subparsers.add_parser('init', help='Initialize default constraints')

    # Show command
    show_parser = subparsers.add_parser('show', help='Show a specific constraint')
    show_parser.add_argument('name', help='Constraint name')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    if not args.database.exists():
        print(f"Error: Database not found: {args.database}", file=sys.stderr)
        print("\nRun with wiki_bfs_navigator.py --init-db first", file=sys.stderr)
        return 1

    manager = ConstraintManager(args.database)

    if args.command == 'list':
        constraints = manager.list_constraints()
        if not constraints:
            print("No constraints found. Run 'init' to add default constraints.")
            return 0

        print(f"\nFound {len(constraints)} active constraint(s):\n")
        for constraint in constraints:
            print(f"  • {constraint['name']}")
            print(f"    {constraint['description']}")
            print()

    elif args.command == 'init':
        print("Initializing default constraints...")
        added = manager.initialize_default_constraints()
        if added > 0:
            print(f"✓ Added {added} default constraint(s)")
        else:
            print("✓ All default constraints already exist")

        # List them
        constraints = manager.list_constraints()
        print(f"\nTotal active constraints: {len(constraints)}")
        for constraint in constraints:
            print(f"  • {constraint['name']}")

    elif args.command == 'show':
        constraint = manager.get_constraint(args.name)
        if not constraint:
            print(f"Error: Constraint '{args.name}' not found", file=sys.stderr)
            return 1

        print(f"\nConstraint: {constraint['name']}")
        print(f"Description: {constraint['description']}")
        print(f"\nPrompt Template:")
        print("-" * 70)
        print(constraint['prompt_template'])
        print("-" * 70)

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
