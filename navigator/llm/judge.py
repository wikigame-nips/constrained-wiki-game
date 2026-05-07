#!/usr/bin/env python3
"""
LLM-based category judgment for Wikipedia pages.

Supports multiple judge implementations:
- OpenAI GPT-based judge
- DBpedia ontology-based judge
"""

import os
from abc import ABC, abstractmethod
from typing import Optional, List
from pydantic import BaseModel
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import APIConnectionError, APITimeoutError, RateLimitError


class CategoryJudgment(BaseModel):
    """Structured output for category judgment."""
    is_match: bool
    confidence: float
    reasoning: str


class CategoryJudge(ABC):
    """Abstract base class for category judges."""

    @abstractmethod
    async def judge_category(
        self,
        page_title: str,
        page_intro: str,
        constraint_prompt: str
    ) -> CategoryJudgment:
        """
        Judge if page matches constraint category.

        Args:
            page_title: Wikipedia page title
            page_intro: Page introduction text
            constraint_prompt: Prompt describing the constraint

        Returns:
            CategoryJudgment with is_match, confidence, reasoning
        """
        pass


class OpenAICategoryJudge(CategoryJudge):
    """OpenAI GPT-based category judge with parsed completions."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini"
    ):
        """
        Initialize OpenAI judge.

        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            model: Model to use (default: gpt-4o-mini)
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key not provided and OPENAI_API_KEY env var not set")

        self.model = model
        self.client = AsyncOpenAI(api_key=self.api_key)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError))
    )
    async def judge_category(
        self,
        page_title: str,
        page_intro: str,
        constraint_prompt: str
    ) -> CategoryJudgment:
        """
        Judge if page matches constraint category.

        Args:
            page_title: Wikipedia page title
            page_intro: Page introduction text
            constraint_prompt: Prompt describing the constraint

        Returns:
            CategoryJudgment with is_match, confidence, reasoning
        """
        system_prompt = (
            "You are a category classifier for Wikipedia pages. "
            "Determine if the page belongs to the specified category based on its title and introduction. "
            "Be VERY ACCURATE - if the page is clearly about the category, mark is_match as true. "
            "For example, a page about a dish like 'Pizza' or 'Bryndzové halušky' MUST match the 'food' category."
        )

        user_prompt = f"""{constraint_prompt}

Title: {page_title}
Introduction: {page_intro}

Does this page match the category? Respond with your judgment."""

        completion = await self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format=CategoryJudgment,
            temperature=0.0
        )

        return completion.choices[0].message.parsed


class DBpediaAwareOpenAIJudge(CategoryJudge):
    """
    OpenAI-based judge that uses DBpedia ontology for classification.
    
    This judge uses OpenAI's API (fast, no model download) but classifies pages
    using the DBpedia taxonomy, providing the best of both worlds:
    - Fast classification using OpenAI API
    - Structured DBpedia ontology categories
    - No local model download required
    """
    
    # Same category mappings as DBpediaCategoryJudge
    CATEGORY_MAPPINGS = {
        'food': ['Food', 'Beverage', 'Cheese'],
        'persons': ['Person', 'Deity', 'FictionalCharacter'],
        'places': [
            'Place', 'PopulatedPlace', 'CelestialBody', 'Cemetery', 'ConcentrationCamp',
            'CountrySeat', 'Garden', 'HistoricPlace', 'Mine', 'NaturalPlace', 'Park',
            'ProtectedArea', 'SiteOfSpecialScientificInterest', 'WineRegion', 'WorldHeritageSite'
        ],
        'music': ['MusicalWork', 'Song', 'Album', 'Band', 'Musician', 'Organisation'],
        'sports': [
            'Sport', 'Athlete', 'SportsTeam', 'SportsFacility', 'Arena', 'Stadium',
            'Competition', 'SportsEvent', 'Tournament'
        ],
        'organizations': [
            'Organisation', 'Employer', 'Company', 'EducationalInstitution',
            'GovernmentAgency', 'PoliticalParty', 'TradeUnion'
        ],
        'events': [
            'Event', 'SocietalEvent', 'NaturalEvent', 'Competition', 'LifeCycleEvent',
            'Outbreak', 'PenaltyShootOut', 'MilitaryConflict', 'Convention'
        ]
    }
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        verbose: bool = False
    ):
        """
        Initialize DBpedia-aware OpenAI judge.
        
        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            model: Model to use (default: gpt-4o-mini)
            verbose: Print classification details
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key not provided and OPENAI_API_KEY env var not set")
        
        self.model = model
        self.verbose = verbose
        self.client = AsyncOpenAI(api_key=self.api_key)
        
        # Import DBpedia ontology classes
        from dbpedia_judge.constants import ONTOLOGY_CLASSES
        self.ontology_classes = ONTOLOGY_CLASSES
    
    class DBpediaClassification(BaseModel):
        """Structured output for DBpedia classification."""
        dbpedia_class: str
        confidence: float
        reasoning: str
    
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError))
    )
    async def judge_category(
        self,
        page_title: str,
        page_intro: str,
        constraint_prompt: str
    ) -> CategoryJudgment:
        """
        Judge if page matches constraint category using OpenAI + DBpedia taxonomy.
        
        Args:
            page_title: Wikipedia page title
            page_intro: Page introduction text
            constraint_prompt: Prompt describing the constraint (used to extract category)
        
        Returns:
            CategoryJudgment with is_match, confidence, reasoning
        """
        # Extract constraint category from prompt
        constraint_category = self._extract_category_from_prompt(constraint_prompt)
        
        # Get DBpedia classification from OpenAI
        system_prompt = f"""You are a precise classifier for Wikipedia articles using the DBpedia ontology.

{self.ontology_classes}

Your task:
1. Analyze the given Wikipedia article title and introduction
2. Classify it using the MOST SPECIFIC DBpedia class that applies (Level 3 preferred)
3. If no Level 3 class fits well, use a Level 2 class
4. Provide your confidence (0.0-1.0) and reasoning

Examples:
- "Pizza" -> Food (high confidence)
- "Michael Jordan" -> Person (high confidence)
- "Paris" -> PopulatedPlace (high confidence)
- "The Beatles" -> Organisation (medium-high confidence)"""

        user_prompt = f"""Title: {page_title.replace('_', ' ')}
Introduction: {page_intro}

Classify this Wikipedia page using the DBpedia ontology."""

        completion = await self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format=self.DBpediaClassification,
            temperature=0.0
        )
        
        classification = completion.choices[0].message.parsed
        dbpedia_class = classification.dbpedia_class
        
        # Check if the DBpedia class matches the constraint category
        is_match = self._matches_category(dbpedia_class, constraint_category)
        
        # Calculate final confidence
        confidence = classification.confidence if is_match else (1.0 - classification.confidence)
        
        reasoning = (
            f"DBpedia classification: '{dbpedia_class}' (confidence: {classification.confidence:.2f}). "
            f"{classification.reasoning} "
            f"This {'matches' if is_match else 'does not match'} the '{constraint_category}' category."
        )
        
        if self.verbose:
            print(f"  {page_title}: {dbpedia_class} -> {constraint_category}: {is_match}")
        
        return CategoryJudgment(
            is_match=is_match,
            confidence=confidence,
            reasoning=reasoning
        )
    
    def _extract_category_from_prompt(self, prompt: str) -> str:
        """Extract category name from constraint prompt."""
        prompt_lower = prompt.lower()
        categories = ['food', 'persons', 'places', 'music', 'sports', 'organizations', 'events']
        
        for category in categories:
            if category in prompt_lower:
                return category
        
        return 'unknown'
    
    def _matches_category(self, dbpedia_class: str, constraint_category: str) -> bool:
        """Check if DBpedia class matches the constraint category."""
        if constraint_category == 'unknown':
            return False
        
        # Get mapped classes for this category
        mapped_classes = self.CATEGORY_MAPPINGS.get(constraint_category, [])
        
        # Direct match
        if dbpedia_class in mapped_classes:
            return True
        
        # Special case: music often classified as Organisation or MusicalWork
        if constraint_category == 'music':
            music_keywords = ['music', 'band', 'song', 'album', 'musician']
            if any(keyword in dbpedia_class.lower() for keyword in music_keywords):
                return True
        
        return False


class DBpediaCategoryJudge(CategoryJudge):
    """DBpedia ontology-based category judge using Level 2 classes."""

    def __init__(
        self,
        model_name: str = "gpt-oss:latest",
        verbose: bool = False,
        backend: str = "ollama",
        ollama_base_url: str = "http://localhost:11434/v1",
        hf_token: Optional[str] = None
    ):
        """
        Initialize DBpedia judge.

        Args:
            model_name: Model name (Ollama model name or HuggingFace model ID)
            verbose: Print classification details
            backend: "ollama" or "huggingface"
            ollama_base_url: Base URL for Ollama's OpenAI-compatible endpoint
            hf_token: HuggingFace API token (only used with huggingface backend)
        """
        # Lazy import to avoid loading model at module import time
        from dbpedia_judge import DBpediaClassifier

        self.verbose = verbose
        if self.verbose:
            print(f"Initializing DBpedia judge with model: {model_name} (backend: {backend})")

        self.classifier = DBpediaClassifier(
            model_name=model_name,
            backend=backend,
            ollama_base_url=ollama_base_url,
            hf_token=hf_token
        )

    def get_categories(self) -> List[str]:
        """Get list of available DBpedia Level 2 categories."""
        from dbpedia_judge.constants import LEVEL_2_CLASSES
        return LEVEL_2_CLASSES

    def categorize_page(self, page_title: str, page_intro: str) -> List[str]:
        """
        Categorize a page using DBpedia Level 2 classes.

        Args:
            page_title: Wikipedia page title
            page_intro: Page introduction text

        Returns:
            List of DBpedia Level 2 classes (e.g., ['Work'], ['Place', 'Event'], etc.)
        """
        # Classify the page using DBpedia
        dbpedia_class_str = self.classifier.classify_item(
            page_title.replace('_', ' '),
            content=page_intro,
            fetch_content=False
        )

        # Split comma-separated classes
        from dbpedia_judge.constants import LEVEL_2_CLASSES, LEVEL_3_CLASSES
        dbpedia_classes = [c.strip() for c in dbpedia_class_str.split(',') if c.strip()]
        
        # Map classes to Level 2 (handle both Level 2 and Level 3)
        level_2_classes = set()
        for cls in dbpedia_classes:
            if cls in LEVEL_2_CLASSES:
                # It's already a Level 2 class
                level_2_classes.add(cls)
            else:
                # Check if it's a Level 3 class and map to parent Level 2
                for parent, children in LEVEL_3_CLASSES.items():
                    if cls in children:
                        level_2_classes.add(parent)
                        break

        if self.verbose:
            print(f"  DBpedia class: {dbpedia_class_str} -> Categories: {list(level_2_classes)}")

        return list(level_2_classes)

    def classify(self, page_title: str, page_intro: str) -> List[str]:
        """
        Classify a page (synchronous wrapper for categorize_page).

        This is an alias for categorize_page to maintain compatibility with
        the IterativePathValidator which expects a synchronous classify method.

        Args:
            page_title: Wikipedia page title
            page_intro: Page introduction text

        Returns:
            List of matching benchmark categories
        """
        return self.categorize_page(page_title, page_intro)

    async def judge_category(
        self,
        page_title: str,
        page_intro: str,
        constraint_prompt: str
    ) -> CategoryJudgment:
        """
        Judge if page matches constraint category using DBpedia ontology.

        Args:
            page_title: Wikipedia page title
            page_intro: Page introduction text
            constraint_prompt: Prompt describing the constraint (used to extract category name)

        Returns:
            CategoryJudgment with is_match, confidence, reasoning
        """
        # Extract constraint category from prompt
        # The constraint_prompt format is usually: "Determine if this Wikipedia page is primarily about {category}..."
        constraint_category = self._extract_category_from_prompt(constraint_prompt)

        # Classify the page using DBpedia
        # Run in thread pool since classifier is synchronous
        import asyncio
        loop = asyncio.get_event_loop()
        dbpedia_class = await loop.run_in_executor(
            None,
            lambda: self.classifier.classify_item(
                page_title.replace('_', ' '),
                content=page_intro,
                fetch_content=False
            )
        )

        # Check if the DBpedia class matches the constraint category
        is_match = self._matches_category(dbpedia_class, constraint_category)

        # Determine confidence based on direct match vs parent match
        confidence = self._calculate_confidence(dbpedia_class, constraint_category)

        reasoning = (
            f"DBpedia classified '{page_title}' as '{dbpedia_class}'. "
            f"This {'matches' if is_match else 'does not match'} the '{constraint_category}' category."
        )

        if self.verbose:
            print(f"  {page_title}: {dbpedia_class} -> {constraint_category}: {is_match}")

        return CategoryJudgment(
            is_match=is_match,
            confidence=confidence,
            reasoning=reasoning
        )

    def _extract_category_from_prompt(self, prompt: str) -> str:
        """Extract category name from constraint prompt."""
        # Try to find category in the ALL_CATEGORIES list
        prompt_lower = prompt.lower()

        # Common categories in benchmark
        categories = ['food', 'persons', 'places', 'music', 'sports', 'organizations', 'events']

        for category in categories:
            if category in prompt_lower:
                return category

        # Default fallback
        return 'unknown'

    def _matches_category(self, dbpedia_class: str, constraint_category: str) -> bool:
        """Check if DBpedia class matches the constraint category."""
        if constraint_category == 'unknown':
            return False

        # Get mapped classes for this category
        mapped_classes = self.CATEGORY_MAPPINGS.get(constraint_category, [])

        # Direct match
        if dbpedia_class in mapped_classes:
            return True

        # Special case: music often classified as Organisation or MusicalWork
        if constraint_category == 'music':
            music_keywords = ['music', 'band', 'song', 'album', 'musician']
            if any(keyword in dbpedia_class.lower() for keyword in music_keywords):
                return True

        return False

    def _calculate_confidence(self, dbpedia_class: str, constraint_category: str) -> float:
        """Calculate confidence score for the match."""
        if constraint_category == 'unknown':
            return 0.5

        mapped_classes = self.CATEGORY_MAPPINGS.get(constraint_category, [])

        # Direct match = high confidence
        if dbpedia_class in mapped_classes:
            return 0.95

        # Partial match for music
        if constraint_category == 'music':
            music_keywords = ['music', 'band', 'song', 'album', 'musician']
            if any(keyword in dbpedia_class.lower() for keyword in music_keywords):
                return 0.85

        # No match = high confidence in negative
        return 0.9


def create_judge(provider: str = "dbpedia", **kwargs) -> CategoryJudge:
    """
    Factory function to create judge.

    Args:
        provider: Judge provider to use. Options:
                 - "openai": Basic OpenAI judge (uses constraint prompts directly)
                 - "dbpedia": DBpedia ontology judge (uses local LLM model)
                 - "openai-dbpedia": OpenAI judge with DBpedia taxonomy (recommended)
                 Default: "dbpedia"
        **kwargs: Additional arguments passed to the judge constructor

    Returns:
        CategoryJudge instance
    """
    provider_lower = provider.lower()

    if provider_lower == "openai":
        return OpenAICategoryJudge(**kwargs)
    elif provider_lower == "dbpedia":
        return DBpediaCategoryJudge(**kwargs)
    elif provider_lower in ["openai-dbpedia", "dbpedia-openai"]:
        return DBpediaAwareOpenAIJudge(**kwargs)
    else:
        raise ValueError(
            f"Unknown provider: {provider}. "
            f"Supported: 'openai', 'dbpedia', 'openai-dbpedia'"
        )


async def test_judge():
    """Test function to verify the judge works."""
    import asyncio
    from dotenv import load_dotenv

    load_dotenv()

    if not os.getenv('OPENAI_API_KEY'):
        print("✗ OPENAI_API_KEY not set")
        return 1

    print("Testing OpenAI judge...")
    judge = create_judge("openai")

    # Test 1: Pizza should match food
    result = await judge.judge_category(
        page_title="Pizza",
        page_intro="Pizza is a dish of Italian origin consisting of a usually round, flat base of leavened wheat-based dough topped with tomatoes, cheese, and often various other ingredients, which is then baked at a high temperature.",
        constraint_prompt="Determine if this Wikipedia page is primarily about food, dishes, ingredients, beverages, or culinary topics."
    )
    print(f"\nTest 1 - Pizza (should match food):")
    print(f"  is_match={result.is_match}, confidence={result.confidence:.2f}")
    print(f"  reasoning: {result.reasoning}")
    assert result.is_match, "Pizza should match food category!"

    # Test 2: Computer science should NOT match food
    result = await judge.judge_category(
        page_title="Computer_science",
        page_intro="Computer science is the study of computation, information, and automation.",
        constraint_prompt="Determine if this Wikipedia page is primarily about food, dishes, ingredients, beverages, or culinary topics."
    )
    print(f"\nTest 2 - Computer science (should NOT match food):")
    print(f"  is_match={result.is_match}, confidence={result.confidence:.2f}")
    print(f"  reasoning: {result.reasoning}")
    assert not result.is_match, "Computer science should NOT match food category!"

    # Test 3: Bryndzové halušky should match food
    result = await judge.judge_category(
        page_title="Bryndzové halušky",
        page_intro="Bryndzové halušky is a Slovak national dish made of potato dumplings.",
        constraint_prompt="Determine if this Wikipedia page is primarily about food, dishes, ingredients, beverages, or culinary topics."
    )
    print(f"\nTest 3 - Bryndzové halušky (should match food):")
    print(f"  is_match={result.is_match}, confidence={result.confidence:.2f}")
    print(f"  reasoning: {result.reasoning}")
    assert result.is_match, "Bryndzové halušky should match food category!"

    print("\n✓ All tests passed!")
    return 0


if __name__ == "__main__":
    import sys
    import asyncio
    sys.exit(asyncio.run(test_judge()))
