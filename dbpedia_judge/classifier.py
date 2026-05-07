"""
DBpedia Classifier Module

Main classification logic for categorizing Wikipedia pages using DBpedia ontology.
"""

import os
from typing import Optional, Dict, Any
import wikipediaapi
from dotenv import load_dotenv
from openai import OpenAI

from .constants import SYSTEM_PROMPT

# Load environment variables
load_dotenv()


class DBpediaClassifier:
    """
    A classifier for Wikipedia pages using the DBpedia ontology.

    Uses a language model to classify Wikipedia articles into DBpedia ontology categories.
    Supports both HuggingFace transformers pipeline and Ollama (via OpenAI-compatible API).
    """

    def __init__(
        self,
        model_name: str = "gpt-oss:latest",
        max_new_tokens: int = 500,
        temperature: float = 0.3,
        top_p: float = 0.9,
        user_agent: str = "DBpediaClassifier/1.0",
        backend: str = "ollama",
        ollama_base_url: str = "http://localhost:11434/v1",
        hf_token: Optional[str] = None
    ):
        """
        Initialize the DBpedia classifier.

        Args:
            model_name: Model name. For Ollama, use the Ollama model name (e.g. "llama3.2").
                        For HuggingFace, use the full model ID.
            max_new_tokens: Maximum tokens to generate in response
            temperature: Sampling temperature for generation
            top_p: Nucleus sampling parameter
            user_agent: User agent string for Wikipedia API
            backend: "ollama" to use Ollama's OpenAI-compatible API, or "huggingface" for transformers pipeline
            ollama_base_url: Base URL for Ollama's OpenAI-compatible endpoint
            hf_token: HuggingFace API token (only used with huggingface backend)
        """
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.user_agent = user_agent
        self.backend = backend

        if backend == "ollama":
            print(f"Connecting to Ollama at {ollama_base_url} with model: {model_name}...")
            self.client = OpenAI(
                base_url=ollama_base_url,
                api_key="ollama",
            )
            print("Ollama client ready!")
        elif backend == "huggingface":
            from transformers import pipeline

            self.hf_token = hf_token or os.getenv('HUGGING_FACE_TOKEN')
            if not self.hf_token:
                print("Warning: HUGGING_FACE_TOKEN not set. Some models may not be accessible.")

            print(f"Loading model: {model_name}...")
            self.pipe = pipeline(
                "text-generation",
                model=model_name,
                token=self.hf_token
            )
            print("Model loaded successfully!")
        else:
            raise ValueError(f"Unknown backend: {backend}. Use 'ollama' or 'huggingface'.")

        self.wiki = wikipediaapi.Wikipedia(user_agent, 'en')

    def fetch_wikipedia_content(self, title: str, max_length: int = 500) -> str:
        """
        Fetch Wikipedia content for a given article title.

        Args:
            title: Wikipedia article title
            max_length: Maximum length of content to return

        Returns:
            Article summary (truncated to max_length) or empty string if not found
        """
        try:
            page = self.wiki.page(title)

            if page.exists():
                # Get first paragraph of summary
                summary = page.summary.split('\n')[0]
                return summary[:max_length]
            else:
                return ""
        except Exception as e:
            print(f"Error fetching Wikipedia content for '{title}': {e}")
            return ""

    def classify_item(
        self,
        title: str,
        content: Optional[str] = None,
        fetch_content: bool = True
    ) -> str:
        """
        Classify a Wikipedia item using the DBpedia ontology.

        Args:
            title: Wikipedia article title
            content: Optional content snippet. If None and fetch_content=True,
                    will fetch from Wikipedia
            fetch_content: Whether to fetch content from Wikipedia if not provided

        Returns:
            The predicted DBpedia class name
        """
        # Fetch content if needed
        if content is None and fetch_content:
            content = self.fetch_wikipedia_content(title)

        # Prepare user message
        if content:
            user_message = f"Title: {title}\nContent: {content[:500]}"
        else:
            user_message = f"Title: {title}"

        # Prepare messages for the model
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ]

        # Generate classification
        if self.backend == "ollama":
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
            )
            choice = completion.choices[0]
            response = (choice.message.content or "").strip()

            # Fallback for reasoning models that put output in a 'reasoning' field
            if not response:
                reasoning = getattr(choice.message, 'reasoning', None)
                if reasoning:
                    # Try to extract class name from reasoning text
                    from .constants import LEVEL_2_CLASSES, LEVEL_3_CLASSES
                    all_classes = set(LEVEL_2_CLASSES)
                    for children in LEVEL_3_CLASSES.values():
                        all_classes.update(children)
                    for cls_name in all_classes:
                        if cls_name in reasoning:
                            response = cls_name
                            break
        else:
            result = self.pipe(
                messages,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                top_p=self.top_p
            )
            response = result[0]['generated_text'][-1]['content'].strip()

        # Get just the class name (first line, before any period)
        classification = response.split('\n')[0].split('.')[0].strip()

        return classification

    def classify_batch(
        self,
        items: list[Dict[str, str]],
        fetch_content: bool = True,
        verbose: bool = True
    ) -> list[Dict[str, Any]]:
        """
        Classify a batch of Wikipedia items.

        Args:
            items: List of dicts with 'title' and optionally 'content' keys
            fetch_content: Whether to fetch Wikipedia content if not provided
            verbose: Whether to print progress

        Returns:
            List of dicts with original data plus 'predicted_class' and 'wikipedia_content'
        """
        results = []

        if verbose:
            print(f"Classifying {len(items)} items...")

        for i, item in enumerate(items, 1):
            title = item['title']
            content = item.get('content')

            try:
                # Fetch content if needed
                if content is None and fetch_content:
                    content = self.fetch_wikipedia_content(title)

                # Classify
                prediction = self.classify_item(title, content, fetch_content=False)

                # Store results
                result = {
                    **item,
                    'wikipedia_content': content or "",
                    'predicted_class': prediction
                }
                results.append(result)

                if verbose and (i % 5 == 0 or i == len(items)):
                    print(f"Processed {i}/{len(items)} items")

            except Exception as e:
                print(f"Error processing '{title}': {e}")
                results.append({
                    **item,
                    'wikipedia_content': "",
                    'predicted_class': "Error"
                })

        return results

    def classify_page(self, title: str, verbose: bool = True) -> Dict[str, str]:
        """
        Classify a single Wikipedia page by title (convenience method).

        Args:
            title: Wikipedia article title
            verbose: Whether to print the result

        Returns:
            Dict with title, content, and predicted_class
        """
        content = self.fetch_wikipedia_content(title)
        prediction = self.classify_item(title, content, fetch_content=False)

        result = {
            'title': title,
            'content': content,
            'predicted_class': prediction
        }

        if verbose:
            print(f"{title} -> {prediction}")

        return result
