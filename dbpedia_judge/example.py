#!/usr/bin/env python3
"""
CLI for the DBpedia Judge classifier.

Usage:
    python -m dbpedia_judge.example classify "Eiffel Tower"
    python -m dbpedia_judge.example classify "Eiffel Tower" --model_name=gpt-oss:latest
    python -m dbpedia_judge.example batch "Albert Einstein" "Mount Everest" "Chess"
    python -m dbpedia_judge.example demo
    python -m dbpedia_judge.example demo --model_name=gpt-oss:latest
"""

import fire
from dbpedia_judge import DBpediaClassifier


class DBpediaCLI:
    """CLI for classifying Wikipedia pages using DBpedia ontology."""

    def __init__(
        self,
        model_name: str = "llama3.2",
        backend: str = "ollama",
        ollama_base_url: str = "http://localhost:11434/v1",
        temperature: float = 0.3,
    ):
        self._kwargs = dict(
            model_name=model_name,
            backend=backend,
            ollama_base_url=ollama_base_url,
            temperature=temperature,
        )
        self._classifier = None

    @property
    def classifier(self):
        if self._classifier is None:
            self._classifier = DBpediaClassifier(**self._kwargs)
        return self._classifier

    def classify(self, title: str, no_content: bool = False):
        """Classify a single Wikipedia page.

        Args:
            title: Wikipedia article title.
            no_content: If True, classify based on title only (skip Wikipedia fetch).
        """
        if no_content:
            prediction = self.classifier.classify_item(title, fetch_content=False)
        else:
            result = self.classifier.classify_page(title, verbose=False)
            prediction = result['predicted_class']
        print(f"{title} -> {prediction}")

    def batch(self, *titles: str, no_content: bool = False):
        """Classify multiple Wikipedia pages.

        Args:
            *titles: One or more Wikipedia article titles.
            no_content: If True, classify based on titles only.
        """
        items = [{"title": t} for t in titles]
        results = self.classifier.classify_batch(items, fetch_content=not no_content, verbose=True)

        print("\nResults:")
        for r in results:
            print(f"  {r['title']:40} -> {r['predicted_class']}")

    def demo(self):
        """Run the full demo with preset examples."""
        print("=" * 70)
        print("DBpedia Judge - Demo")
        print("=" * 70)

        examples = [
            "Python (programming language)",
            "Eiffel Tower",
            "Chess",
            "World War II",
            "The Beatles",
            "Albert Einstein",
            "Mount Everest",
        ]

        items = [{"title": t} for t in examples]
        results = self.classifier.classify_batch(items, verbose=True)

        print("\nResults:")
        for r in results:
            print(f"  {r['title']:40} -> {r['predicted_class']}")

        print("=" * 70)


if __name__ == "__main__":
    fire.Fire(DBpediaCLI)
