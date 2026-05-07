"""
DBpedia Judge - Wikipedia Page Classifier

A module for classifying Wikipedia pages into DBpedia ontology categories
using LLM-based classification.
"""

from .constants import CHOSEN_CATEGORIES

# Lazy import to avoid requiring all dependencies at import time
def __getattr__(name):
    if name == 'DBpediaClassifier':
        from .classifier import DBpediaClassifier
        return DBpediaClassifier
    elif name == 'create_judge':
        from .classifier import create_judge
        return create_judge
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

__all__ = ['DBpediaClassifier', 'create_judge', 'CHOSEN_CATEGORIES']
__version__ = '1.0.0'
