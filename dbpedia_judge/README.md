# DBpedia Judge

A Python module for classifying Wikipedia pages into DBpedia ontology categories using LLM-based classification.

## Overview

This module uses a language model (Llama-3.2-3B-Instruct by default) to classify Wikipedia articles into the DBpedia ontology hierarchy. It supports both Level 2 (broader) and Level 3 (more specific) classifications.

## Installation

Install the required dependencies:

```bash
pip install transformers wikipedia-api torch
```

If using with HuggingFace models that require authentication:

```bash
pip install huggingface-hub
huggingface-cli login
```

## Usage

### Basic Classification

```python
from dbpedia_judge import DBpediaClassifier

# Initialize the classifier
classifier = DBpediaClassifier()

# Classify a single page
result = classifier.classify_page("Python (programming language)")
print(result)
# Output: {'title': 'Python (programming language)', 'content': '...', 'predicted_class': 'Software'}
```

### Classify Without Fetching Content

```python
# Classify using only the title
prediction = classifier.classify_item("Eiffel Tower", fetch_content=False)
print(prediction)  # Output: "Tower"
```

### Classify With Custom Content

```python
# Provide your own content
prediction = classifier.classify_item(
    title="Chess",
    content="Chess is a board game played between two players.",
    fetch_content=False
)
print(prediction)  # Output: "Game"
```

### Batch Classification

```python
# Classify multiple items
items = [
    {'title': 'Python (programming language)'},
    {'title': 'World War II'},
    {'title': 'The Beatles'},
    {'title': 'Chess'},
]

results = classifier.classify_batch(items)

for result in results:
    print(f"{result['title']} -> {result['predicted_class']}")
```

### Custom Model Configuration

```python
# Use a different model or parameters
classifier = DBpediaClassifier(
    model_name="meta-llama/Llama-3.2-3B-Instruct",
    max_new_tokens=50,
    temperature=0.3,
    top_p=0.9,
    user_agent="MyApp/1.0"
)
```

## DBpedia Ontology Classes

The classifier uses a hierarchical ontology with two levels:

### Level 2 Classes (Broader Categories)
Activity, Agent, Algorithm, AnatomicalStructure, ArchitecturalStructure, Award, Biomolecule, ChemicalSubstance, Device, Disease, EthnicGroup, Event, Food, Language, MeanOfTransportation, Place, Species, TimePeriod, TopicalConcept, UnitOfWork, Work

### Level 3 Classes (More Specific)
The classifier prefers Level 3 classifications when applicable. For example:
- **Person** (under Agent)
- **Tower** (under ArchitecturalStructure)
- **Software** (under Work)
- **Game** (under Activity)
- **SocietalEvent** (under Event)

See [constants.py](constants.py) for the complete hierarchy.

## API Reference

### `DBpediaClassifier`

Main classifier class.

#### Constructor Parameters:
- `model_name` (str): HuggingFace model name (default: "meta-llama/Llama-3.2-3B-Instruct")
- `max_new_tokens` (int): Maximum tokens to generate (default: 50)
- `temperature` (float): Sampling temperature (default: 0.3)
- `top_p` (float): Nucleus sampling parameter (default: 0.9)
- `user_agent` (str): User agent for Wikipedia API (default: "DBpediaClassifier/1.0")

#### Methods:

##### `classify_page(title: str, verbose: bool = True) -> Dict[str, str]`
Classify a single Wikipedia page.

**Returns:** Dict with keys: `title`, `content`, `predicted_class`

##### `classify_item(title: str, content: Optional[str] = None, fetch_content: bool = True) -> str`
Classify an item with optional content.

**Returns:** Predicted class name as string

##### `classify_batch(items: list[Dict], fetch_content: bool = True, verbose: bool = True) -> list[Dict]`
Classify multiple items in batch.

**Returns:** List of dicts with original data plus `predicted_class` and `wikipedia_content`

##### `fetch_wikipedia_content(title: str, max_length: int = 500) -> str`
Fetch Wikipedia content for an article.

**Returns:** Article summary (truncated) or empty string

## Examples

### Example 1: Research Dataset Classification

```python
import pandas as pd
from dbpedia_judge import DBpediaClassifier

# Load your dataset
df = pd.read_csv("wikipedia_articles.csv")

# Initialize classifier
classifier = DBpediaClassifier()

# Convert to list of dicts
items = df[['title']].to_dict('records')

# Classify
results = classifier.classify_batch(items, verbose=True)

# Convert back to DataFrame
results_df = pd.DataFrame(results)

# Analyze
print(results_df['predicted_class'].value_counts())
```

### Example 2: Custom Content Classification

```python
from dbpedia_judge import DBpediaClassifier

classifier = DBpediaClassifier()

# Classify with custom content (e.g., from your own database)
articles = [
    {
        'title': 'Albert Einstein',
        'content': 'Albert Einstein was a theoretical physicist...'
    },
    {
        'title': 'Mount Everest',
        'content': 'Mount Everest is Earth\'s highest mountain...'
    }
]

results = classifier.classify_batch(articles, fetch_content=False)

for r in results:
    print(f"{r['title']}: {r['predicted_class']}")
```

## Requirements

- Python 3.8+
- transformers
- wikipedia-api
- torch
- huggingface-hub (for authentication)

## Notes

- First time usage will download the model (~6GB for Llama-3.2-3B)
- Some models may require HuggingFace authentication
- Wikipedia API requests are rate-limited; be respectful when making many requests
- GPU recommended for faster inference

## License

This module is based on the classification approach from the reasoning-benchmark-iclr-2026 project.
