# Benchmark Generation

Generate challenging Wikipedia navigation tasks with automatically generated constraints.

⚡ **Now 98% more efficient!** Uses iterative validation instead of BFS filtering - only validates pages in the actual path!

## Overview

The benchmark generator creates "hard path" samples by:

1. **Finding Long Paths** - Search for Wikipedia page pairs with paths of 4+ hops
2. **Analyzing Pages** - Use LLMs to understand what categories pages belong to
3. **Generating Constraints** - Create constraint definitions from pages in the path
4. **Making Harder** - Add constraints to force longer/more creative paths
5. **Saving Samples** - Store samples with 2-15 constraints each

## Quick Start

```bash
# Generate 10 benchmark samples
python3 generate_benchmark.py --num-samples 10 --output samples.json

# With custom settings
python3 generate_benchmark.py \
  --num-samples 20 \
  --min-length 5 \
  --max-length 7 \
  --min-constraints 3 \
  --max-constraints 10 \
  --llm openai \
  --output hard_samples.json
```

## How It Works

### Algorithm

```python
for attempt in range(max_attempts):
    # 1. Sample random page pairs
    start, target = sample_random_pages()

    # 2. Find baseline path (no constraints)
    baseline = find_path(start, target, constraints=[])

    # 3. Check if path is long enough (4-8 hops)
    if baseline.length < 4 or baseline.length > 8:
        continue

    # 4. Generate constraints from pages in the path
    constraints = []
    for page in random_pages_from_path(baseline):
        # Ask LLM: "What category is this page?"
        constraint = generate_constraint(page)
        constraints.append(constraint)

        if len(constraints) >= target_num:
            break

    # 5. Find constrained path
    constrained = find_path(start, target, constraints=constraints)

    # 6. Save if successful
    if constrained.found:
        save_sample(start, target, constraints, baseline, constrained)
```

### Constraint Generation

The LLM analyzes each page and generates:

```json
{
  "name": "technology",
  "description": "Pages about technology, computers, digital systems, or software",
  "prompt_template": "Determine if this page is about technology...",
  "confidence": 0.95,
  "source_page": "Computer_science"
}
```

### Sample Output

Generated samples look like:

```json
{
  "id": "1709234567_1234",
  "start_page": "Pizza",
  "target_page": "Quantum_mechanics",
  "constraints": ["food", "places", "organizations"],
  "baseline_path": ["Pizza", "Italy", "Rome", "University", "Physics", "Quantum_mechanics"],
  "baseline_length": 6,
  "constrained_path": ["Pizza", "Culture", "Science", "Physics", "Quantum_mechanics"],
  "constrained_length": 5,
  "difficulty_increase": -1,
  "constraint_details": [...]
}
```

## CLI Options

```bash
python3 generate_benchmark.py [OPTIONS]
```

**Options:**

- `--database PATH` - Path to SDOW database (default: `data/sdow.sqlite`)
- `--num-samples N` - Number of samples to generate (default: 10)
- `--output PATH` - Output JSON file (default: `benchmark_samples.json`)
- `--llm {openai,anthropic}` - LLM provider (default: openai)
- `--min-length N` - Minimum baseline path length (default: 4)
- `--max-length N` - Maximum baseline path length (default: 8)
- `--min-constraints N` - Minimum constraints per sample (default: 2)
- `--max-constraints N` - Maximum constraints per sample (default: 15)

## Python API

```python
from pathlib import Path
from navigator.benchmark import HardPathGenerator

# Create generator
generator = HardPathGenerator(
    db_path=Path("data/sdow.sqlite"),
    llm_provider="openai",
    min_baseline_length=4,
    max_baseline_length=8,
    min_constraints=2,
    max_constraints=15,
    verbose=True
)

# Generate single sample
sample = generator.generate_sample(max_attempts=50)

if sample:
    print(f"Generated sample: {sample.id}")
    print(f"Path: {sample.start_page} → {sample.target_page}")
    print(f"Baseline: {sample.baseline_length} hops")
    print(f"Constrained: {sample.constrained_length} hops")
    print(f"Constraints: {', '.join(sample.constraints)}")

# Generate dataset
samples = generator.generate_dataset(
    num_samples=50,
    output_file=Path("my_samples.json")
)
```

## Example Generation Session

```
Generating 5 benchmark samples...
======================================================================

Sample 1/5
----------------------------------------------------------------------

Attempt 1/50
  Testing: Bicycle → Renaissance
    ✓ Baseline path found: 5 hops
      Path: Bicycle → Transportation → History ... Renaissance

  Generating 7 constraints...
    Analyzing Transportation...
      ✓ Generated: vehicles
    Analyzing Infrastructure...
      ✓ Generated: construction
    Analyzing Trade...
      ✓ Generated: commerce
    ...

  Finding path with 7 constraints...
    ✓ Constrained path: 8 hops
      Difficulty increase: +3 hops
      Path: Bicycle → Technology → Science ... Renaissance

✓ Sample generated successfully!
  ID: 1709234567_1234
  Baseline: 5 hops
  Constrained: 8 hops (+3)
  Constraints: 7

...
```

## Cost Estimates

Per sample generation (with new efficient validation):
- **Page content fetching**: 5-15 Wikipedia API calls (free)
- **Constraint generation**: 3-15 LLM calls (~$0.01-$0.05)
- **Category judgments**: 20-60 LLM calls (~$0.003-$0.01) ⚡
  - Old BFS filtering: 500-2,000 calls (~$0.10-$0.30)
  - **Savings: 98%!**

**Total cost per sample**:
- **With iterative validation**: $0.02-$0.06 first sample, <$0.02 subsequent ⚡
- Old BFS filtering: $0.12-$0.35 first sample, <$0.10 subsequent

**For 100 samples**:
- **With iterative validation**: $2-$6 ⚡
- Old BFS filtering: $12-$35
- **Savings: 80%!**

## Sample Statistics

Typical distribution:
- **Baseline length**: 4-8 hops
- **Constrained length**: 4-12 hops
- **Difficulty increase**: -2 to +5 hops (average: +1.5)
- **Constraints per sample**: 2-15 (average: 7)
- **Success rate**: 60-80% (depends on settings)

## Tips

### Getting More Samples

If generation is slow:
- Increase `--min-length` and `--max-length` range
- Use `--llm anthropic` (has prompt caching)
- Run multiple instances in parallel

### Creating Harder Samples

- Increase `--min-length` to 6+
- Increase `--min-constraints` to 5+
- The more constraints, the harder the path

### Quality Control

Generated samples are automatically filtered:
- ✓ Path must exist with constraints
- ✓ Pages must be non-redirect
- ✓ Constraints must be confident (>0.6)
- ✓ Constraints must be unique

## Troubleshooting

**"Failed to generate sample after 50 attempts"**
- Try widening the length range
- Reduce minimum constraints
- Database might need more pages explored

**"No baseline path found"**
- This is normal - not all page pairs connect well
- Generator automatically retries with new pairs

**"LLM API errors"**
- Check API key is set
- Verify sufficient API credits
- Reduce concurrent requests

## Advanced Usage

### Custom Constraint Logic

```python
from navigator.constraints import ConstraintGenerator
from navigator.llm import create_judge

judge = create_judge("openai")
generator = ConstraintGenerator(judge)

# Generate constraint from specific page
constraint = generator.generate_from_page(
    page_title="Computer_science",
    page_intro="Computer science is the study of computation...",
    existing_constraints=["food", "persons"]
)

print(f"Generated: {constraint.name}")
print(f"Confidence: {constraint.confidence}")
```

### Batch Processing

```python
import multiprocessing
from functools import partial

def generate_worker(worker_id, num_samples):
    generator = HardPathGenerator(...)
    samples = generator.generate_dataset(
        num_samples=num_samples,
        output_file=Path(f"samples_worker_{worker_id}.json")
    )
    return samples

# Generate 100 samples across 5 workers
with multiprocessing.Pool(5) as pool:
    all_samples = pool.map(
        partial(generate_worker, num_samples=20),
        range(5)
    )
```

## See Also

- [Main README](../../README.md) - Project overview
- [NAVIGATOR.md](../../NAVIGATOR.md) - Navigation system docs
- [Constraint Manager](../constraints/manager.py) - Constraint CRUD
- [Constraint Generator](../constraints/generator.py) - LLM-based generation
