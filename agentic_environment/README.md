# Agentic Environment for Wikipedia Navigation

This package provides an agentic environment for evaluating LLMs on Wikipedia navigation tasks with category constraints.

## Overview

The agentic environment allows you to test language models (LLMs) on their ability to navigate Wikipedia from a start page to a target page while avoiding certain categories (e.g., food, persons, places).

### How It Works

At each navigation step, the LLM receives:
- **Current page** title and introduction
- **Target page** goal
- **Available links** from the current page
- **Category constraints** to avoid
- **Navigation history** (past decisions and reasoning)

The LLM must output:
- **Next page** choice (must be one of the available links)
- **Reasoning** for the decision
- **Confidence** level (optional)

If the LLM reaches the target within 30 steps, it's a success. Otherwise, it's a failure.

## Architecture

```
agentic_environment/
├── models/
│   ├── vllm_client.py    # LLM client (OpenAI, Anthropic, vLLM)
│   └── schemas.py         # Pydantic schemas for I/O
├── agent.py               # Navigation agent logic
├── database.py            # Results storage (SQLite)
└── runner.py              # Async benchmark runner
```

### Components

1. **VLLMClient**: Unified client supporting:
   - OpenAI API (GPT-4o-mini, etc.)
   - Anthropic API (Claude 3.5 Haiku, etc.)
   - vLLM server (self-hosted models)

2. **WikiNavigationAgent**: Agent that:
   - Manages navigation loop
   - Builds context for LLM at each step
   - Validates LLM decisions
   - Tracks path and reasoning

3. **AgentDatabase**: SQLite database storing:
   - **agent_runs**: Complete benchmark runs (success/failure, path, metadata)
   - **agent_steps**: Individual navigation steps (page choices, reasoning)

4. **Runner**: Async execution for:
   - Single benchmark runs
   - Parallel execution of multiple benchmarks
   - Progress tracking and statistics

## Usage

### Command Line

```bash
# Run with OpenAI (default)
python evaluate_agent.py outputs/benchmark_test.json

# Specify model
python evaluate_agent.py outputs/benchmark_test.json --model gpt-4o

# Run with Anthropic
python evaluate_agent.py outputs/benchmark_test.json --provider anthropic

# Run with vLLM server
python evaluate_agent.py outputs/benchmark_test.json \
  --provider vllm \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --base-url http://localhost:8000/v1

# Parallel execution (10 concurrent runs)
python evaluate_agent.py outputs/benchmark_test.json --max-concurrent 10

# Verbose output (see each step)
python evaluate_agent.py outputs/benchmark_test.json --verbose
```

### Python API

```python
import asyncio
from agentic_environment import run_benchmark, run_benchmarks_parallel
from agentic_environment.runner import load_benchmarks_from_json

# Load benchmarks
benchmarks = load_benchmarks_from_json("outputs/benchmark_test.json")

# Run single benchmark
async def run_single():
    result = await run_benchmark(
        benchmark=benchmarks[0],
        provider="openai",
        model="gpt-4o-mini",
        verbose=True
    )

    print(f"Success: {result.success}")
    print(f"Steps: {result.steps_taken}")
    print(f"Path: {' → '.join(result.path)}")

asyncio.run(run_single())

# Run multiple benchmarks in parallel
async def run_multiple():
    results = await run_benchmarks_parallel(
        benchmarks=benchmarks,
        provider="openai",
        max_concurrent=5,
        verbose=False
    )

    success_rate = sum(r.success for r in results) / len(results)
    print(f"Success rate: {success_rate * 100:.1f}%")

asyncio.run(run_multiple())
```

## Database Schema

### agent_runs

Stores complete benchmark runs:

```sql
CREATE TABLE agent_runs (
    id INTEGER PRIMARY KEY,
    run_id TEXT UNIQUE,
    benchmark_id TEXT,
    model_name TEXT,
    provider TEXT,
    start_page TEXT,
    target_page TEXT,
    constraints TEXT,  -- JSON array
    success INTEGER,   -- 0 or 1
    steps_taken INTEGER,
    final_page TEXT,
    error_message TEXT,
    total_time_seconds REAL,
    total_tokens INTEGER,
    created_at INTEGER
)
```

### agent_steps

Stores individual navigation steps:

```sql
CREATE TABLE agent_steps (
    id INTEGER PRIMARY KEY,
    run_id TEXT,
    step_number INTEGER,
    current_page TEXT,
    next_page TEXT,
    reasoning TEXT,
    confidence REAL,
    available_links_count INTEGER,
    tokens_used INTEGER,
    step_time_seconds REAL,
    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id)
)
```

## Querying Results

```python
from agentic_environment.database import AgentDatabase

db = AgentDatabase("data/agent_results.sqlite")

# Get summary statistics
stats = db.get_summary_stats()
print(f"Total runs: {stats['total_runs']}")
print(f"Success rate: {stats['success_rate'] * 100:.1f}%")

# Get all runs for a specific model
runs = db.get_runs_by_model("gpt-4o-mini")
for run in runs:
    print(f"{run['start_page']} → {run['target_page']}: {run['success']}")

# Get detailed steps for a run
run = db.get_run("run_id_here")
steps = db.get_run_steps("run_id_here")
for step in steps:
    print(f"Step {step['step_number']}: {step['current_page']} → {step['next_page']}")
    print(f"  Reasoning: {step['reasoning']}")
```

## Setting up vLLM Server

To use vLLM with local models:

```bash
# Install vLLM
pip install vllm

# Start server
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --port 8000

# Use with evaluate_agent.py
python evaluate_agent.py benchmark.json \
  --provider vllm \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --base-url http://localhost:8000/v1
```

## Performance Tips

1. **Parallel Execution**: Use `--max-concurrent` to run multiple benchmarks in parallel
   - Recommended: 5-10 for API providers
   - Can go higher for local vLLM servers

2. **Model Selection**:
   - **Fast & Cheap**: GPT-4o-mini, Claude 3.5 Haiku
   - **High Quality**: GPT-4o, Claude 3.5 Sonnet
   - **Local**: Any vLLM-compatible model

3. **Caching**: Results are stored in SQLite, so you can:
   - Re-run analysis without re-running benchmarks
   - Compare different models on the same benchmarks
   - Debug individual runs

## Example Output

```
Loading benchmarks from outputs/benchmark_test.json...
Loaded 1 benchmarks

Using provider: openai
Model: gpt-4o-mini

Running 1 benchmarks with max 5 concurrent...
Benchmarks: 100%|██████████| 1/1 [00:23<00:00, 23.45s/it]

======================================================================
BENCHMARK SUMMARY
======================================================================
Total runs:           1
Successful:           1 (100.0%)
Failed:               0 (0.0%)

Average steps:        4.0
Avg steps (success):  4.0
Average time:         23.4s
Average tokens:       3245

Total time:           23.4s (0.4m)
Total tokens:         3,245
======================================================================
```

## Troubleshooting

### "Page not found in database"
- Ensure SDOW database is downloaded and path is correct
- Try exact page titles with underscores: `Python_(programming_language)`

### "LLM chose invalid page"
- Model didn't follow instructions to choose from available links
- Try a better model or adjust temperature
- Enable `--verbose` to see which links were available

### "Exceeded maximum steps"
- Benchmark is too hard for the model
- Try with fewer constraints
- Use a more capable model

### Rate limiting
- Reduce `--max-concurrent`
- Add delays between requests (modify `runner.py`)
- Use local vLLM server for unlimited throughput

## Future Improvements

- [ ] Bidirectional search hint to LLM
- [ ] Few-shot examples in prompt
- [ ] Chain-of-thought reasoning
- [ ] Beam search with multiple paths
- [ ] LLM-based constraint checking integration
- [ ] Real-time web interface
