# Wikipedia Navigation Benchmark

Generate and evaluate LLM models on challenging Wikipedia navigation tasks with constraints.

## Quick Start

### Prerequisites

```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment variables (create .env file)
OPENROUTER_API_KEY=your_openrouter_key  # For LLM evaluation
```

### Generate Benchmarks

```bash
# Generate 10 benchmark samples
python generate_benchmarks.py --num-samples 10 --logs

# Options:
# --judge openai-dbpedia (default - fast & accurate using OpenAI + DBpedia taxonomy)
# --min-indegree 10 (lower = harder benchmarks)
```

Benchmarks are stored in `data/tests.sqlite`

### Evaluate LLMs

```bash
# Evaluate with default model (gpt-4o-mini)
python evaluate.py

# Evaluate specific model on benchmark indices 0-10, last index excluded
python evaluate.py --model anthropic/claude-3-5-haiku --start-index 0 --end-index 2

# Available models via OpenRouter (see https://openrouter.ai/models):
# - openai/gpt-4o-mini
# - anthropic/claude-3-5-haiku
# - meta-llama/llama-3.1-8b-instruct
# - google/gemini-2.0-flash-exp
```

Results are stored in `data/agent_results.sqlite`

## Docker Usage

### Generate Benchmarks

```bash
docker build -f docker/Dockerfile.benchmark -t wiki-benchmark .
docker run -v $(pwd)/data:/app/data \
           -e OPENAI_API_KEY=$OPENAI_API_KEY \
           wiki-benchmark --num-samples 10
```

### Evaluate LLMs

```bash
docker build -f docker/Dockerfile.evaluate -t wiki-evaluate .
docker run -v $(pwd)/data:/app/data \
           -e OPENROUTER_API_KEY=$OPENROUTER_API_KEY \
           wiki-evaluate \
           --model openai/gpt-4o-mini \
           --start-index 0 --end-index 10
```

## How It Works

**Benchmark Generation:**
1. Sample random Wikipedia page pairs with 4+ hop paths
2. Randomly select 4-8 DBpedia constraint classes (38 ontology classes available)
3. Find optimal constrained path using BFS
4. Store benchmark with solution

**LLM Evaluation:**
1. Load benchmarks from database
2. Run LLM agent to navigate from start to target page
3. LLM sees up to 200 outgoing links per page (filtered from max 13,077)
4. Validate moves against Wikipedia graph
5. Check constraint violations using DBpedia classifier
6. Record results (success, steps, tokens, time)

**Agent Constraints:**
- Maximum 50 navigation steps
- Maximum 10 bad responses (invalid page choices)
- Visiting a repeated page causes immediate failure
- No automatic shortcuts or fallback mechanisms

## Environment Variables

```bash
OPENAI_API_KEY=sk-...        # Required for benchmark generation
OPENROUTER_API_KEY=sk-...    # Required for LLM evaluation  
HUGGING_FACE_TOKEN=hf_...    # Optional, for local DBpedia judge
```

## Tips

- Start with 10-20 benchmarks to test setup
- Use `openai-dbpedia` judge for fastest benchmark generation
- Adjust `--max-concurrent` if hitting rate limits
- Use index ranges to split large evaluation jobs across multiple runs
- Monitor costs at https://openrouter.ai/models

## License

MIT
