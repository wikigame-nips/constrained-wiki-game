#!/usr/bin/env python3
"""
Generate hard path-finding benchmark samples.

This script creates challenging Wikipedia navigation tasks by finding long paths
and adding LLM-generated constraints to make them harder.
"""

import sys
from pathlib import Path

# Run the benchmark generator
if __name__ == "__main__":
    from navigator.benchmark.generator import main
    sys.exit(main())
