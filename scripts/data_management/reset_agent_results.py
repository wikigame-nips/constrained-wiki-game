#!/usr/bin/env python3
"""
Reset the agent results database by deleting it.
This will remove all evaluation runs and start fresh.
"""

import sys
from pathlib import Path


def main():
    db_path = Path("data/agent_results.sqlite")
    
    if not db_path.exists():
        print(f"✓ Database doesn't exist: {db_path}")
        print("Nothing to reset.")
        return 0
    
    try:
        db_path.unlink()
        print(f"✓ Deleted agent results database: {db_path}")
        print("Database has been reset. Run evaluations to recreate it.")
        return 0
    except Exception as e:
        print(f"✗ Error deleting database: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
