"""
Fix agent_steps and agent_results:
1. For any step where next_page == target_page of the benchmark,
   force constraint_valid = 1 and violated_constraints = NULL.
2. Recompute agent_results.pages_with_restrictions as the count of
   steps in that run where constraint_valid = 0.
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "agent_results.sqlite")
TESTS_DB_PATH = os.path.join(os.path.dirname(__file__), "data", "tests.sqlite")


def main():
    conn = sqlite3.connect(DB_PATH)
    tests_conn = sqlite3.connect(TESTS_DB_PATH)

    # Build a mapping: numeric id (as string) -> target_page
    # agent_results.benchmark_id stores the numeric id, not the text benchmark_id
    print("Loading benchmark target pages...")
    tc = tests_conn.cursor()
    tc.execute("SELECT id, target_page FROM benchmark_endpoints")
    target_map = {str(row[0]): row[1] for row in tc.fetchall()}
    tests_conn.close()
    print(f"  Loaded {len(target_map)} benchmarks.")

    cur = conn.cursor()

    # Baseline counts before any changes
    cur.execute("SELECT COUNT(*) FROM agent_steps WHERE constraint_valid = 0 OR violated_constraints IS NOT NULL")
    before_flagged_steps = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM agent_results WHERE pages_with_restrictions > 0")
    before_flagged_runs = cur.fetchone()[0]

    print("\n  Before fix:")
    print(f"    Flagged steps (constraint_valid=0 or has violated_constraints) : {before_flagged_steps}")
    print(f"    Runs with pages_with_restrictions > 0                          : {before_flagged_runs}")

    # Step 1: fix agent_steps
    print("\nStep 1: Fixing goal steps in agent_steps...")
    cur.execute("SELECT DISTINCT run_id, benchmark_id FROM agent_results")
    runs = cur.fetchall()

    fixed_steps = 0
    for run_id, benchmark_id in runs:
        target_page = target_map.get(benchmark_id)
        if not target_page:
            continue
        cur.execute("""
            UPDATE agent_steps
            SET constraint_valid = 1, violated_constraints = NULL
            WHERE run_id = ?
              AND next_page = ?
              AND (constraint_valid = 0 OR violated_constraints IS NOT NULL)
        """, (run_id, target_page))
        fixed_steps += cur.rowcount

    conn.commit()
    print(f"  Steps changed (goal steps cleared) : {fixed_steps}")

    # Step 2: recompute pages_with_restrictions in agent_results
    print("\nStep 2: Recomputing pages_with_restrictions in agent_results...")
    cur.execute("""
        UPDATE agent_results
        SET pages_with_restrictions = (
            SELECT COUNT(*)
            FROM agent_steps s
            WHERE s.run_id = agent_results.run_id
              AND s.constraint_valid = 0
        )
    """)
    conn.commit()

    cur.execute("SELECT COUNT(*) FROM agent_steps WHERE constraint_valid = 0 OR violated_constraints IS NOT NULL")
    after_flagged_steps = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM agent_results WHERE pages_with_restrictions > 0")
    after_flagged_runs = cur.fetchone()[0]

    print("\n  After fix:")
    print(f"    Flagged steps remaining  : {after_flagged_steps}  (cleared {before_flagged_steps - after_flagged_steps})")
    print(f"    Runs with violations     : {after_flagged_runs}  (cleared {before_flagged_runs - after_flagged_runs})")

    conn.close()
    print("\nDone.")


if __name__ == "__main__":
    main()