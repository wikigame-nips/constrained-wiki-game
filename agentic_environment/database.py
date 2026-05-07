"""
Database for storing agent evaluation results.

Tables:
- agent_results: Complete runs of benchmarks with detailed metrics
- agent_steps: Individual navigation steps within a run
"""

import sqlite3
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime


class AgentDatabase:
    """Database for agent evaluation results."""

    def __init__(self, db_path: str = "data/agent_results.sqlite"):
        """
        Initialize the agent results database.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_tables()

    def _init_tables(self):
        """Create tables if they don't exist."""
        cursor = self.conn.cursor()

        # Agent results table (renamed from agent_runs)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS agent_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT UNIQUE NOT NULL,
                benchmark_id TEXT NOT NULL,
                model TEXT NOT NULL,
                provider TEXT NOT NULL,
                total_steps INTEGER NOT NULL,
                reached_end INTEGER NOT NULL,  -- 1 if reached target page, 0 otherwise
                failure_reason TEXT,  -- too_many_steps, too_many_bad_responses, repeated_page, null if success
                pages_with_restrictions INTEGER DEFAULT 0,  -- count of constraint violations
                bad_responses INTEGER DEFAULT 0,  -- count of bad format or unavailable pages
                total_time_seconds REAL,
                total_tokens INTEGER,
                input_tokens INTEGER,
                output_tokens INTEGER,
                created_at INTEGER NOT NULL
            )
        """)

        # Agent steps table (updated schema)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS agent_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step_number INTEGER NOT NULL,
                current_page TEXT NOT NULL,
                next_page TEXT NOT NULL,
                reasoning TEXT NOT NULL,
                restriction_reasoning TEXT DEFAULT '',
                thinking TEXT,  -- thinking tokens from models that support it
                step_time_seconds REAL,
                FOREIGN KEY (run_id) REFERENCES agent_results(run_id),
                UNIQUE(run_id, step_number)
            )
        """)

        # Migration: add restriction_reasoning column if missing (for existing databases)
        try:
            cursor.execute("SELECT restriction_reasoning FROM agent_steps LIMIT 0")
        except sqlite3.OperationalError:
            cursor.execute("ALTER TABLE agent_steps ADD COLUMN restriction_reasoning TEXT DEFAULT ''")

        # Migration: add input_tokens and output_tokens columns if missing
        try:
            cursor.execute("SELECT input_tokens FROM agent_results LIMIT 0")
        except sqlite3.OperationalError:
            cursor.execute("ALTER TABLE agent_results ADD COLUMN input_tokens INTEGER")
            cursor.execute("ALTER TABLE agent_results ADD COLUMN output_tokens INTEGER")


        # Indexes for faster queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_results_benchmark
            ON agent_results(benchmark_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_results_model
            ON agent_results(model)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_results_reached_end
            ON agent_results(reached_end)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_steps_run
            ON agent_steps(run_id)
        """)

        self.conn.commit()

    def insert_run(
        self,
        run_id: str,
        benchmark_id: str,
        model: str,
        provider: str,
        total_steps: int,
        reached_end: bool,
        failure_reason: Optional[str] = None,
        pages_with_restrictions: int = 0,
        bad_responses: int = 0,
        total_time_seconds: Optional[float] = None,
        total_tokens: Optional[int] = None,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
    ) -> int:
        """
        Insert a completed agent run.

        Args:
            run_id: Unique run identifier
            benchmark_id: ID of the benchmark being run
            model: Model name (e.g., 'gpt-4o-mini')
            provider: Provider name (e.g., 'openai')
            total_steps: Total navigation steps taken
            reached_end: Whether the target page was reached
            failure_reason: Reason for failure (too_many_steps, too_many_bad_responses, repeated_page)
            pages_with_restrictions: Count of pages that violated constraints
            bad_responses: Count of bad format or unavailable page responses
            total_time_seconds: Total time taken
            total_tokens: Total tokens used (input + output)
            input_tokens: Input/prompt tokens consumed
            output_tokens: Output/completion tokens consumed

        Returns:
            Row ID of inserted run
        """
        cursor = self.conn.cursor()

        cursor.execute(
            """
            INSERT INTO agent_results (
                run_id, benchmark_id, model, provider,
                total_steps, reached_end, failure_reason,
                pages_with_restrictions, bad_responses,
                total_time_seconds, total_tokens, input_tokens, output_tokens, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                run_id,
                benchmark_id,
                model,
                provider,
                total_steps,
                1 if reached_end else 0,
                failure_reason,
                pages_with_restrictions,
                bad_responses,
                total_time_seconds,
                total_tokens,
                input_tokens,
                output_tokens,
                int(datetime.now().timestamp()),
            ),
        )

        self.conn.commit()
        return cursor.lastrowid

    def insert_step(
        self,
        run_id: str,
        step_number: int,
        current_page: str,
        next_page: str,
        reasoning: str,
        restriction_reasoning: str = "",
        thinking: Optional[str] = None,
        step_time_seconds: Optional[float] = None,
    ):
        """
        Insert a navigation step.

        Args:
            run_id: Unique run identifier
            step_number: Step number in the navigation sequence
            current_page: Current page title
            next_page: Next page title chosen by the agent
            reasoning: Agent's reasoning for this choice
            restriction_reasoning: Agent's explanation of constraint compliance
            thinking: Thinking tokens from models that support it (optional)
            step_time_seconds: Time taken for this step
        """
        cursor = self.conn.cursor()

        cursor.execute(
            """
            INSERT INTO agent_steps (
                run_id, step_number, current_page, next_page,
                reasoning, restriction_reasoning, thinking, step_time_seconds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                run_id,
                step_number,
                current_page,
                next_page,
                reasoning,
                restriction_reasoning,
                thinking,
                step_time_seconds,
            ),
        )

        self.conn.commit()

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific run by ID."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM agent_results WHERE run_id = ?", (run_id,))
        row = cursor.fetchone()

        if row:
            result = dict(row)
            return result
        return None

    def get_run_steps(self, run_id: str) -> List[Dict[str, Any]]:
        """Get all steps for a specific run."""
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT * FROM agent_steps
            WHERE run_id = ?
            ORDER BY step_number
        """,
            (run_id,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_runs_by_benchmark(self, benchmark_id: str) -> List[Dict[str, Any]]:
        """Get all runs for a specific benchmark."""
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT * FROM agent_results
            WHERE benchmark_id = ?
            ORDER BY created_at DESC
        """,
            (benchmark_id,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_runs_by_model(self, model: str) -> List[Dict[str, Any]]:
        """Get all runs for a specific model."""
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT * FROM agent_results
            WHERE model = ?
            ORDER BY created_at DESC
        """,
            (model,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics across all runs."""
        cursor = self.conn.cursor()

        # Total runs
        cursor.execute("SELECT COUNT(*) as total FROM agent_results")
        total = cursor.fetchone()["total"]

        # Success rate (reached_end)
        cursor.execute(
            "SELECT COUNT(*) as reached_end FROM agent_results WHERE reached_end = 1"
        )
        reached_end = cursor.fetchone()["reached_end"]

        # Average steps
        cursor.execute("SELECT AVG(total_steps) as avg_steps FROM agent_results")
        avg_steps = cursor.fetchone()["avg_steps"]

        # By model
        cursor.execute("""
            SELECT
                model,
                COUNT(*) as total_runs,
                SUM(reached_end) as runs_reached_end,
                AVG(total_steps) as avg_steps,
                AVG(total_time_seconds) as avg_time,
                AVG(pages_with_restrictions) as avg_violations,
                AVG(bad_responses) as avg_bad_responses
            FROM agent_results
            GROUP BY model
        """)
        by_model = [dict(row) for row in cursor.fetchall()]

        return {
            "total_runs": total,
            "runs_reached_end": reached_end,
            "success_rate": reached_end / total if total > 0 else 0,
            "avg_steps": avg_steps,
            "by_model": by_model,
        }

    def get_completed_benchmark_ids(self, model: str) -> set:
        """Get benchmark IDs that already have a result for the given model.

        Args:
            model: Model name to check (e.g., 'openai/gpt-4o-mini')

        Returns:
            Set of benchmark_id strings that have at least one run for this model
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT DISTINCT benchmark_id FROM agent_results WHERE model = ?",
            (model,),
        )
        return {row["benchmark_id"] for row in cursor.fetchall()}

    def update_verification(self, run_id: str, pages_with_restrictions: int):
        """Update verification results for a run.

        Args:
            run_id: Unique run identifier
            pages_with_restrictions: Count of pages that violated constraints
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "UPDATE agent_results SET pages_with_restrictions = ? WHERE run_id = ?",
            (pages_with_restrictions, run_id),
        )
        self.conn.commit()

    def get_unverified_runs(self) -> List[Dict[str, Any]]:
        """Get runs where pages_with_restrictions is 0 or NULL (not yet verified)."""
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT * FROM agent_results
            WHERE pages_with_restrictions = 0 OR pages_with_restrictions IS NULL
            ORDER BY created_at DESC
        """
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_run_path(self, run_id: str) -> List[str]:
        """Get the navigation path for a run as a list of page titles.

        Returns the start page followed by each next_page in step order.
        """
        steps = self.get_run_steps(run_id)
        if not steps:
            return []
        path = [steps[0]["current_page"]]
        for step in steps:
            path.append(step["next_page"])
        return path

    def close(self):
        """Close the database connection."""
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
