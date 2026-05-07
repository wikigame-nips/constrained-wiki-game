"""
Database for storing benchmark test samples.

Simplified schema:
- benchmark_endpoints: Start and end pages for each benchmark
- benchmark_constraints: Constraint categories to avoid
- solution_steps: Step-by-step solution paths
"""

import sqlite3
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime


class BenchmarkDatabase:
    """Database for benchmark test samples."""

    def __init__(self, db_path: str = "data/tests.sqlite"):
        """
        Initialize the benchmark database.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0  # Wait up to 30 seconds for locks
        )
        self.conn.row_factory = sqlite3.Row
        self._init_tables()

    def _init_tables(self):
        """Create tables if they don't exist."""
        cursor = self.conn.cursor()

        # Benchmark endpoints table - stores start and target pages
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS benchmark_endpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                benchmark_id TEXT UNIQUE NOT NULL,
                start_page TEXT NOT NULL,
                target_page TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
        """)

        # Benchmark constraints table - many-to-many relationship
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS benchmark_constraints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                benchmark_id TEXT NOT NULL,
                constraint_name TEXT NOT NULL,
                FOREIGN KEY (benchmark_id) REFERENCES benchmark_endpoints(benchmark_id),
                UNIQUE(benchmark_id, constraint_name)
            )
        """)

        # Solution steps table - individual hops in the optimal path
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS solution_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                benchmark_id TEXT NOT NULL,
                step_number INTEGER NOT NULL,
                current_page TEXT NOT NULL,
                next_page TEXT NOT NULL,
                FOREIGN KEY (benchmark_id) REFERENCES benchmark_endpoints(benchmark_id),
                UNIQUE(benchmark_id, step_number)
            )
        """)

        # Indexes for faster queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_endpoints_id
            ON benchmark_endpoints(benchmark_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_constraints_benchmark
            ON benchmark_constraints(benchmark_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_solution_steps_benchmark
            ON solution_steps(benchmark_id, step_number)
        """)

        self.conn.commit()

    def insert_benchmark(
        self,
        benchmark_id: str,
        start_page: str,
        target_page: str,
    ) -> int:
        """
        Insert a benchmark sample.

        Args:
            benchmark_id: Unique identifier for this benchmark
            start_page: Starting Wikipedia page title
            target_page: Target Wikipedia page title

        Returns:
            Row ID of inserted benchmark
        """
        cursor = self.conn.cursor()

        cursor.execute(
            """
            INSERT INTO benchmark_endpoints (
                benchmark_id, start_page, target_page, created_at
            ) VALUES (?, ?, ?, ?)
        """,
            (
                benchmark_id,
                start_page,
                target_page,
                int(datetime.now().timestamp()),
            ),
        )

        self.conn.commit()
        return cursor.lastrowid

    def insert_constraint(self, benchmark_id: str, constraint_name: str):
        """
        Add a constraint to a benchmark.

        Args:
            benchmark_id: Benchmark identifier
            constraint_name: Name of constraint category (e.g., 'food', 'sports')
        """
        cursor = self.conn.cursor()

        cursor.execute(
            """
            INSERT OR IGNORE INTO benchmark_constraints (
                benchmark_id, constraint_name
            ) VALUES (?, ?)
        """,
            (benchmark_id, constraint_name),
        )

        self.conn.commit()

    def insert_constraints(self, benchmark_id: str, constraints: List[str]):
        """
        Add multiple constraints to a benchmark.

        Args:
            benchmark_id: Benchmark identifier
            constraints: List of constraint category names
        """
        for constraint in constraints:
            self.insert_constraint(benchmark_id, constraint)

    def insert_solution(
        self,
        benchmark_id: str,
        solution_path: List[str],
    ):
        """
        Insert the optimal solution path for a benchmark.

        Args:
            benchmark_id: Benchmark identifier
            solution_path: List of page titles forming the optimal path
        """
        cursor = self.conn.cursor()

        # Delete existing solution steps for this benchmark (in case of replacement)
        cursor.execute(
            "DELETE FROM solution_steps WHERE benchmark_id = ?",
            (benchmark_id,)
        )

        # Insert individual solution steps
        for step_number, i in enumerate(range(len(solution_path) - 1)):
            current_page = solution_path[i]
            next_page = solution_path[i + 1]
            cursor.execute(
                """
                INSERT INTO solution_steps (
                    benchmark_id, step_number, current_page, next_page
                ) VALUES (?, ?, ?, ?)
            """,
                (benchmark_id, step_number, current_page, next_page),
            )

        self.conn.commit()

    def get_benchmark(self, benchmark_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a benchmark by ID with all its data.

        Returns:
            Dictionary with benchmark data, constraints, and solution (if exists)
        """
        cursor = self.conn.cursor()

        # Get benchmark endpoints
        cursor.execute(
            "SELECT * FROM benchmark_endpoints WHERE benchmark_id = ?",
            (benchmark_id,)
        )
        row = cursor.fetchone()
        if not row:
            return None

        result = dict(row)

        # Get constraints
        cursor.execute(
            """
            SELECT constraint_name FROM benchmark_constraints
            WHERE benchmark_id = ?
            ORDER BY constraint_name
        """,
            (benchmark_id,),
        )
        result["constraints"] = [row["constraint_name"] for row in cursor.fetchall()]

        # Get solution path from solution_steps table
        cursor.execute(
            """
            SELECT current_page, next_page
            FROM solution_steps
            WHERE benchmark_id = ?
            ORDER BY step_number
        """,
            (benchmark_id,),
        )
        steps = cursor.fetchall()
        if steps:
            # Build path from steps
            solution_path = [steps[0]["current_page"]]
            for step in steps:
                solution_path.append(step["next_page"])
            result["solution_path"] = solution_path
        else:
            result["solution_path"] = None

        return result

    def get_all_benchmarks(self) -> List[Dict[str, Any]]:
        """
        Get all benchmarks.

        Returns:
            List of benchmark dictionaries
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT benchmark_id FROM benchmark_endpoints ORDER BY created_at DESC"
        )
        benchmark_ids = [row["benchmark_id"] for row in cursor.fetchall()]

        return [self.get_benchmark(bid) for bid in benchmark_ids]

    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics across all benchmarks."""
        cursor = self.conn.cursor()

        # Total benchmarks
        cursor.execute("SELECT COUNT(*) as total FROM benchmark_endpoints")
        total = cursor.fetchone()["total"]

        # With solutions
        cursor.execute(
            """
            SELECT COUNT(DISTINCT benchmark_id) as with_solution 
            FROM solution_steps
            """
        )
        with_solution = cursor.fetchone()["with_solution"]

        # Average solution length
        cursor.execute(
            """
            SELECT AVG(step_count) as avg_solution 
            FROM (
                SELECT benchmark_id, COUNT(*) as step_count 
                FROM solution_steps 
                GROUP BY benchmark_id
            )
            """
        )
        avg_solution = cursor.fetchone()["avg_solution"]

        # Constraint distribution
        cursor.execute("""
            SELECT constraint_name, COUNT(*) as count
            FROM benchmark_constraints
            GROUP BY constraint_name
            ORDER BY count DESC
        """)
        constraint_distribution = [dict(row) for row in cursor.fetchall()]

        return {
            "total_benchmarks": total,
            "with_solutions": with_solution,
            "avg_solution_length": avg_solution,
            "constraint_distribution": constraint_distribution,
        }

    def export_to_json(self, output_path: Path):
        """
        Export all benchmarks to JSON file.

        Args:
            output_path: Path to output JSON file
        """
        benchmarks = self.get_all_benchmarks()

        data = {
            "metadata": {
                "exported_at": datetime.now().isoformat(),
                "total_samples": len(benchmarks),
            },
            "samples": benchmarks,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

    def close(self):
        """Close the database connection."""
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
