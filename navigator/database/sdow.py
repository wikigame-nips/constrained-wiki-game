#!/usr/bin/env python3
"""
Database schema extensions for BFS navigation with LLM-based constraints.

This module extends the SDOW database with additional tables for:
- Caching Wikipedia page introductions
- Storing constraint definitions
- Caching LLM category judgments
"""

import sqlite3
import time
from pathlib import Path
from typing import Optional, List


class ExtendedSDOWDatabase:
    """Extended SDOW database operations including schema extensions."""

    def __init__(self, db_path: Path):
        """Initialize database connection."""
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path), timeout=60.0)  # 60 second timeout for locks
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.cursor = self.conn.cursor()
        # Optimize for read-heavy workloads
        self.cursor.execute("PRAGMA cache_size = -100000")  # 100MB cache
        self.cursor.execute("PRAGMA mmap_size = 1073741824")  # 1GB mmap

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.conn.close()

    def initialize_extensions(self) -> None:
        """Create extension tables if they don't exist."""
        # Page content cache table
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS page_content (
                page_id INTEGER PRIMARY KEY,
                introduction TEXT NOT NULL,
                fetched_at INTEGER NOT NULL,
                fetch_method TEXT,
                FOREIGN KEY (page_id) REFERENCES pages(id)
            )
        """)

        self.cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_page_content_fetched
            ON page_content(fetched_at)
        """)

        # Constraints table
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS constraints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                description TEXT NOT NULL,
                prompt_template TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                is_active INTEGER DEFAULT 1
            )
        """)

        self.cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_constraints_active
            ON constraints(is_active)
        """)

        # Category judgments cache table
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS category_judgments (
                page_id INTEGER NOT NULL,
                constraint_id INTEGER NOT NULL,
                is_match INTEGER NOT NULL,
                confidence REAL,
                reasoning TEXT,
                judged_at INTEGER NOT NULL,
                llm_model TEXT,
                PRIMARY KEY (page_id, constraint_id),
                FOREIGN KEY (page_id) REFERENCES pages(id),
                FOREIGN KEY (constraint_id) REFERENCES constraints(id)
            )
        """)

        self.cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_judgments_constraint
            ON category_judgments(constraint_id)
        """)

        self.cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_judgments_match
            ON category_judgments(is_match)
        """)

        self.conn.commit()

    # Page content operations
    def get_page_content(self, page_id: int) -> Optional[dict]:
        """Retrieve cached page content."""
        self.cursor.execute(
            "SELECT * FROM page_content WHERE page_id = ?",
            (page_id,)
        )
        row = self.cursor.fetchone()
        return dict(row) if row else None

    def cache_page_content(
        self,
        page_id: int,
        introduction: str,
        fetch_method: str = 'wikipedia_api'
    ) -> None:
        """Store page introduction in cache."""
        self.cursor.execute("""
            INSERT OR REPLACE INTO page_content
            (page_id, introduction, fetched_at, fetch_method)
            VALUES (?, ?, ?, ?)
        """, (page_id, introduction, int(time.time()), fetch_method))
        self.conn.commit()

    # Constraint operations
    def get_constraint(self, name: str) -> Optional[dict]:
        """Get constraint by name."""
        self.cursor.execute(
            "SELECT * FROM constraints WHERE name = ? AND is_active = 1",
            (name,)
        )
        row = self.cursor.fetchone()
        return dict(row) if row else None

    def get_constraint_by_id(self, constraint_id: int) -> Optional[dict]:
        """Get constraint by ID."""
        self.cursor.execute(
            "SELECT * FROM constraints WHERE id = ?",
            (constraint_id,)
        )
        row = self.cursor.fetchone()
        return dict(row) if row else None

    def list_active_constraints(self) -> List[dict]:
        """List all active constraints."""
        self.cursor.execute(
            "SELECT * FROM constraints WHERE is_active = 1 ORDER BY name"
        )
        return [dict(row) for row in self.cursor.fetchall()]

    def add_constraint(
        self,
        name: str,
        description: str,
        prompt_template: str
    ) -> int:
        """
        Add a new constraint definition.

        Returns the ID of the newly created constraint.
        """
        self.cursor.execute("""
            INSERT INTO constraints
            (name, description, prompt_template, created_at, is_active)
            VALUES (?, ?, ?, ?, 1)
        """, (name, description, prompt_template, int(time.time())))
        self.conn.commit()
        return self.cursor.lastrowid

    # Judgment cache operations
    def get_cached_judgment(
        self,
        page_id: int,
        constraint_id: int
    ) -> Optional[dict]:
        """Get cached category judgment."""
        self.cursor.execute("""
            SELECT * FROM category_judgments
            WHERE page_id = ? AND constraint_id = ?
        """, (page_id, constraint_id))
        row = self.cursor.fetchone()
        return dict(row) if row else None

    def cache_judgment(
        self,
        page_id: int,
        constraint_id: int,
        is_match: bool,
        llm_model: str,
        confidence: Optional[float] = None,
        reasoning: Optional[str] = None
    ) -> None:
        """Cache a category judgment."""
        self.cursor.execute("""
            INSERT OR REPLACE INTO category_judgments
            (page_id, constraint_id, is_match, confidence, reasoning, judged_at, llm_model)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            page_id,
            constraint_id,
            1 if is_match else 0,
            confidence,
            reasoning,
            int(time.time()),
            llm_model
        ))
        self.conn.commit()

    def clear_category_judgments(self) -> int:
        """
        Clear all cached category judgments from database.

        Returns:
            Number of judgments deleted
        """
        self.cursor.execute("SELECT COUNT(*) FROM category_judgments")
        count = self.cursor.fetchone()[0]

        self.cursor.execute("DELETE FROM category_judgments")
        self.conn.commit()

        return count

    def load_redirects(self) -> dict:
        """Load all redirects into an in-memory dict for fast resolution."""
        self.cursor.execute("SELECT source_id, target_id FROM redirects")
        redirects = {}
        for row in self.cursor.fetchall():
            redirects[row[0]] = row[1]
        return redirects

    # Existing SDOW database operations (for convenience)
    def find_page_by_title(self, title: str) -> Optional[dict]:
        """Find a page by its exact title."""
        self.cursor.execute(
            "SELECT * FROM pages WHERE title = ? LIMIT 1",
            (title,)
        )
        row = self.cursor.fetchone()
        return dict(row) if row else None

    def get_page_by_id(self, page_id: int) -> Optional[dict]:
        """Get a page by its ID."""
        self.cursor.execute(
            "SELECT * FROM pages WHERE id = ? LIMIT 1",
            (page_id,)
        )
        row = self.cursor.fetchone()
        return dict(row) if row else None

    def get_page_links(self, page_id: int) -> Optional[dict]:
        """Get outgoing and incoming links for a page."""
        self.cursor.execute(
            "SELECT * FROM links WHERE id = ?",
            (page_id,)
        )
        row = self.cursor.fetchone()
        if not row:
            return None

        result = dict(row)
        # Parse pipe-separated link lists
        result['outgoing_links_list'] = [
            int(x) for x in result['outgoing_links'].split('|') if x
        ] if result['outgoing_links'] else []
        result['incoming_links_list'] = [
            int(x) for x in result['incoming_links'].split('|') if x
        ] if result['incoming_links'] else []

        return result

    def resolve_redirect(self, page_id: int, max_depth: int = 10) -> int:
        """
        Resolve redirect to final target page.

        Follows redirect chain up to max_depth to avoid infinite loops.
        Returns the final target page ID, or original page_id if not a redirect.
        """
        visited = set()
        current_id = page_id

        for _ in range(max_depth):
            if current_id in visited:
                # Circular redirect, return current
                return current_id

            visited.add(current_id)

            self.cursor.execute(
                "SELECT target_id FROM redirects WHERE source_id = ?",
                (current_id,)
            )
            row = self.cursor.fetchone()

            if not row:
                # Not a redirect, return current
                return current_id

            current_id = row[0]

        # Max depth reached, return current
        return current_id
