#!/usr/bin/env python3
"""
Initialize the SDOW database schema with extension tables.

Creates the following tables if they don't exist:
- page_content: Cached Wikipedia page introductions
- constraints: Constraint definitions
- category_judgments: Cached LLM category classifications
"""

import sys
from pathlib import Path
from navigator.database.sdow import ExtendedSDOWDatabase


def initialize_database(db_path: str = "data/sdow.sqlite"):
    """
    Initialize database schema with all extension tables.
    Drops and recreates empty tables to test schema initialization.
    
    Args:
        db_path: Path to SDOW database
    """
    db_file = Path(db_path)
    
    if not db_file.exists():
        print(f"❌ Database not found: {db_path}")
        print(f"   Please ensure the SDOW database exists at this path.")
        return 1
    
    print(f"📊 Initializing database schema: {db_path}")
    print()
    
    try:
        with ExtendedSDOWDatabase(db_path) as db:
            # Check and drop empty extension tables
            extension_tables = ['page_content', 'constraints', 'category_judgments']
            
            for table in extension_tables:
                # Check if table exists
                db.cursor.execute("""
                    SELECT name FROM sqlite_master 
                    WHERE type='table' AND name=?
                """, (table,))
                exists = db.cursor.fetchone()
                
                if exists:
                    # Check if table is empty
                    db.cursor.execute(f"SELECT COUNT(*) FROM {table}")
                    count = db.cursor.fetchone()[0]
                    
                    if count == 0:
                        print(f"  🗑️  Dropping empty table: {table}")
                        db.cursor.execute(f"DROP TABLE {table}")
                        # Also drop associated indexes
                        if table == 'page_content':
                            db.cursor.execute("DROP INDEX IF EXISTS idx_page_content_fetched")
                        elif table == 'constraints':
                            db.cursor.execute("DROP INDEX IF EXISTS idx_constraints_active")
                        elif table == 'category_judgments':
                            db.cursor.execute("DROP INDEX IF EXISTS idx_judgments_constraint")
                            db.cursor.execute("DROP INDEX IF EXISTS idx_judgments_match")
                    else:
                        print(f"  ℹ️  Keeping table {table} ({count:,} rows)")
            
            db.conn.commit()
            print()
            
            # Initialize extension tables (creates if not exist)
            print("  📝 Creating extension tables...")
            db.initialize_extensions()
            
            # Verify tables were created
            db.cursor.execute("""
                SELECT name FROM sqlite_master 
                WHERE type='table' 
                AND name IN ('page_content', 'constraints', 'category_judgments')
                ORDER BY name
            """)
            tables = [row[0] for row in db.cursor.fetchall()]
            
            print()
            print("✓ Schema initialized successfully")
            print()
            print("Extension tables:")
            for table in tables:
                db.cursor.execute(f"SELECT COUNT(*) FROM {table}")
                count = db.cursor.fetchone()[0]
                print(f"  ✓ {table}: {count:,} rows")
        
        print()
        print("✓ Database ready for use")
        return 0
        
    except Exception as e:
        print(f"❌ Error initializing database: {e}")
        import traceback
        traceback.print_exc()
        return 1


def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Initialize SDOW database with extension tables"
    )
    parser.add_argument(
        "--database",
        type=str,
        default="data/sdow.sqlite",
        help="Path to SDOW database (default: data/sdow.sqlite)"
    )
    
    args = parser.parse_args()
    return initialize_database(args.database)


if __name__ == "__main__":
    sys.exit(main())
