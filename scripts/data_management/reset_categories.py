#!/usr/bin/env python3
"""
Reset/erase all category judgments from the SDOW database.

This script clears the category_judgments table which stores cached
LLM classifications of Wikipedia pages. This is useful when:
- Switching to a different classification model
- Updating the category mappings
- Starting fresh with a new benchmark generation approach

Note: This does NOT delete the constraints table, only the cached judgments.
"""

import sqlite3
import sys
from pathlib import Path


def reset_categories(db_path: str = "data/sdow.sqlite", confirm: bool = True):
    """
    Reset all category judgments in the database.
    
    Args:
        db_path: Path to the SDOW database
        confirm: If True, ask for confirmation before deleting
    """
    db_file = Path(db_path)
    
    if not db_file.exists():
        print(f"❌ Database not found: {db_path}")
        return 1
    
    # Connect to database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Get current count
    cursor.execute("SELECT COUNT(*) FROM category_judgments")
    count = cursor.fetchone()[0]
    
    if count == 0:
        print("✓ No category judgments found. Database is already clean.")
        conn.close()
        return 0
    
    print(f"📊 Found {count:,} category judgments in database")
    
    if confirm:
        response = input(f"\n⚠️  Delete all {count:,} category judgments? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("❌ Operation cancelled")
            conn.close()
            return 0
    
    # Delete all category judgments
    print("\n🗑️  Deleting category judgments...")
    cursor.execute("DELETE FROM category_judgments")
    deleted = cursor.rowcount
    
    # Commit changes
    conn.commit()
    
    # Verify deletion
    cursor.execute("SELECT COUNT(*) FROM category_judgments")
    remaining = cursor.fetchone()[0]
    
    conn.close()
    
    if remaining == 0:
        print(f"✓ Successfully deleted {deleted:,} category judgments")
        print("✓ Database cleaned successfully")
        return 0
    else:
        print(f"⚠️  Warning: {remaining} category judgments still remain")
        return 1


def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Reset/erase all category judgments from SDOW database"
    )
    parser.add_argument(
        "--database",
        type=str,
        default="data/sdow.sqlite",
        help="Path to SDOW database (default: data/sdow.sqlite)"
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip confirmation prompt"
    )
    parser.add_argument(
        "--show-stats",
        action="store_true",
        help="Show statistics without deleting"
    )
    
    args = parser.parse_args()
    
    if args.show_stats:
        # Just show stats
        if not Path(args.database).exists():
            print(f"❌ Database not found: {args.database}")
            return 1
        
        conn = sqlite3.connect(args.database)
        cursor = conn.cursor()
        
        # Get counts
        cursor.execute("SELECT COUNT(*) FROM category_judgments")
        judgments_count = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM constraints")
        constraints_count = cursor.fetchone()[0]
        
        # Get constraints
        cursor.execute("SELECT name FROM constraints WHERE is_active = 1")
        constraints = [row[0] for row in cursor.fetchall()]
        
        conn.close()
        
        print(f"\n📊 Database Statistics")
        print(f"{'=' * 50}")
        print(f"Database: {args.database}")
        print(f"Category judgments: {judgments_count:,}")
        print(f"Constraints defined: {constraints_count}")
        if constraints:
            print(f"\nActive constraints:")
            for constraint in constraints:
                print(f"  • {constraint}")
        
        return 0
    
    # Reset categories
    try:
        return reset_categories(
            db_path=args.database,
            confirm=not args.yes
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
