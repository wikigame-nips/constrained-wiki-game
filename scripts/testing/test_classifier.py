#!/usr/bin/env python3
"""
Test DBpedia classifier to verify it's returning proper categories.
"""

from dbpedia_judge import create_judge

def test_classifier():
    """Test the classifier with a few example pages."""
    
    # Create judge
    print("Loading judge...")
    judge = create_judge(verbose=True)
    
    print(f"\nAvailable categories: {judge.get_categories()}\n")
    
    # Test pages with expected categories
    test_cases = [
        ("Albert Einstein", "Albert Einstein was a German-born theoretical physicist who is best known for developing the theory of relativity.", ["Agent"]),
        ("Pizza", "Pizza is an Italian dish consisting of a flat base of leavened wheat-based dough topped with tomato, cheese, and other ingredients.", ["Food"]),
        ("Eiffel Tower", "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.", ["ArchitecturalStructure"]),
        ("Python (programming language)", "Python is a high-level, general-purpose programming language.", ["Work"]),
        ("World War II", "World War II was a global conflict that lasted from 1939 to 1945.", ["Event"]),
    ]
    
    print("=" * 70)
    print("TESTING CLASSIFIER")
    print("=" * 70)
    
    for title, content, expected in test_cases:
        print(f"\n{'=' * 70}")
        print(f"Testing: {title}")
        print(f"Expected: {expected}")
        print(f"{'=' * 70}")
        
        categories = judge.classify(title, content)
        
        print(f"\n✓ Result: {categories}")
        
        # Check if at least one expected category is present
        found = any(cat in categories for cat in expected)
        if found:
            print(f"✓ PASS - Found expected category")
        else:
            print(f"✗ FAIL - Expected one of {expected}, got {categories}")
        
        print()
    
    print("=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    test_classifier()
