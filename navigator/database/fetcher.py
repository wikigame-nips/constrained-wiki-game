#!/usr/bin/env python3
"""
Fetch Wikipedia page introductions via MediaWiki API.

This module handles fetching page introductions (first paragraph) from Wikipedia
with rate limiting and caching support.
"""

import requests
import time
from typing import Optional, Dict, List


class WikiContentFetcher:
    """Fetch Wikipedia content using MediaWiki API."""

    WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

    def __init__(
        self,
        rate_limit_delay: float = 0.5,
        user_agent: str = "WikiBFSNavigator/1.0 (Educational Research Project)",
        max_retries: int = 3,
        retry_delay: float = 2.0
    ):
        """
        Initialize fetcher with rate limiting.

        Args:
            rate_limit_delay: Delay in seconds between requests (default 1.0s = 1 req/s)
            user_agent: User agent string for Wikipedia API
            max_retries: Maximum number of retries on failure (default 3)
            retry_delay: Base delay for exponential backoff (default 2.0s)
        """
        self.rate_limit_delay = rate_limit_delay
        self.user_agent = user_agent
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': user_agent})
        self.last_request_time = 0

    def _rate_limit(self) -> None:
        """Apply rate limiting between requests."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self.last_request_time = time.time()

    def fetch_introduction(
        self,
        page_title: str,
        max_chars: int = 1000
    ) -> Optional[str]:
        """
        Fetch the introduction (first paragraph/section) of a Wikipedia page.

        Uses MediaWiki API with 'exintro' parameter to get introduction only.
        Includes retry logic with exponential backoff for rate limit handling.

        Args:
            page_title: Wikipedia page title (with underscores, e.g., "Python_(programming_language)")
            max_chars: Maximum characters to extract (default 1000)

        Returns:
            Introduction text or None if fetch fails after all retries
        """
        params = {
            'action': 'query',
            'format': 'json',
            'titles': page_title.replace('_', ' '),  # API prefers spaces
            'prop': 'extracts',
            'exintro': 1,  # Only intro section
            'explaintext': 1,  # Plain text, no HTML
            'exchars': max_chars,  # Limit character count
        }

        for attempt in range(self.max_retries):
            try:
                self._rate_limit()

                response = self.session.get(
                    self.WIKIPEDIA_API,
                    params=params,
                    timeout=10
                )
                response.raise_for_status()
                data = response.json()

                # Extract the page content
                pages = data.get('query', {}).get('pages', {})
                if not pages:
                    return None

                # Get the first (and should be only) page
                page_data = next(iter(pages.values()))

                # Check if page exists
                if 'missing' in page_data or 'invalid' in page_data:
                    return None

                # Get extract
                extract = page_data.get('extract', '').strip()
                return extract if extract else None

            except requests.RequestException as e:
                if attempt < self.max_retries - 1:
                    # Exponential backoff: 2s, 4s, 8s
                    delay = self.retry_delay * (2 ** attempt)
                    print(f"Warning: Failed to fetch '{page_title}' (attempt {attempt + 1}/{self.max_retries}), retrying in {delay}s...")
                    time.sleep(delay)
                else:
                    print(f"Error: Failed to fetch content for '{page_title}' after {self.max_retries} attempts: {e}")
                    return None

            except (KeyError, ValueError) as e:
                print(f"Error: Failed to parse response for '{page_title}': {e}")
                return None

        return None

    def batch_fetch_introductions(
        self,
        page_titles: List[str],
        max_chars: int = 1000
    ) -> Dict[str, Optional[str]]:
        """
        Fetch multiple introductions in a single API call.

        More efficient than individual requests. Wikipedia API supports up to 50 titles,
        but we use 20 to be conservative.

        Args:
            page_titles: List of Wikipedia page titles
            max_chars: Maximum characters per page

        Returns:
            Dictionary mapping page titles to their introductions
        """
        if not page_titles:
            return {}

        # Limit batch size
        batch_size = 20
        results = {}

        for i in range(0, len(page_titles), batch_size):
            batch = page_titles[i:i + batch_size]
            batch_results = self._fetch_batch(batch, max_chars)
            results.update(batch_results)

        return results

    def _fetch_batch(
        self,
        page_titles: List[str],
        max_chars: int
    ) -> Dict[str, Optional[str]]:
        """Fetch a single batch of pages."""
        self._rate_limit()

        # Join titles with pipe separator
        titles_param = '|'.join(title.replace('_', ' ') for title in page_titles)

        params = {
            'action': 'query',
            'format': 'json',
            'titles': titles_param,
            'prop': 'extracts',
            'exintro': 1,
            'explaintext': 1,
            'exchars': max_chars,
        }

        results = {title: None for title in page_titles}

        try:
            response = self.session.get(
                self.WIKIPEDIA_API,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            data = response.json()

            pages = data.get('query', {}).get('pages', {})

            for page_data in pages.values():
                # Get the original title from response
                original_title = page_data.get('title', '')

                # Convert back to underscore format for matching
                title_key = original_title.replace(' ', '_')

                # Find matching title in our request list
                matching_title = None
                for req_title in page_titles:
                    if req_title.replace('_', ' ').lower() == original_title.lower():
                        matching_title = req_title
                        break

                if matching_title and 'missing' not in page_data and 'invalid' not in page_data:
                    extract = page_data.get('extract', '').strip()
                    results[matching_title] = extract if extract else None

        except requests.RequestException as e:
            print(f"Warning: Batch fetch failed: {e}")
        except (KeyError, ValueError) as e:
            print(f"Warning: Failed to parse batch response: {e}")

        return results


def test_fetcher():
    """Simple test function to verify the fetcher works."""
    fetcher = WikiContentFetcher()

    # Test single fetch
    print("Testing single fetch...")
    intro = fetcher.fetch_introduction("Python_(programming_language)")
    if intro:
        print(f"✓ Fetched introduction ({len(intro)} chars)")
        print(f"Preview: {intro[:200]}...")
    else:
        print("✗ Failed to fetch introduction")

    # Test batch fetch
    print("\nTesting batch fetch...")
    titles = [
        "Python_(programming_language)",
        "Computer_science",
        "Mathematics"
    ]
    results = fetcher.batch_fetch_introductions(titles)
    print(f"✓ Fetched {len([v for v in results.values() if v])} out of {len(titles)} pages")


if __name__ == "__main__":
    test_fetcher()
