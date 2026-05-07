"""Database operations for Wikipedia navigation."""

from navigator.database.sdow import ExtendedSDOWDatabase
from navigator.database.fetcher import WikiContentFetcher

__all__ = [
    'ExtendedSDOWDatabase',
    'WikiContentFetcher',
]
