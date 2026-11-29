"""Output Cache / Reuse Manager (presentation, Pattern 1): the same question in another format reuses the stored
claims instead of calling the AI again. See docs/output-cache.md and docs/iteration-log-cache.md."""
from modules.output_cache.manager import Code, Lookup, OutputCacheManager
from modules.output_cache.matcher import ALGORITHMS, DEFAULT_ALGORITHM, DEFAULT_THRESHOLD, compare_texts
from modules.output_cache.reuse import read_with_cache, research_with_cache

__all__ = ["ALGORITHMS", "Code", "DEFAULT_ALGORITHM", "DEFAULT_THRESHOLD", "Lookup", "OutputCacheManager",
           "compare_texts", "read_with_cache", "research_with_cache"]
