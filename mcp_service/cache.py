"""
Simple file-based caching for MCP tool responses.
Avoids redundant Yahoo Finance API calls.
"""

import json
import hashlib
import time
from pathlib import Path


class ResponseCache:
    """File-based cache with TTL support."""

    # TTL in seconds per tool type
    DEFAULT_TTL = {
        "get_price_history": 3600,       # 1 hour
        "get_fundamentals": 86400,       # 24 hours
        "get_news": 1800,                # 30 minutes
        "get_analyst_recommendations": 86400,  # 24 hours
        "get_income_statement": 86400,   # 24 hours
    }

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, tool_name: str, params: dict) -> str:
        """Generate a deterministic cache key."""
        param_str = json.dumps(params, sort_keys=True)
        hash_val = hashlib.md5(f"{tool_name}:{param_str}".encode()).hexdigest()[:12]
        return f"{tool_name}_{hash_val}"

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, tool_name: str, params: dict):
        """Get cached result if valid. Returns None on miss."""
        key = self._cache_key(tool_name, params)
        path = self._cache_path(key)

        if not path.exists():
            return None

        try:
            with open(path) as f:
                entry = json.load(f)

            ttl = self.DEFAULT_TTL.get(tool_name, 3600)
            if time.time() - entry["timestamp"] > ttl:
                path.unlink()
                return None

            return entry["data"]
        except (json.JSONDecodeError, KeyError):
            path.unlink(missing_ok=True)
            return None

    def set(self, tool_name: str, params: dict, data: dict):
        """Store result in cache."""
        key = self._cache_key(tool_name, params)
        path = self._cache_path(key)

        entry = {
            "tool": tool_name,
            "params": params,
            "data": data,
            "timestamp": time.time(),
        }

        with open(path, "w") as f:
            json.dump(entry, f, indent=2, default=str)

    def clear(self):
        """Clear all cached entries."""
        for f in self.cache_dir.glob("*.json"):
            f.unlink()
