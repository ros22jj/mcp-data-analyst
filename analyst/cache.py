"""Small in-memory TTL + LRU cache.

Used in two places:
  * API: answer cache   (same first question on the same dataset -> no LLM call)
  * MCP server: query cache (same SQL on an unchanged database -> no DB work)

It lives behind a tiny interface (get / set / delete_matching / stats), so swapping in Redis later
means writing one class with the same four methods. In-memory is enough while the app runs as a
single process; a shared cache is only needed when several API instances must see the same entries.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Hashable


class TTLCache:
    """Entries expire after `ttl_s` seconds; the least recently used entry is dropped beyond `max_entries`.
    `max_entries <= 0` or `ttl_s <= 0` disables the cache (get always misses, set does nothing)."""

    def __init__(self, max_entries: int, ttl_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._clock = clock
        self._data: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0 and self.ttl_s > 0

    def get(self, key: Hashable) -> tuple[Any, float] | None:
        """(value, age in seconds) or None."""
        with self._lock:
            entry = self._data.get(key) if self.enabled else None
            if entry is not None:
                stored_at, value = entry
                age = self._clock() - stored_at
                if age <= self.ttl_s:
                    self._data.move_to_end(key)
                    self.hits += 1
                    return value, age
                del self._data[key]
            self.misses += 1
            return None

    def set(self, key: Hashable, value: Any) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._data[key] = (self._clock(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def delete_matching(self, predicate: Callable[[Hashable], bool]) -> int:
        with self._lock:
            doomed = [k for k in self._data if predicate(k)]
            for k in doomed:
                del self._data[k]
            return len(doomed)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "enabled": self.enabled, "entries": len(self._data), "max_entries": self.max_entries,
            "ttl_s": self.ttl_s, "hits": self.hits, "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
        }
