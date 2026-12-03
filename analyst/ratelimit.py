"""Sliding-window rate limiter (in memory).

`check(key)` records the call and returns 0.0 when it is allowed, otherwise the number of seconds
the caller must wait. Blocked calls are not recorded, so waiting the returned time always works.
`max_calls <= 0` disables the limiter.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Callable, Hashable


class SlidingWindowLimiter:
    def __init__(
        self,
        max_calls: int,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 2000,
    ) -> None:
        self.max_calls = max_calls
        self.window_s = window_s
        self._clock = clock
        self.max_keys = max_keys
        self._calls: dict[Hashable, deque[float]] = {}
        self.allowed = 0
        self.blocked = 0

    @property
    def enabled(self) -> bool:
        return self.max_calls > 0

    def check(self, key: Hashable) -> float:
        if not self.enabled:
            return 0.0
        now = self._clock()
        q = self._calls.setdefault(key, deque())
        while q and now - q[0] >= self.window_s:
            q.popleft()
        if len(q) >= self.max_calls:
            self.blocked += 1
            return max(q[0] + self.window_s - now, 0.001)
        q.append(now)
        self.allowed += 1
        if len(self._calls) > self.max_keys:
            self._evict(now)
        return 0.0

    def _evict(self, now: float) -> None:
        """Forget keys whose calls have all left the window (keeps memory bounded)."""
        for k in [k for k, q in self._calls.items() if not q or now - q[-1] >= self.window_s]:
            del self._calls[k]

    def stats(self) -> dict[str, float | int | bool]:
        return {"enabled": self.enabled, "max_calls": self.max_calls, "window_s": self.window_s,
                "allowed": self.allowed, "blocked": self.blocked, "tracked_keys": len(self._calls)}
