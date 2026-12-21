"""Temporal smoothing: a threat only counts when it persists.

A single noisy frame should not raise an alarm. ``HitWindow`` keeps the last
``window`` boolean observations and reports True when at least ``min_hits`` of
them were positive.
"""
from collections import deque


class HitWindow:
    def __init__(self, window: int = 5, min_hits: int = 3):
        if window < 1:
            raise ValueError("window must be >= 1")
        if not 1 <= min_hits <= window:
            raise ValueError("min_hits must be between 1 and window")
        self.window = window
        self.min_hits = min_hits
        self._hits = deque(maxlen=window)

    def update(self, hit: bool) -> bool:
        self._hits.append(bool(hit))
        return self.active

    @property
    def active(self) -> bool:
        return sum(self._hits) >= self.min_hits

    def reset(self) -> None:
        self._hits.clear()
