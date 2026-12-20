"""Unique hierarchical object ID allocator."""
from typing import Dict


class IdAllocator:
    """Allocates sequential, session-unique IDs per prefix (e.g. cube_0001, compound_object_0001)."""

    def __init__(self) -> None:
        self._counters: Dict[str, int] = {}

    def next(self, prefix: str) -> str:
        clean = str(prefix).strip().lower().replace(" ", "_") or "compound_object"
        count = self._counters.get(clean, 0) + 1
        self._counters[clean] = count
        return f"{clean}_{count:04d}"

    def peek(self, prefix: str) -> int:
        clean = str(prefix).strip().lower().replace(" ", "_") or "compound_object"
        return self._counters.get(clean, 0)

    def reset(self) -> None:
        self._counters.clear()
