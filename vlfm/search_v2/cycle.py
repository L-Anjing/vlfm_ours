"""Content-addressed, per-episode cycle detector.

The original VLFM AcyclicEnforcer uses identity equality (no __eq__) and a
class-level history set.  Keeping this separate lets the original mode remain
byte-for-byte unchanged while fixed-mode experiments use deterministic content
comparison and per-instance state.
"""
from typing import Any, Set

import numpy as np


def _freeze(value: Any):
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    return value


class ContentStateAction:
    __slots__ = ("position", "action", "other", "_key")

    def __init__(self, position: np.ndarray, action: Any, other: Any = None):
        self.position = np.asarray(position).copy() if isinstance(position, np.ndarray) else position
        self.action = np.asarray(action).copy() if isinstance(action, np.ndarray) else action
        self.other = other
        self._key = (_freeze(position), _freeze(action), _freeze(other))

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ContentStateAction) and self._key == other._key


class FixedAcyclicEnforcer:
    """Per-instance history with value-based state/action comparison."""

    def __init__(self) -> None:
        self.history: Set[ContentStateAction] = set()

    def reset(self) -> None:
        self.history = set()

    def check_cyclic(self, position: np.ndarray, action: Any, other: Any = None) -> bool:
        return ContentStateAction(position, action, other) in self.history

    def add_state_action(self, position: np.ndarray, action: Any, other: Any = None) -> None:
        self.history.add(ContentStateAction(position, action, other))
