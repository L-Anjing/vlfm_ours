"""Active RGB Multi-Target NBV & Search-Verify public API."""
import os
from typing import Any, Optional, Tuple

from vlfm.nbv.modes import ExplorationMode, PUBLIC_EXPLORATION_MODES
from vlfm.nbv.multitarget import MultiTargetSearchWrapper
from vlfm.nbv.refbelief_lite import (
    RefBeliefLiteConfig,
    RefBeliefLitePlanner,
    SensorFOVParams,
)
from vlfm.nbv.search_verify_nbv import (
    GoalLifecycleConfig,
    SEARCH_VERIFY_MODES,
    SearchVerifyConfig,
    SearchVerifyNBVPlanner,
    VerificationManager,
)


def create_exploration_planner(
    map_size: int = 1000,
    ppm: float = 20.0,
) -> Tuple[Optional[Any], str]:
    """Factory returning ``(planner_or_none, mode_name)`` from ``VLFM_EXPLORATION_MODE``.

    Default ``"vlfm"`` returns ``(None, "vlfm")`` so Original VLFM is untouched.
    """
    mode = os.environ.get("VLFM_EXPLORATION_MODE", ExplorationMode.VLFM.value).strip().lower()
    if mode in ("", ExplorationMode.VLFM.value):
        return None, ExplorationMode.VLFM.value
    if mode == ExplorationMode.GEO_NBV.value:
        cfg = RefBeliefLiteConfig.from_env()
        return RefBeliefLitePlanner(cfg, map_size=map_size, ppm=ppm), mode
    if mode in SEARCH_VERIFY_MODES:
        cfg = SearchVerifyConfig.from_env()
        return SearchVerifyNBVPlanner(cfg, map_size=map_size, ppm=ppm), mode
    raise ValueError(
        f"Unsupported VLFM_EXPLORATION_MODE='{mode}'. Expected one of: {', '.join(PUBLIC_EXPLORATION_MODES)}"
    )


__all__ = [
    "ExplorationMode",
    "PUBLIC_EXPLORATION_MODES",
    "GoalLifecycleConfig",
    "MultiTargetSearchWrapper",
    "RefBeliefLiteConfig",
    "RefBeliefLitePlanner",
    "SearchVerifyConfig",
    "SearchVerifyNBVPlanner",
    "SensorFOVParams",
    "VerificationManager",
    "create_exploration_planner",
]
