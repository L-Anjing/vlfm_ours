"""Exploration NBV / RefBelief-Lite / Gated / Search-Verify modules (opt-in)."""
import os
from typing import Any, Optional, Tuple

from vlfm.nbv.refbelief_gated import GATED_MODES, GatedNBVConfig, GatedRefBeliefPlanner
from vlfm.nbv.refbelief_lite import (
    REF_BELIEF_MODES,
    RefBeliefLiteConfig,
    RefBeliefLitePlanner,
    SensorFOVParams,
)
from vlfm.nbv.search_verify_nbv import (
    SEARCH_VERIFY_MODES,
    SearchVerifyConfig,
    SearchVerifyNBVPlanner,
)
from vlfm.nbv.semantic_det_nbv import NBVConfig, SemanticDetNBVPlanner


def create_exploration_planner(
    map_size: int = 1000,
    ppm: float = 20.0,
) -> Tuple[Optional[Any], str]:
    """Factory returning ``(planner_or_none, mode_name)`` from VLFM_EXPLORATION_MODE.

    Default ``"vlfm"`` (G0) returns ``(None, "vlfm")`` so Original VLFM is untouched.
    """
    mode = os.environ.get("VLFM_EXPLORATION_MODE", "vlfm").strip().lower()
    if mode in ("", "vlfm"):
        return None, "vlfm"
    if mode in REF_BELIEF_MODES:
        cfg = RefBeliefLiteConfig.from_env()
        return RefBeliefLitePlanner(cfg, map_size=map_size, ppm=ppm), mode
    if mode in GATED_MODES:
        cfg = GatedNBVConfig.from_env()
        return GatedRefBeliefPlanner(cfg, map_size=map_size, ppm=ppm), mode
    if mode in SEARCH_VERIFY_MODES:
        cfg = SearchVerifyConfig.from_env()
        return SearchVerifyNBVPlanner(cfg, map_size=map_size, ppm=ppm), mode
    if mode in ("geom_nbv", "sem_det_nbv"):
        cfg = NBVConfig.from_env()
        return SemanticDetNBVPlanner(cfg, map_size=map_size, ppm=ppm), mode
    raise ValueError(
        f"Unsupported VLFM_EXPLORATION_MODE='{mode}'. Expected one of: "
        f"vlfm, {', '.join(REF_BELIEF_MODES)}, {', '.join(GATED_MODES)}, "
        f"{', '.join(SEARCH_VERIFY_MODES)}, geom_nbv, sem_det_nbv"
    )


__all__ = [
    "GATED_MODES",
    "GatedNBVConfig",
    "GatedRefBeliefPlanner",
    "NBVConfig",
    "REF_BELIEF_MODES",
    "RefBeliefLiteConfig",
    "RefBeliefLitePlanner",
    "SEARCH_VERIFY_MODES",
    "SearchVerifyConfig",
    "SearchVerifyNBVPlanner",
    "SemanticDetNBVPlanner",
    "SensorFOVParams",
    "create_exploration_planner",
]
