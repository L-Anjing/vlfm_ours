"""Branch-level Fresh Global Semantic Selection (pure, side-effect-free).

Decouples spatial observability (ExpectedArea + pure-geometry Local Re-obs +
unchanged held-goal lifecycle) from branch-level semantic priority:
  - Spatial model computes J_geo(f) = G_ExpectedArea(f) - lambda_cost * D(f)
    and governs local re-observation & held-anchor persistence untouched.
  - Semantics intervenes ONLY at Fresh Global Selection (commit_switch == True),
    using original VLFM's frontier semantic value:
        V_vlfm(f) = median_{q in B_0.5(f), V(q) > 0} V(q)
    to choose among valid global frontier candidates.

Supported modes:
  - "tiebreak"      : Pick max V_vlfm(f) within competitive set J_geo(f) >= J_best - delta.
  - "ranking"       : Directly rank valid (j_unc >= min_gain) frontiers by V_vlfm(f).
  - "bounded_bonus" : J_fresh(f) = J_geo(f) + beta * tanh((V_vlfm(f) - mean_V) / max(std_V, std_floor))
                      for supported frontiers (V_vlfm(f) > 0); unsupported frontiers get 0 bonus.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vlfm.utils.img_utils import pixel_value_within_radius

FRESH_SEMANTIC_MODES = ("", "tiebreak", "ranking", "bounded_bonus")


def query_vlfm_frontier_median(
    value_map: Any,
    frontier_xy: Sequence[float],
    radius_m: float = 0.5,
) -> float:
    """Query original VLFM's exact median positive semantic value within B_radius(f).

    Mirrors ``ValueMap.sort_waypoints`` coordinate mapping and ``pixel_value_within_radius``
    default ``reduction='median'`` (filtering out zero/unseen pixels, returning -1.0 if none).
    """
    if value_map is None or not hasattr(value_map, "_value_map"):
        return -1.0
    vmap = value_map._value_map
    if vmap is None or vmap.size == 0:
        return -1.0
    ppm = float(getattr(value_map, "pixels_per_meter", 20.0))
    origin = getattr(value_map, "_episode_pixel_origin", None)
    if origin is None:
        ox = oy = int(vmap.shape[0] // 2)
    else:
        ox, oy = int(origin[0]), int(origin[1])

    x, y = float(frontier_xy[0]), float(frontier_xy[1])
    px = int(-x * ppm) + ox
    py = int(-y * ppm) + oy
    row = int(vmap.shape[0] - px)
    col = int(py)
    if not (0 <= row < vmap.shape[0] and 0 <= col < vmap.shape[1]):
        return -1.0

    radius_px = max(1, int(radius_m * ppm))
    plane = vmap[..., 0] if vmap.ndim == 3 else vmap
    val = float(pixel_value_within_radius(plane, (row, col), radius_px, reduction="median"))
    return val if math.isfinite(val) else -1.0


def select_fresh_semantic_frontier(
    global_cands: Sequence[Tuple[Any, Optional[int]]],
    value_map: Any,
    mode: str,
    *,
    radius_m: float = 0.5,
    tiebreak_delta: float = 0.08,
    bonus_beta: float = 0.25,
    bonus_std_floor: float = 0.015,
    min_gain: float = 0.12,
    exclude_anchor_xy: Optional[np.ndarray] = None,
    exclude_radius_m: float = 0.85,
) -> Tuple[Tuple[Any, Optional[int]], Dict[str, Any]]:
    """Select one global frontier at Fresh Global Selection using branch-level VLFM semantics.

    ``global_cands`` must be pre-sorted by J_geo descending (first probe per unique frontier
    is kept as that frontier's geometric representative).
    """
    if mode not in ("tiebreak", "ranking", "bounded_bonus"):
        raise ValueError(f"Unsupported fresh_semantic_mode: {mode}")

    # Deduplicate to best geometric probe per unique frontier coordinate
    unique_frontiers: List[Tuple[Any, Optional[int]]] = []
    for cand, hid in global_cands:
        if getattr(cand, "kind", "") != "frontier":
            continue
        if any(float(np.linalg.norm(cand.goal_xy - u[0].goal_xy)) <= 1e-3 for u in unique_frontiers):
            continue
        unique_frontiers.append((cand, hid))

    if not unique_frontiers:
        return global_cands[0], {"mode": mode, "n_frontiers": 0, "flipped": False, "status": "no_frontiers"}

    # Optionally exclude a just-abandoned anchor to prevent immediate ping-pong
    pool = unique_frontiers
    if exclude_anchor_xy is not None:
        filtered = [
            pair for pair in unique_frontiers
            if float(np.linalg.norm(pair[0].goal_xy - exclude_anchor_xy)) > exclude_radius_m
        ]
        if filtered:
            pool = filtered

    geo_top = pool[0]
    j_best = float(geo_top[0].score)
    sem_vals = [query_vlfm_frontier_median(value_map, pair[0].goal_xy, radius_m=radius_m) for pair in pool]
    pos_vals = [v for v in sem_vals if v > 0.0]

    if len(pool) < 2 or not pos_vals:
        return geo_top, {
            "mode": mode,
            "n_frontiers": len(pool),
            "n_supported": len(pos_vals),
            "flipped": False,
            "status": "single_or_unsupported",
            "geo_top_goal": [round(float(geo_top[0].goal_xy[0]), 3), round(float(geo_top[0].goal_xy[1]), 3)],
            "geo_top_score": round(j_best, 4),
            "sem_geo_top": round(sem_vals[0], 4),
        }

    chosen_idx = 0
    comp_count = len(pool)

    if mode == "tiebreak":
        comp_indices = [i for i, pair in enumerate(pool) if float(pair[0].score) >= j_best - tiebreak_delta]
        comp_count = len(comp_indices)
        supp_comp = [i for i in comp_indices if sem_vals[i] > 0.0]
        if supp_comp:
            chosen_idx = max(supp_comp, key=lambda i: (sem_vals[i], float(pool[i][0].score)))
    elif mode == "ranking":
        valid_indices = [
            i for i, pair in enumerate(pool)
            if (float(getattr(pair[0], "j_unc", 0.0)) >= min_gain or float(pair[0].score) > 0.0)
            and sem_vals[i] > 0.0
        ]
        if not valid_indices:
            valid_indices = [i for i in range(len(pool)) if sem_vals[i] > 0.0]
        comp_count = len(valid_indices)
        if valid_indices:
            chosen_idx = max(valid_indices, key=lambda i: (sem_vals[i], float(pool[i][0].score)))
    elif mode == "bounded_bonus":
        mean_v = float(np.mean(pos_vals))
        std_v = max(float(np.std(pos_vals)), float(bonus_std_floor))
        scores = []
        for i, pair in enumerate(pool):
            j_geo = float(pair[0].score)
            bonus = float(bonus_beta) * math.tanh((sem_vals[i] - mean_v) / std_v) if sem_vals[i] > 0.0 else 0.0
            scores.append(j_geo + bonus)
        chosen_idx = max(range(len(pool)), key=lambda i: (scores[i], float(pool[i][0].score)))

    chosen_pair = pool[chosen_idx]
    flipped = chosen_idx != 0
    diag = {
        "mode": mode,
        "n_frontiers": len(pool),
        "n_supported": len(pos_vals),
        "n_competitive": int(comp_count),
        "flipped": bool(flipped),
        "status": "flipped" if flipped else "kept_geo_top",
        "geo_top_goal": [round(float(geo_top[0].goal_xy[0]), 3), round(float(geo_top[0].goal_xy[1]), 3)],
        "chosen_goal": [round(float(chosen_pair[0].goal_xy[0]), 3), round(float(chosen_pair[0].goal_xy[1]), 3)],
        "geo_top_score": round(j_best, 4),
        "chosen_geo_score": round(float(chosen_pair[0].score), 4),
        "geo_gap": round(j_best - float(chosen_pair[0].score), 4),
        "sem_geo_top": round(sem_vals[0], 4),
        "sem_chosen": round(sem_vals[chosen_idx], 4),
    }
    return chosen_pair, diag
