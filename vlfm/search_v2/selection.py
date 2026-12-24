"""Constrained semantic frontier ordering with evidence-based demotion.

Original VLFM semantic order is the base order.  Search evidence never changes
V or C, and is never added to the semantic score.  A frontier is only moved
behind the eligible set when its predicted re-observable known surfaces have
sufficient support, high repetition, low remaining evidence gap, and no large
unexplored opening (which preserves high-value doorways into unknown rooms).
"""

import numpy as np


def rank_candidates(base_points, base_values, features, suppressed, config, evidence_enabled, execute_active=True):
    n = len(base_points)
    suppressed = np.asarray(suppressed, bool) if suppressed is not None else np.zeros(n, bool)
    has_features = features is not None and len(features) == n
    redundant = np.zeros(n, bool)
    if has_features and evidence_enabled and config.selection == "evidence":
        for i, f in enumerate(features):
            redundant[i] = bool(f.get("redundant", False)) if f else False
    # A large unknown opening always preserves the entrance, independent of
    # the evidence map's repetition estimate.
    if has_features and config.selection == "evidence":
        for i, f in enumerate(features):
            if f and float(f.get("unknown_boundary_m", 0.0)) >= float(config.min_open_unknown):
                redundant[i] = False
    blocked = suppressed | redundant
    fallback_all_blocked = False
    fallback_redundant = False
    if (~blocked).any():
        eligible = np.flatnonzero(~blocked)
    elif (~suppressed).any():
        eligible = np.flatnonzero(~suppressed)
        fallback_redundant = True
    else:
        eligible = np.arange(n)
        fallback_all_blocked = True
    rest = np.array([i for i in range(n) if i not in set(eligible.tolist())], int)
    proposed_order = np.concatenate((eligible, rest)).astype(int)
    if not execute_active or not evidence_enabled or config.selection != "evidence":
        executed_order = np.arange(n, dtype=int)
    else:
        executed_order = proposed_order
    base_points = np.asarray(base_points, float)
    base_values = list(base_values)
    ordered_points = base_points[executed_order] if len(executed_order) else base_points
    ordered_values = [base_values[i] for i in executed_order]
    record = dict(
        candidate_xy=np.asarray(base_points).round(4).tolist(),
        candidate_value=[round(float(v), 6) for v in base_values],
        features=[
            dict(
                (k, (round(v, 5) if isinstance(v, (float, np.floating)) else v))
                for k, v in (f or {}).items()
                if k
                in (
                    "valid",
                    "support_m2",
                    "support_voxels",
                    "repetition_D",
                    "remaining_G_m2",
                    "unknown_boundary_m",
                    "unknown_boundary_cells",
                    "redundant",
                    "reason",
                    "approach",
                    "yaw",
                )
            )
            for f in (features or [None] * n)
        ],
        redundant=[bool(x) for x in redundant],
        suppressed=[bool(x) for x in suppressed],
        eligible=[int(x) for x in eligible],
        proposed_order=[int(x) for x in proposed_order],
        executed_order=[int(x) for x in executed_order],
        selection_changed=bool(len(proposed_order) and proposed_order[0] != 0),
        fallback_no_alternative=bool(fallback_redundant or fallback_all_blocked),
        fallback_all_suppressed=bool(fallback_all_blocked),
    )
    # Local counterfactual indices (pre-hold, pre-cycle).  These make every
    # executed change auditable offline; closed-loop ablations are separate.
    record["local_counterfactual"] = dict(
        base_top=0 if n else None,
        top_without_evidence=0 if n else None,
        top_geometry_only=0 if n else None,
        top_unknown_boundary_only=(
            int(np.argmax([float((f or {}).get("unknown_boundary_m", 0.0)) for f in features]))
            if (has_features and n)
            else (0 if n else None)
        ),
    )
    return ordered_points, ordered_values, record
