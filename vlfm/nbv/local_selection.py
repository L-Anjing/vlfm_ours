"""Experimental terminal choice after the unchanged physical re-observation gate."""
import numpy as np

MATCHED_LOCAL_VARIANTS = (
    "random_reobs",
    "geometry_only_reobs",
    "binary_coverage_reobs",
    "multiplicative_reobs",
)


def select_after_trigger(planner, candidates, global_score, occupied, explored, memory, ppm, origin):
    cfg = planner.config
    assert cfg.variant_name in MATCHED_LOCAL_VARIANTS, f"Unsupported variant: {cfg.variant_name}"
    assert (cfg.alpha_0, cfg.alpha_1, cfg.lambda_cost, cfg.local_max_actions) == (1., 0., .025, 6)
    assert not (cfg.use_verify or cfg.use_trajectory_gain or cfg.use_counterfactual_decision
                or cfg.semantic_mode or cfg.fresh_semantic_mode or cfg.use_discrete_action_cost)
    # Residual score must not act as a tie-break or determine the random index.
    pool = sorted((c for c, _ in candidates), key=lambda c: tuple(c.actions))
    assert all(c.kind == "local_reobs" and 0 < len(c.actions) <= 6 for c in pool)

    def score(c, values, residual_mode="positive"):
        return planner._score_viewpoint(
            c.pose_xy,
            c.yaw,
            cfg.lambda_local_action * len(c.actions),
            occupied,
            explored,
            values,
            None,
            ppm,
            origin,
            None,
            local=True,
            residual_mode=residual_mode,
        )[:2]

    geometry = [score(c, np.zeros_like(memory)) for c in pool]
    binary = (memory > 0).astype(memory.dtype)
    covered = [score(c, binary) for c in pool]
    multiplicative = [score(c, memory, residual_mode="multiplicative") for c in pool]

    geom = int(np.argmax([s[0] for s in geometry]))
    binary_best = int(np.argmax([s[0] for s in covered]))
    mult_best = int(np.argmax([s[0] for s in multiplicative]))
    residual = next(i for i, c in enumerate(pool) if c is candidates[0][0])

    if cfg.variant_name == "random_reobs":
        idx = int(planner.selection_rng.integers(len(pool)))
        sel_score, sel_gain = None, None
    elif cfg.variant_name == "geometry_only_reobs":
        idx = geom
        sel_score, sel_gain = geometry[idx]
    elif cfg.variant_name == "binary_coverage_reobs":
        idx = binary_best
        sel_score, sel_gain = covered[idx]
    else:  # multiplicative_reobs
        idx = mult_best
        sel_score, sel_gain = multiplicative[idx]

    return pool[idx], dict(
        selection=cfg.variant_name,
        pool=len(pool),
        global_score=float(global_score),
        residual_index=residual,
        geometry_index=geom,
        binary_index=binary_best,
        multiplicative_index=mult_best,
        selected_index=idx,
        residual_plan=candidates[0][0].actions,
        chosen_plan=pool[idx].actions,
        geometry_score=float(geometry[idx][0]),
        geometry_gain=float(geometry[idx][1]),
        binary_score=float(covered[binary_best][0]),
        binary_gain=float(covered[binary_best][1]),
        multiplicative_score=float(multiplicative[mult_best][0]),
        multiplicative_gain=float(multiplicative[mult_best][1]),
        selected_score=None if sel_score is None else float(sel_score),
        selected_gain=None if sel_gain is None else float(sel_gain),
        residual_score=float(candidates[0][0].score),
        residual_gain=float(candidates[0][0].j_unc),
    )
