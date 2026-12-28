"""Experimental terminal choice after the unchanged physical re-observation gate."""
import numpy as np


def select_after_trigger(planner, candidates, global_score, occupied, explored, memory, ppm, origin):
    cfg = planner.config
    assert (cfg.alpha_0, cfg.alpha_1, cfg.lambda_cost, cfg.local_max_actions) == (1., 0., .025, 6)
    assert not (cfg.use_verify or cfg.use_trajectory_gain or cfg.use_counterfactual_decision
                or cfg.semantic_mode or cfg.fresh_semantic_mode or cfg.use_discrete_action_cost)
    # Residual score must not act as a tie-break or determine the random index.
    pool = sorted((c for c, _ in candidates), key=lambda c: tuple(c.actions))
    assert all(c.kind == "local_reobs" and 0 < len(c.actions) <= 6 for c in pool)
    def score(c, values):
        return planner._score_viewpoint(c.pose_xy, c.yaw, cfg.lambda_local_action * len(c.actions),
                                        occupied, explored, values, None, ppm, origin, None, local=True)[:2]
    geometry = [score(c, np.zeros_like(memory)) for c in pool]
    binary = (memory > 0).astype(memory.dtype)
    covered = [score(c, binary) for c in pool]
    geom = int(np.argmax([s[0] for s in geometry]))
    binary_best = int(np.argmax([s[0] for s in covered]))
    residual = next(i for i,c in enumerate(pool) if c is candidates[0][0])
    idx = int(planner.selection_rng.integers(len(pool))) if cfg.variant_name == "random_reobs" else geom
    return pool[idx], dict(selection=cfg.variant_name, pool=len(pool), global_score=float(global_score),
                           residual_index=residual, geometry_index=geom, binary_index=binary_best,
                           selected_index=idx, residual_plan=candidates[0][0].actions,
                           chosen_plan=pool[idx].actions, geometry_score=geometry[idx][0],
                           binary_score=covered[binary_best][0], binary_gain=covered[binary_best][1],
                           residual_score=candidates[0][0].score)
