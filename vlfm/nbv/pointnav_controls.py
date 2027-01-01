"""Opt-in uniform controls. Scores stay in area units."""
import numpy as np

ARMS = ("closest_frontier_no_reobs", "closest_frontier_residual",
        "expected_area_binary050_full", "expected_area_active_goal_reference")


def history(max_quality):
    # Threshold of a running maximum equals OR of the thresholded observations.
    return (max_quality >= .50).astype(np.float32)


def prioritize(pool, arm):
    if not pool:
        return {"fallback": "geometric"}
    leader = max(pool, key=lambda pair: pair[0].score)[0]
    if leader.kind != "frontier":
        return {"fallback": leader.kind}
    if arm.startswith("closest_frontier"):
        pool.sort(key=lambda pair: pair[0].cost_m)
    else:
        pool.sort(key=lambda pair: pair[0].score, reverse=True)
    first = pool[0][0]
    return dict(best=float(leader.score), score=float(first.score), metres=float(first.cost_m),
                probe=first.pose_xy.tolist(), anchor=first.goal_xy.tolist(),
                expected_anchor=leader.goal_xy.tolist(), changed=first.frontier_idx != leader.frontier_idx,
                changed_probe=first is not leader, n=len(pool))


MATCHED_BINARY = "expected_area_matched_binary050"


def matched_residual(prediction, memory):
    return ((prediction >= .50) & (memory < .50)).astype(np.float64)
