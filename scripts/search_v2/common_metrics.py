"""Independent public repetition metrics from common_observation.jsonl."""
import numpy as np

TRAIL_WINDOW = 20   # consecutive steps with zero new observed footprint cells
HORIZON = 50        # future look-ahead used to separate transit from long stalls


def episode_common_metrics(rows, event_steps, budget=None):
    """rows: per-step common observer records sorted by step.

    event_steps: steps of verified true detections/reports in this episode.
    Returns independent repeated-observation and conservative redundant-search
    distance metrics.  Long stalls without any new geometry near a discovery
    are marked redundant; stalls that precede future new geometry/discovery
    are classified as uncertain/necessary passage.
    """
    rows = sorted(rows, key=lambda r: int(r["step"]))
    T = len(rows)
    if T == 0:
        return dict(steps=0, repeated_observation_fraction=None,
                    stall_steps=0, stall_distance_m=0.0,
                    redundant_search_steps=0, redundant_search_distance_m=0.0,
                    uncertain_passage_distance_m=0.0,
                    end_uncertain_distance_m=0.0,
                    common_path_length_m=0.0, new_footprint_cells=0)
    new = np.array([int(r.get("new_cells", 0)) for r in rows], dtype=int)
    rep = np.array([int(r.get("repeated_cells", 0)) for r in rows], dtype=int)
    foot = np.array([int(r.get("footprint_cells", 0)) for r in rows], dtype=int)
    dist = np.array([float(r.get("path_increment_m", 0.0)) for r in rows], dtype=float)
    events = set(int(e) for e in event_steps)
    prefix = np.r_[0, np.cumsum(new)]
    stall_steps = 0
    stall_dist = 0.0
    redundant_steps = 0
    redundant_dist = 0.0
    uncertain_dist = 0.0
    end_dist = 0.0
    for i in range(T):
        lo = max(0, i - TRAIL_WINDOW + 1)
        trailing_new = int(prefix[i + 1] - prefix[lo])
        if trailing_new > 0:
            continue
        stall_steps += 1
        d = float(dist[i])
        stall_dist += d
        if i + HORIZON >= T:
            end_dist += d
            continue
        hi = i + HORIZON
        future_geom = bool(prefix[hi + 1] - prefix[i + 1] > 0)
        future_event = any(i < e <= hi for e in events)
        if future_geom or future_event:
            uncertain_dist += d
        else:
            redundant_steps += 1
            redundant_dist += d
    return dict(
        steps=T,
        repeated_observation_fraction=float(rep.sum() / max(foot.sum(), 1)),
        stall_steps=int(stall_steps),
        stall_distance_m=float(stall_dist),
        redundant_search_steps=int(redundant_steps),
        redundant_search_distance_m=float(redundant_dist),
        uncertain_passage_distance_m=float(uncertain_dist),
        end_uncertain_distance_m=float(end_dist),
        common_path_length_m=float(dist.sum()),
        new_footprint_cells=int(new.sum()),
        repeated_cells=int(rep.sum()),
        footprint_cells=int(foot.sum()))
