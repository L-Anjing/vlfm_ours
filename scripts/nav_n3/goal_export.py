"""Flatten per-frame goal-role audit details from all 132 runs to results CSV."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runtime/nav_n3"
DEST = ROOT / "results/nav_backend_n3"
ROLES = ["raw_goal", "approach_goal", "planner_goal", "lookahead_goal", "stop_reference"]
FIELDS = ["xy", "in_map_bounds", "is_explored", "is_occupied", "is_navigable",
          "in_robot_connected_component", "clearance", "continuous_path_exists",
          "discrete_path_exists", "distance_to_robot", "distance_to_raw_goal",
          "goal_validity_reason", "planner_safe"]


def flat(method, task):
    q = json.loads((BASE / "audit" / f"{method}_{task}.json").read_text())
    rows = []
    for i, d in enumerate(q["details"]):
        if d is None:
            continue
        row = {k: v for k, v in d.items()
               if k not in ROLES + ["path_end"] and not isinstance(v, (dict, list))}
        row["method"] = method
        row["task"] = task
        row.setdefault("t", i)
        for role in ROLES:
            x = d.get(role)
            row[f"{role}_present"] = x is not None
            for f in FIELDS:
                if x is None:
                    row[f"{role}_{f}"] = None
                elif f == "xy":
                    row[f"{role}_{f}"] = json.dumps(x.get("xy"))
                else:
                    row[f"{role}_{f}"] = x.get(f)
        rows.append(row)
    return rows


if __name__ == "__main__":
    groups = ["N0", "N1", "N2", "N2L", "N1c", "N2c", "N2Lc", "N3_A", "N3_full", "N3_C", "N3_raw"]
    tasks = [0, 1, 4, 7, 8, 11, 12, 14, 17, 18, 20, 21]
    all_rows = []
    for g in groups:
        for i in tasks:
            all_rows += flat(g, i)
    df = pd.DataFrame(all_rows)
    df.to_csv(DEST / "goal_frames.csv", index=False)
    print("WROTE full goal_frames.csv", df.shape)
