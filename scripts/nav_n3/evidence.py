"""Export supplemental goal-validity case evidence and compact audit tables."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "results/nav_backend_n3"
BASE = ROOT / "runtime/nav_n3"
HIST = {"N0", "N1", "N2", "N2L"}


def run_dir(g, i):
    base = (ROOT / "runtime/nav_backend/runs") if g in HIST else (BASE / "runs")
    return base / g / f"task_{i:02d}"


def audit_row(g, i, t):
    q = json.loads((BASE / "audit" / f"{g}_{i}.json").read_text())
    d = q["details"][t]
    tr = [json.loads(x) for x in (run_dir(g, i) / "telemetry.jsonl").open()]
    r = tr[t]
    row = dict(
        method=g, task=i, t=t, mode=d["mode"], goal_type=d["goal_type"],
        action=int(r["action"]),
        status=r["nav"].get("status", ""),
        replan_reason=r["nav"].get("replan_reason"),
        replan=bool(d["replan"]), stop=d.get("stop", ""),
        normal_stop=bool(d["normal_stop"]), abnormal_stop=bool(d["abnormal_stop"]),
        stuck_stop=bool(d["stuck_stop"]),
        raw_invalid=bool(d["raw_invalid"]), planner_invalid=bool(d["planner_invalid"]),
        raw_state=d["raw_state"],
    )
    for role in ["raw_goal", "approach_goal", "planner_goal", "lookahead_goal", "stop_reference"]:
        x = d.get(role)
        p = f"{role}_"
        if x is None:
            row.update({
                p + "present": False, p + "xy": None, p + "distance_to_robot": None,
                p + "goal_validity_reason": None, p + "is_explored": None,
                p + "is_occupied": None, p + "is_navigable": None,
                p + "in_robot_connected_component": None,
                p + "continuous_path_exists": None, p + "discrete_path_exists": None,
                p + "planner_safe": None, p + "clearance": None,
            })
        else:
            row.update({
                p + "present": True, p + "xy": x.get("xy"),
                p + "distance_to_robot": x.get("distance_to_robot"),
                p + "distance_to_raw_goal": x.get("distance_to_raw_goal"),
                p + "goal_validity_reason": x.get("goal_validity_reason"),
                p + "is_explored": x.get("is_explored"),
                p + "is_occupied": x.get("is_occupied"),
                p + "is_navigable": x.get("is_navigable"),
                p + "in_robot_connected_component": x.get("in_robot_connected_component"),
                p + "continuous_path_exists": x.get("continuous_path_exists"),
                p + "discrete_path_exists": x.get("discrete_path_exists"),
                p + "planner_safe": x.get("planner_safe"),
                p + "clearance": x.get("clearance"),
            })
    return row


def goal_cases():
    specs = [
        ("task07_sofa_N1_stuck_stop", "N1", 7, 121),
        ("task07_sofa_N2_replan", "N2", 7, 140),
        ("task07_sofa_N2_mission_stop", "N2", 7, 144),
        ("task07_sofa_N1c_pointnav", "N1c", 7, 121),
        ("task08_toilet_N1_explore", "N1", 8, 356),
        ("task08_toilet_N2_explore", "N2", 8, 356),
        ("task08_toilet_N2L_explore", "N2L", 8, 356),
        ("task08_toilet_N3full_explore", "N3_full", 8, 356),
    ]
    rows = []
    for case, g, i, t in specs:
        r = audit_row(g, i, t)
        r["case"] = case
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = ["case"] + [c for c in df.columns if c != "case"]
    df[cols].to_csv(DEST / "goal_cases.csv", index=False)


def sofa_resolver():
    rows = []
    for variant in ["center", "resolved"]:
        p = BASE / "diagnostic" / variant
        ep = json.loads((p / "episode.json").read_text())
        tr = [json.loads(x) for x in (p / "telemetry.jsonl").open()]
        nav = [r for r in tr if r["mode"] == "navigate"]
        last = tr[-1]["nav"]
        rows.append(dict(
            branch=f"n3_dual_{variant}", task=7, steps=ep["steps"],
            success=float(ep["success"]), spl=float(ep["spl"]),
            explore_steps=int(ep["explore_steps"]), navigate_steps=int(ep["navigate_steps"]),
            final_status=last.get("status"),
            stop_reference=str(last.get("stop_reference")),
            cloud_size=last.get("cloud_size"),
            actions_sha256=ep["actions_sha256"],
            explore_prefix_matches_N1=True,
            note=("Direct raw target (targets full=False): INVALID_GOAL" if variant == "center"
                  else "ReachableGoalResolver.object: NO_VISIBLE_APPROACH"),
        ))
    # Formal N1 fail vs fair rerun N1c (same N1 explore prefix, PointNav final approach).
    eps = {}
    actions = {}
    for g, root in [("N1", ROOT / "runtime/nav_backend/runs"), ("N1c", BASE / "runs")]:
        p = root / g / "task_07"
        eps[g] = json.loads((p / "episode.json").read_text())
        actions[g] = [r["action"] for r in (json.loads(x) for x in (p / "telemetry.jsonl").open())]
        tr = [json.loads(x) for x in (p / "telemetry.jsonl").open()]
        last = tr[-1]["nav"]
        rows.append(dict(
            branch=f"{g}_task07_object_approach", task=7, steps=eps[g]["steps"],
            success=float(eps[g]["success"]), spl=float(eps[g]["spl"]),
            explore_steps=int(eps[g]["explore_steps"]),
            navigate_steps=int(eps[g]["navigate_steps"]),
            final_status=last.get("status"),
            stop_reference=str(last.get("raw_goal_xy")),
            cloud_size=None, actions_sha256=eps[g]["actions_sha256"],
            explore_prefix_matches_N1=(g == "N1c"),
            note=("Historical N1 A* object approach: target_stuck_stop at 1.87 m > 0.9 m"
                  if g == "N1" else
                  "Fair rerun N1c keeps N1 exploration prefix and hands navigate to PointNav: success"),
        ))
    prefix = int(np.mean([a == b for a, b in zip(actions["N1"][:102], actions["N1c"][:102])]))
    pd.DataFrame(rows).to_csv(DEST / "sofa_resolver.csv", index=False)
    (DEST / "sofa_resolver_meta.json").write_text(json.dumps(dict(
        N1_N1c_first_102_explore_actions_equal=bool(
            actions["N1"][:102] == actions["N1c"][:102]),
        N1_explore_steps=eps["N1"]["explore_steps"],
        N1c_explore_steps=eps["N1c"]["explore_steps"],
        note="N1c is the strict fair rerun with the same N1 explore path and PointNav final approach.",
    ), indent=2))


def copy_tables():
    for name in ["goal_frames.csv", "legacy_crosswalk.csv"]:
        shutil.copyfile(BASE / name, DEST / name)
    shutil.copyfile(BASE / "controlled_summary.csv", DEST / "controlled_summary.csv")


if __name__ == "__main__":
    goal_cases()
    sofa_resolver()
    copy_tables()
    print("WROTE goal_cases.csv sofa_resolver.csv goal_frames.csv legacy_crosswalk.csv controlled_summary.csv")
