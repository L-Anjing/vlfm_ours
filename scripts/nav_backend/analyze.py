#!/usr/bin/env python3
"""Aggregate and paired statistics for controlled navigation backend ablation."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def oscillation_metrics(actions):
    lrl_events = 0
    participating = set()
    for i in range(len(actions) - 2):
        tri = tuple(actions[i:i + 3])
        if tri in ((2, 3, 2), (3, 2, 3)):
            lrl_events += 1
            participating.update((i, i + 1, i + 2))
    turns = [a for a in actions if a in (2, 3)]
    turn_alternations = sum(1 for a, b in zip(turns, turns[1:]) if a != b)
    consecutive_flips = sum(1 for a, b in zip(actions, actions[1:])
                            if a in (2, 3) and b in (2, 3) and a != b)
    # longest alternating run among consecutive turn commands
    longest = 0
    cur = 0
    prev = None
    for a in turns:
        if prev is not None and a != prev:
            cur += 1
        else:
            cur = 1
        longest = max(longest, cur)
        prev = a
    return dict(
        oscillation_steps=int(lrl_events),
        oscillation_participating_steps=int(len(participating)),
        turn_alternations=int(turn_alternations),
        consecutive_turn_flips=int(consecutive_flips),
        longest_alternating_turn_run=int(longest),
    )


def frontier_reach(records, backend, tolerance=0.9):
    segments = []
    active = None

    def update(pose):
        if active is None:
            return
        raw = active["raw_goal"]
        target = active["target"]
        if np.linalg.norm(pose - raw) <= tolerance:
            active["raw_reached"] = True
        if np.linalg.norm(pose - target) <= tolerance:
            active["target_reached"] = True

    def close():
        nonlocal active
        if active is not None:
            segments.append(active)
            active = None

    for r in records:
        pose = np.asarray(r["pose"], float)
        update(pose)
        nav = r.get("nav") or {}
        if r.get("mode") != "explore":
            close()
            continue
        raw = nav.get("raw_goal_xy")
        if raw is None:
            continue
        raw = np.asarray(raw, float)
        app = nav.get("approach_xy")
        if backend == "astar_lookahead" and app is not None:
            target = np.asarray(app, float)
        else:
            target = raw
        if active is None or np.linalg.norm(raw - active["raw_goal"]) > 0.5:
            close()
            active = dict(raw_goal=raw.copy(), target=target.copy(),
                          start_step=int(r["step"]), steps=0,
                          raw_reached=False, target_reached=False,
                          arrived_flag=False)
        else:
            active["target"] = target.copy()
        active["steps"] += 1
        update(pose)
        if nav.get("arrived"):
            active["target_reached"] = True
            active["arrived_flag"] = True
    if records:
        update(np.asarray(records[-1]["next_pose"], float))
    close()
    total = len(segments)
    raw_reached = sum(1 for s in segments if s["raw_reached"])
    target_reached = sum(1 for s in segments if s["target_reached"])
    return dict(
        frontier_goals=int(total),
        frontier_raw_reached=int(raw_reached),
        frontier_target_reached=int(target_reached),
        frontier_reach_rate=(float(target_reached / total) if total else None),
        frontier_raw_reach_rate=(float(raw_reached / total) if total else None),
        frontier_segments=segments,
    )


def analyze_run(run_dir, task, backend, budget):
    ep = json.loads((run_dir / "episode.json").read_text())
    records = [json.loads(line) for line in (run_dir / "telemetry.jsonl").read_text().splitlines()]
    ver_path = run_dir / "verification.json"
    ver = json.loads(ver_path.read_text()) if ver_path.exists() else {}
    first = ver.get("first_verified_step")
    discovery_auc = float((budget - int(first)) / budget) if first is not None else 0.0
    discovery_auc = max(0.0, min(1.0, discovery_auc))
    actions = ep["actions"]
    osc = oscillation_metrics(actions)
    disp = np.array([float(r.get("step_displacement_m", 0.0)) for r in records])
    poses = np.array([r["pose"] for r in records] + ([records[-1]["next_pose"]] if records else []))
    no_progress = int(np.sum(disp < 0.05))
    blocked_forward = int(sum(1 for r in records
                              if r["action"] == 1 and (r.get("collision") or
                                                       float(r.get("step_displacement_m", 0.0)) < 0.05)))
    window_no_progress = 0
    if len(poses) >= 21:
        for i in range(19, len(poses)):
            if np.linalg.norm(poses[i] - poses[i - 19]) < 0.10:
                window_no_progress += 1
    nav_summary = ep.get("nav_summary") or {}
    pointnav_resets = int(sum(1 for r in records
                              if (r.get("nav") or {}).get("pointnav_reset_now")))
    last_nav = records[-1].get("nav") or {} if records else {}
    reach = frontier_reach(records, backend)
    row = dict(
        task=int(task), scene=ep.get("scene_name"), scene_file=Path(ep["scene_id"]).name,
        target=ep.get("target_category"), backend=backend,
        success=float(ep.get("success", 0.0)),
        spl=float(ep.get("spl", 0.0)),
        discovery_auc=float(discovery_auc),
        first_verified_step=first,
        verified_hit_count=int(len(ver.get("hit_steps", []))),
        steps=int(ep["steps"]),
        path_length_m=float(ep["path_length_m"]),
        collision_count=int(ep.get("collision_count", 0)),
        oscillation_steps=int(osc["oscillation_steps"]),
        oscillation_participating_steps=int(osc["oscillation_participating_steps"]),
        turn_alternations=int(osc["turn_alternations"]),
        consecutive_turn_flips=int(osc["consecutive_turn_flips"]),
        longest_alternating_turn_run=int(osc["longest_alternating_turn_run"]),
        blocked_forward_steps=int(blocked_forward),
        no_progress_steps=int(no_progress),
        window_no_progress_steps=int(window_no_progress),
        frontier_goals=int(reach["frontier_goals"]),
        frontier_target_reached=int(reach["frontier_target_reached"]),
        frontier_raw_reached=int(reach["frontier_raw_reached"]),
        frontier_reach_rate=reach["frontier_reach_rate"],
        frontier_raw_reach_rate=reach["frontier_raw_reach_rate"],
        pointnav_resets=int(pointnav_resets if backend == "pointnav" else 0),
        astar_plans=int(nav_summary.get("plan_count", last_nav.get("plan_count", 0) or 0)),
        astar_replans=int(nav_summary.get("replan_count", last_nav.get("replan_count", 0) or 0)),
        astar_blacklists=int(nav_summary.get("blacklist_count", last_nav.get("blacklist_count", 0) or 0)),
        astar_arrivals=int(nav_summary.get("arrival_count", last_nav.get("arrival_count", 0) or 0)),
        astar_oscillations=int(nav_summary.get("oscillation_events", last_nav.get("oscillation_events", 0) or 0)),
        astar_stalls=int(nav_summary.get("stall_events", last_nav.get("stall_events", 0) or 0)),
        astar_unreachable=int(nav_summary.get("unreachable_count", last_nav.get("unreachable_count", 0) or 0)),
        astar_goal_switches=int(nav_summary.get("goal_switches", last_nav.get("goal_switches", 0) or 0)),
        astar_forward_blocked=int(nav_summary.get("forward_blocked_count",
                                                 last_nav.get("forward_blocked_count", 0) or 0)),
        astar_actual_collisions=int(nav_summary.get("actual_collision_count",
                                                    last_nav.get("actual_collision_count", 0) or 0)),
        astar_escape_events=int(nav_summary.get("escape_events",
                                                last_nav.get("escape_events", 0) or 0)),
        legacy_fallback_steps=int(sum(1 for r in records
                                      if (r.get("nav") or {}).get("legacy_fallback"))),
        actions_sha256=ep.get("actions_sha256"),
        seconds=float(ep.get("seconds", 0.0)),
        mean_policy_latency_s=float(ep.get("mean_policy_latency_s", 0.0)),
    )
    return row, reach["frontier_segments"]


def agg(rows, backend):
    b = [r for r in rows if r["backend"] == backend]
    n = len(b)
    def mean(k):
        vals = [r[k] for r in b if r[k] is not None]
        return float(np.mean(vals)) if vals else None
    def total(k):
        return int(sum(int(r[k]) for r in b if r[k] is not None))
    succ = sum(1 for r in b if r["success"] > 0.5)
    first_vals = [r["first_verified_step"] for r in b if r["first_verified_step"] is not None]
    reach_vals = [r["frontier_reach_rate"] for r in b if r["frontier_reach_rate"] is not None]
    out = dict(
        backend=backend, n=n,
        success_count=int(succ), success_rate=float(succ / n) if n else None,
        mean_spl=mean("spl"),
        mean_discovery_auc=mean("discovery_auc"),
        first_verified_count=int(len(first_vals)),
        mean_first_verified_step=(float(np.mean(first_vals)) if first_vals else None),
        mean_steps=mean("steps"),
        mean_path_length_m=mean("path_length_m"),
        total_collisions=total("collision_count"),
        mean_collisions=mean("collision_count"),
        total_oscillation_steps=total("oscillation_steps"),
        mean_oscillation_steps=mean("oscillation_steps"),
        total_turn_alternations=total("turn_alternations"),
        mean_turn_alternations=mean("turn_alternations"),
        total_no_progress_steps=total("no_progress_steps"),
        mean_no_progress_steps=mean("no_progress_steps"),
        mean_blocked_forward_steps=mean("blocked_forward_steps"),
        mean_window_no_progress_steps=mean("window_no_progress_steps"),
        total_frontier_goals=total("frontier_goals"),
        total_frontier_reached=total("frontier_target_reached"),
        mean_frontier_reach_rate=(float(np.mean(reach_vals)) if reach_vals else None),
        total_pointnav_resets=total("pointnav_resets"),
        total_astar_plans=total("astar_plans"),
        total_astar_replans=total("astar_replans"),
        total_astar_blacklists=total("astar_blacklists"),
        total_astar_arrivals=total("astar_arrivals"),
        total_astar_oscillations=total("astar_oscillations"),
        total_astar_stalls=total("astar_stalls"),
        total_astar_unreachable=total("astar_unreachable"),
        total_legacy_fallback_steps=total("legacy_fallback_steps"),
        mean_policy_latency_s=mean("mean_policy_latency_s"),
    )
    return out


def paired_stats(rows, scenes):
    metrics = ["success", "spl", "discovery_auc", "steps", "path_length_m",
               "collision_count", "oscillation_steps", "turn_alternations",
               "no_progress_steps", "blocked_forward_steps",
               "frontier_reach_rate", "pointnav_resets", "astar_replans",
               "astar_blacklists"]
    by = {}
    for r in rows:
        by.setdefault(r["backend"], {})[r["task"]] = r
    tasks = sorted(by["pointnav"].keys())
    rng = np.random.default_rng(100)
    out = []
    for m in metrics:
        diffs = []
        bases = []
        astars = []
        scenes_diffs = {}
        for t in tasks:
            a = by["pointnav"][t][m]
            b = by["astar_lookahead"][t][m]
            if a is None or b is None:
                continue
            d = float(b) - float(a)
            diffs.append(d)
            bases.append(float(a))
            astars.append(float(b))
            scenes_diffs.setdefault(by["pointnav"][t]["scene"], []).append(d)
        if not diffs:
            continue
        arr = np.asarray(diffs, float)
        scene_means = np.array([np.mean(scenes_diffs[s]) for s in sorted(scenes_diffs)])
        if len(scene_means) > 0:
            idx = rng.integers(0, len(scene_means), size=(2000, len(scene_means)))
            boot = scene_means[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
        else:
            lo = hi = None
        out.append(dict(
            metric=m, n=int(len(arr)),
            mean_base=float(np.mean(bases)),
            mean_astar=float(np.mean(astars)),
            mean_diff=float(arr.mean()), median_diff=float(np.median(arr)),
            wins=int(np.sum(arr > 1e-9)), ties=int(np.sum(np.abs(arr) <= 1e-9)),
            losses=int(np.sum(arr < -1e-9)),
            n_scenes=int(len(scene_means)),
            ci_low=None if lo is None else float(lo),
            ci_high=None if hi is None else float(hi),
        ))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "runtime/nav_backend/runs"))
    ap.add_argument("--manifest", default=str(ROOT / "results/nav_backend/manifest.json"))
    ap.add_argument("--out", default=str(ROOT / "results/nav_backend"))
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out)
    rows = []
    segments = {}
    for t in manifest["tasks"]:
        task = int(t["task"])
        for backend in ("pointnav", "astar_lookahead"):
            run_dir = runs_dir / ("N0" if backend == "pointnav" else "N1") / f"task_{task:02d}"
            if not (run_dir / "episode.json").exists():
                print("MISSING", backend, task, run_dir)
                continue
            row, segs = analyze_run(run_dir, task, backend, int(manifest["budget"]))
            rows.append(row)
            segments[f"{backend}:{task}"] = segs
    if len(rows) != 2 * len(manifest["tasks"]):
        raise SystemExit(f"Incomplete paired runs: {len(rows)} rows")
    rows.sort(key=lambda r: (r["task"], r["backend"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = [agg(rows, "pointnav"), agg(rows, "astar_lookahead")]
    with (out_dir / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    paired = paired_stats(rows, None)
    with (out_dir / "paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
        w.writeheader()
        w.writerows(paired)
    # Per-scene aggregates and paired task diffs for transparency.
    scene_rows = []
    for scene in sorted({r["scene"] for r in rows}):
        for backend in ("pointnav", "astar_lookahead"):
            sr = [r for r in rows if r["scene"] == scene and r["backend"] == backend]
            scene_rows.append(dict(
                scene=scene, backend=backend, n=len(sr),
                success=float(np.mean([r["success"] for r in sr])),
                spl=float(np.mean([r["spl"] for r in sr])),
                discovery_auc=float(np.mean([r["discovery_auc"] for r in sr])),
                steps=float(np.mean([r["steps"] for r in sr])),
                collision_count=int(sum(r["collision_count"] for r in sr)),
                oscillation_steps=int(sum(r["oscillation_steps"] for r in sr)),
                no_progress_steps=int(sum(r["no_progress_steps"] for r in sr)),
                frontier_reach_rate=float(np.mean([r["frontier_reach_rate"] for r in sr
                                                   if r["frontier_reach_rate"] is not None])),
            ))
    with (out_dir / "scene_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scene_rows[0].keys()))
        w.writeheader()
        w.writerows(scene_rows)
    (out_dir / "frontier_segments.json").write_text(json.dumps(segments, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(json.dumps(dict(metrics=summary, paired=paired), indent=2))


if __name__ == "__main__":
    main()
