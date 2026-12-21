#!/usr/bin/env python3
"""Four-way N0/N1/N2/N2-L analysis and N2-L LiDAR low-point diagnostics.

Writes new fourway files only; never overwrites frozen N0/N1/N2 artifacts.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/nav_backend"))
from analyze import oscillation_metrics  # noqa: E402

TAGS = [
    ("N0", "pointnav"),
    ("N1", "astar_lookahead"),
    ("N2", "scan_planner"),
    ("N2L", "scan_planner_lidar"),
]


def frontier_reach_general(records, backend, tolerance=0.9):
    segments = []
    active = None

    def update(pose):
        if active is None:
            return
        if np.linalg.norm(pose - active["raw_goal"]) <= tolerance:
            active["raw_reached"] = True
        if np.linalg.norm(pose - active["target"]) <= tolerance:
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
        if backend in ("astar_lookahead", "scan_planner", "scan_planner_lidar") and app is not None:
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


def analyze_run(run_dir, task, tag, backend, budget):
    ep = json.loads((run_dir / "episode.json").read_text())
    records = [json.loads(line) for line in
               (run_dir / "telemetry.jsonl").read_text().splitlines()]
    ver_path = run_dir / "verification.json"
    ver = json.loads(ver_path.read_text()) if ver_path.exists() else {}
    first = ver.get("first_verified_step")
    discovery_auc = float((budget - int(first)) / budget) if first is not None else 0.0
    discovery_auc = max(0.0, min(1.0, discovery_auc))
    actions = ep["actions"]
    osc = oscillation_metrics(actions)
    disp = np.array([float(r.get("step_displacement_m", 0.0)) for r in records])
    poses = np.array([r["pose"] for r in records] +
                     ([records[-1]["next_pose"]] if records else []))
    no_progress = int(np.sum(disp < 0.05))
    blocked_forward = int(sum(
        1 for r in records
        if r["action"] == 1 and (r.get("collision") or
                                 float(r.get("step_displacement_m", 0.0)) < 0.05)))
    window_no_progress = 0
    if len(poses) >= 21:
        for i in range(19, len(poses)):
            if np.linalg.norm(poses[i] - poses[i - 19]) < 0.10:
                window_no_progress += 1
    nav_summary = ep.get("nav_summary") or {}
    pointnav_resets = int(sum(
        1 for r in records if (r.get("nav") or {}).get("pointnav_reset_now")))
    legacy_fallback_steps = int(sum(
        1 for r in records if (r.get("nav") or {}).get("legacy_fallback")))
    reach = frontier_reach_general(records, backend)
    rec_navs = [r.get("nav") or {} for r in records if r.get("mode") != "initialize"]
    scan_steps = [float(n["scan_step_ms"]) for n in rec_navs
                  if n.get("scan_step_ms") is not None]
    scan_worker_steps = [float(n["scan_worker_step_ms"]) for n in rec_navs
                         if n.get("scan_worker_step_ms") is not None]
    scan_map = [float(n["scan_map_ms"]) for n in rec_navs
                if n.get("scan_map_ms") is not None]
    scan_plan_req = [float(n["scan_plan_ms"]) for n in rec_navs
                     if n.get("scan_plan_requested") and
                     n.get("scan_plan_ms") is not None]
    cloud_low = [float(n["cloud_low_points"]) for n in rec_navs
                 if n.get("cloud_low_points") is not None]
    cloud_pts = [float(n["scan_cloud_points"]) for n in rec_navs
                 if n.get("scan_cloud_points") is not None]
    lidar_ms = [float(r.get("lidar_ms", 0.0)) * 1000.0 for r in records
                if "lidar_ms" in r]
    is_scan = backend.startswith("scan_planner")
    is_lidar = backend == "scan_planner_lidar"
    cloud_source = nav_summary.get("cloud_source")
    if cloud_source is None:
        cloud_source = "lidar" if is_lidar else ("rgbd" if backend == "scan_planner" else None)

    def mean_or_none(vals):
        return float(np.mean(vals)) if vals else None

    row = dict(
        task=int(task), scene=ep.get("scene_name"),
        scene_file=Path(ep["scene_id"]).name,
        target=ep.get("target_category"),
        backend=backend, backend_tag=tag, cloud_source=cloud_source,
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
        nav_plans=int(nav_summary.get("plan_count", 0) or 0),
        nav_replans=int(nav_summary.get("replan_count", 0) or 0),
        nav_blacklists=int(nav_summary.get("blacklist_count", 0) or 0),
        nav_blacklist_unfreezes=int(nav_summary.get("blacklist_unfreeze_count", 0) or 0),
        nav_arrivals=int(nav_summary.get("arrival_count", 0) or 0),
        nav_oscillations=int(nav_summary.get("oscillation_events", 0) or 0),
        nav_stalls=int(nav_summary.get("stall_events", 0) or 0),
        nav_unreachable=int(nav_summary.get("unreachable_count", 0) or 0),
        nav_goal_switches=int(nav_summary.get("goal_switches", 0) or 0),
        nav_forward_blocked=int(nav_summary.get("forward_blocked_count", 0) or 0),
        nav_actual_collisions=int(nav_summary.get("actual_collision_count", 0) or 0),
        nav_escape_events=int(nav_summary.get("escape_events", 0) or 0),
        nav_geometric_scan_cycles=int(nav_summary.get("geometric_scan_cycles", 0) or 0),
        nav_geometric_scan_turns=int(nav_summary.get("geometric_scan_turns", 0) or 0),
        nav_geometric_escape_turns=int(nav_summary.get("geometric_escape_turns", 0) or 0),
        nav_geometric_total_steps=int(
            (nav_summary.get("geometric_scan_turns", 0) or 0) +
            (nav_summary.get("geometric_escape_turns", 0) or 0)),
        nav_turn_memory_uses=int(nav_summary.get("turn_memory_uses", 0) or 0),
        legacy_fallback_steps=int(legacy_fallback_steps),
        mean_scan_step_ms=(float(np.mean(scan_steps))
                           if is_scan and scan_steps else None),
        mean_scan_worker_step_ms=(float(np.mean(scan_worker_steps))
                                  if is_scan and scan_worker_steps else None),
        mean_scan_map_ms=(float(np.mean(scan_map))
                          if is_scan and scan_map else None),
        mean_scan_plan_ms_requested=(float(np.mean(scan_plan_req))
                                     if is_scan and scan_plan_req else None),
        max_scan_step_ms=(float(np.max(scan_steps))
                          if is_scan and scan_steps else None),
        scan_plan_calls=int(nav_summary.get("scan_plan_calls", 0) or 0),
        scan_plan_requested_steps=int(len(scan_plan_req) if is_scan else 0),
        scan_timeout_count=int(nav_summary.get("scan_timeout_count", 0) or 0),
        scan_plan_timeout_count=int(nav_summary.get("scan_plan_timeout_count", 0) or 0),
        scan_ack_timeout_count=int(nav_summary.get("scan_ack_timeout_count", 0) or 0),
        scan_unreachable_count=int(nav_summary.get("scan_unreachable_count", 0) or 0),
        scan_auto_replan_count=int(nav_summary.get("scan_auto_replan_count", 0) or 0),
        scan_worker_error_count=int(nav_summary.get("scan_worker_error_count", 0) or 0),
        mean_cloud_low_points=(float(np.mean(cloud_low))
                               if is_lidar and cloud_low else None),
        median_cloud_low_points=(float(np.median(cloud_low))
                                 if is_lidar and cloud_low else None),
        p10_cloud_low_points=(float(np.percentile(cloud_low, 10))
                              if is_lidar and cloud_low else None),
        p90_cloud_low_points=(float(np.percentile(cloud_low, 90))
                              if is_lidar and cloud_low else None),
        mean_scan_cloud_points=(float(np.mean(cloud_pts))
                                if is_scan and cloud_pts else None),
        mean_lidar_ms=(float(np.mean(lidar_ms)) if is_lidar and lidar_ms else None),
        episode_mean_lidar_ms=(float(ep.get("mean_lidar_ms", 0.0))
                               if is_lidar else None),
        episode_summary_mean_scan_step_ms=(
            float(nav_summary.get("mean_scan_step_ms"))
            if nav_summary.get("mean_scan_step_ms") is not None else None),
        episode_summary_mean_scan_plan_ms=(
            float(nav_summary.get("mean_scan_plan_ms"))
            if nav_summary.get("mean_scan_plan_ms") is not None else None),
        actions_sha256=ep.get("actions_sha256"),
        seconds=float(ep.get("seconds", 0.0)),
        mean_policy_latency_s=float(ep.get("mean_policy_latency_s", 0.0)),
    )
    return row, reach["frontier_segments"]


def mean_of(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def total_of(rows, key):
    return int(sum(int(r[key]) for r in rows if r.get(key) is not None))


def agg(rows, tag, backend):
    b = [r for r in rows if r["backend_tag"] == tag]
    n = len(b)
    succ = sum(1 for r in b if r["success"] > 0.5)
    first_vals = [r["first_verified_step"] for r in b
                  if r["first_verified_step"] is not None]
    reach_vals = [r["frontier_reach_rate"] for r in b
                  if r["frontier_reach_rate"] is not None]
    return dict(
        backend_tag=tag, backend=backend, n=int(n),
        success_count=int(succ),
        success_rate=(float(succ / n) if n else None),
        mean_spl=mean_of(b, "spl"),
        mean_discovery_auc=mean_of(b, "discovery_auc"),
        first_verified_count=int(len(first_vals)),
        mean_first_verified_step=(float(np.mean(first_vals)) if first_vals else None),
        mean_steps=mean_of(b, "steps"),
        total_steps=total_of(b, "steps"),
        mean_path_length_m=mean_of(b, "path_length_m"),
        total_collisions=total_of(b, "collision_count"),
        mean_collisions=mean_of(b, "collision_count"),
        total_oscillation_steps=total_of(b, "oscillation_steps"),
        mean_oscillation_steps=mean_of(b, "oscillation_steps"),
        total_turn_alternations=total_of(b, "turn_alternations"),
        mean_turn_alternations=mean_of(b, "turn_alternations"),
        total_no_progress_steps=total_of(b, "no_progress_steps"),
        mean_no_progress_steps=mean_of(b, "no_progress_steps"),
        mean_blocked_forward_steps=mean_of(b, "blocked_forward_steps"),
        total_frontier_goals=total_of(b, "frontier_goals"),
        total_frontier_reached=total_of(b, "frontier_target_reached"),
        mean_frontier_reach_rate=(float(np.mean(reach_vals)) if reach_vals else None),
        total_pointnav_resets=total_of(b, "pointnav_resets"),
        total_nav_plans=total_of(b, "nav_plans"),
        total_nav_replans=total_of(b, "nav_replans"),
        total_nav_blacklists=total_of(b, "nav_blacklists"),
        total_nav_blacklist_unfreezes=total_of(b, "nav_blacklist_unfreezes"),
        total_nav_arrivals=total_of(b, "nav_arrivals"),
        total_nav_oscillations=total_of(b, "nav_oscillations"),
        total_nav_stalls=total_of(b, "nav_stalls"),
        total_nav_unreachable=total_of(b, "nav_unreachable"),
        total_nav_actual_collisions=total_of(b, "nav_actual_collisions"),
        total_nav_geometric_scan_cycles=total_of(b, "nav_geometric_scan_cycles"),
        total_nav_geometric_scan_turns=total_of(b, "nav_geometric_scan_turns"),
        total_nav_geometric_escape_turns=total_of(b, "nav_geometric_escape_turns"),
        total_nav_geometric_total_steps=total_of(b, "nav_geometric_total_steps"),
        total_nav_turn_memory_uses=total_of(b, "nav_turn_memory_uses"),
        total_legacy_fallback_steps=total_of(b, "legacy_fallback_steps"),
        mean_scan_step_ms=mean_of(b, "mean_scan_step_ms"),
        mean_scan_worker_step_ms=mean_of(b, "mean_scan_worker_step_ms"),
        mean_scan_map_ms=mean_of(b, "mean_scan_map_ms"),
        mean_scan_plan_ms_requested=mean_of(b, "mean_scan_plan_ms_requested"),
        mean_episode_summary_scan_plan_ms=mean_of(b, "episode_summary_mean_scan_plan_ms"),
        total_scan_plan_calls=total_of(b, "scan_plan_calls"),
        total_scan_plan_requested_steps=total_of(b, "scan_plan_requested_steps"),
        total_scan_timeout_count=total_of(b, "scan_timeout_count"),
        total_scan_plan_timeout_count=total_of(b, "scan_plan_timeout_count"),
        total_scan_ack_timeout_count=total_of(b, "scan_ack_timeout_count"),
        total_scan_unreachable_count=total_of(b, "scan_unreachable_count"),
        total_scan_auto_replan_count=total_of(b, "scan_auto_replan_count"),
        total_scan_worker_error_count=total_of(b, "scan_worker_error_count"),
        mean_cloud_low_points=mean_of(b, "mean_cloud_low_points"),
        median_cloud_low_points=mean_of(b, "median_cloud_low_points"),
        p10_cloud_low_points=mean_of(b, "p10_cloud_low_points"),
        p90_cloud_low_points=mean_of(b, "p90_cloud_low_points"),
        mean_scan_cloud_points=mean_of(b, "mean_scan_cloud_points"),
        mean_lidar_ms=mean_of(b, "episode_mean_lidar_ms"),
        mean_policy_latency_s=mean_of(b, "mean_policy_latency_s"),
        total_seconds=float(sum(float(r["seconds"]) for r in b)),
        mean_seconds=mean_of(b, "seconds"),
    )


PAIRED_METRICS = [
    "success", "spl", "discovery_auc", "steps", "path_length_m",
    "collision_count", "oscillation_steps", "turn_alternations",
    "no_progress_steps", "blocked_forward_steps", "frontier_reach_rate",
    "pointnav_resets", "nav_replans", "nav_blacklists",
    "nav_blacklist_unfreezes", "nav_unreachable", "nav_actual_collisions",
    "nav_geometric_scan_cycles", "nav_geometric_scan_turns",
    "nav_geometric_escape_turns", "nav_geometric_total_steps",
    "scan_plan_calls", "scan_timeout_count", "scan_plan_timeout_count",
    "scan_ack_timeout_count", "scan_unreachable_count",
    "scan_auto_replan_count", "mean_scan_step_ms", "mean_lidar_ms",
    "mean_cloud_low_points", "legacy_fallback_steps",
    "mean_policy_latency_s",
]


def paired_compare(rows, base_tag, other_tag, n_boot=2000, seed=100):
    by = {}
    for r in rows:
        by.setdefault(r["backend_tag"], {})[int(r["task"])] = r
    tasks = sorted(by[base_tag].keys())
    rng = np.random.default_rng(seed)
    out = []
    for m in PAIRED_METRICS:
        diffs, bases, others = [], [], []
        scenes_diffs = {}
        for t in tasks:
            if t not in by.get(other_tag, {}):
                continue
            a = by[base_tag][t].get(m)
            b = by[other_tag][t].get(m)
            if a is None or b is None:
                continue
            a, b = float(a), float(b)
            if not np.isfinite(a) or not np.isfinite(b):
                continue
            d = b - a
            diffs.append(d)
            bases.append(a)
            others.append(b)
            scenes_diffs.setdefault(by[base_tag][t]["scene"], []).append(d)
        if not diffs:
            continue
        arr = np.asarray(diffs, float)
        scene_names = sorted(scenes_diffs)
        scene_means = np.array([np.mean(scenes_diffs[s]) for s in scene_names])
        idx = rng.integers(0, len(scene_means), size=(n_boot, len(scene_means)))
        boot = scene_means[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out.append(dict(
            metric=m, contrast=f"{other_tag}-{base_tag}", n=int(len(arr)),
            mean_base=float(np.mean(bases)),
            mean_other=float(np.mean(others)),
            mean_diff=float(arr.mean()), median_diff=float(np.median(arr)),
            wins=int(np.sum(arr > 1e-9)), ties=int(np.sum(np.abs(arr) <= 1e-9)),
            losses=int(np.sum(arr < -1e-9)),
            n_scenes=int(len(scene_means)),
            scenes=";".join(scene_names),
            ci_low=float(lo), ci_high=float(hi),
        ))
    return out


def write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        keys = []
        for r in rows:
            for k in r.keys():
                if k not in keys:
                    keys.append(k)
        fieldnames = keys
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows([{k: r.get(k) for k in fieldnames} for r in rows])


def cloud_low_relationship(run_dir, task, scene, target, success, steps,
                           collision_count, mean_scan_step_ms, max_scan_step_ms):
    """Per-episode and step-level N2-L cloud_low_points relation stats."""
    records = [json.loads(line) for line in
               (run_dir / "telemetry.jsonl").read_text().splitlines()]
    ep = json.loads((run_dir / "episode.json").read_text())
    ns = ep.get("nav_summary") or {}
    rows = []
    for r in records:
        nav = r.get("nav") or {}
        if "cloud_low_points" not in nav:
            continue
        lp = float(nav.get("cloud_low_points", 0.0))
        status = str(nav.get("status", ""))
        geom = status.startswith("geometric_")
        timeout_flag = bool(nav.get("scan_plan_timeout") or nav.get("scan_ack_timeout"))
        replanned = bool(nav.get("replanned"))
        rows.append(dict(
            step=int(r.get("step", 0)), mode=r.get("mode"),
            cloud_low_points=lp,
            cloud_points=float(nav.get("scan_cloud_points", 0.0)),
            geometric=bool(geom), timeout_flag=timeout_flag,
            replanned=replanned,
            scan_step_ms=float(nav.get("scan_step_ms", 0.0)),
            action=int(r.get("action", -1)),
            collision=bool(r.get("collision", False)),
        ))
    if not rows:
        return None, None
    low = np.array([x["cloud_low_points"] for x in rows], float)
    med = float(np.median(low))
    mean_low = float(np.mean(low))
    geom_steps = int(sum(1 for x in rows if x["geometric"]))
    timeout_flags = int(sum(1 for x in rows if x["timeout_flag"]))
    replan_flags = int(sum(1 for x in rows if x["replanned"]))
    low_mask = low <= med
    high_mask = ~low_mask
    def frac(mask, key):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return None
        return float(np.mean([1.0 if rows[i][key] else 0.0 for i in idx]))
    def mean_key(mask, key):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return None
        return float(np.mean([rows[i][key] for i in idx]))
    timeout_count = int(ns.get("scan_timeout_count", 0) or 0)
    unreachable_count = int(ns.get("scan_unreachable_count", 0) or 0)
    plan_calls = int(ns.get("scan_plan_calls", 0) or 0)
    geom_scan_turns = int(ns.get("geometric_scan_turns", 0) or 0)
    geom_escape_turns = int(ns.get("geometric_escape_turns", 0) or 0)
    geom_total = geom_scan_turns + geom_escape_turns
    per_task = dict(
        task=int(task), scene=scene, target=target, success=float(success),
        steps=int(steps), collision_count=int(collision_count),
        valid_cloud_steps=int(len(rows)),
        mean_cloud_low_points=mean_low,
        median_cloud_low_points=med,
        p10_cloud_low_points=float(np.percentile(low, 10)),
        p90_cloud_low_points=float(np.percentile(low, 90)),
        mean_scan_cloud_points=float(np.mean([x["cloud_points"] for x in rows])),
        geom_steps_telemetry=geom_steps,
        geom_cycles=int(ns.get("geometric_scan_cycles", 0) or 0),
        geom_scan_turns=geom_scan_turns,
        geom_escape_turns=geom_escape_turns,
        geom_total_steps=geom_total,
        geom_fraction=(float(geom_total / steps) if steps else None),
        scan_plan_calls=plan_calls,
        scan_timeout_count=timeout_count,
        scan_unreachable_count=unreachable_count,
        timeout_per_plan_call=(float(timeout_count / plan_calls) if plan_calls else None),
        unreachable_per_plan_call=(float(unreachable_count / plan_calls) if plan_calls else None),
        geom_steps_per_step=(float(geom_total / steps) if steps else None),
        mean_scan_step_ms=mean_scan_step_ms,
        max_scan_step_ms=max_scan_step_ms,
        low_half_geom_fraction=frac(low_mask, "geometric"),
        high_half_geom_fraction=frac(high_mask, "geometric"),
        low_half_timeout_flag_rate=frac(low_mask, "timeout_flag"),
        high_half_timeout_flag_rate=frac(high_mask, "timeout_flag"),
        low_half_replan_flag_rate=frac(low_mask, "replanned"),
        high_half_replan_flag_rate=frac(high_mask, "replanned"),
        low_half_mean_scan_step_ms=mean_key(low_mask, "scan_step_ms"),
        high_half_mean_scan_step_ms=mean_key(high_mask, "scan_step_ms"),
        low_half_mean_cloud_points=mean_key(low_mask, "cloud_points"),
        high_half_mean_cloud_points=mean_key(high_mask, "cloud_points"),
    )
    return per_task, dict(
        task=int(task), low=low, geometric=np.array([x["geometric"] for x in rows]),
        timeout=np.array([x["timeout_flag"] for x in rows]),
        replanned=np.array([x["replanned"] for x in rows]),
        scan_step_ms=np.array([x["scan_step_ms"] for x in rows]),
        cloud_points=np.array([x["cloud_points"] for x in rows]),
        mode=np.array([str(x["mode"]) for x in rows]),
        low_points=low,
    )


def _corr(a, b):
    if len(a) < 2 or len(b) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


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
    segments_n2l = {}
    for t in manifest["tasks"]:
        task = int(t["task"])
        for tag, backend in TAGS:
            run_dir = runs_dir / tag / f"task_{task:02d}"
            if not (run_dir / "episode.json").exists():
                print("MISSING", tag, backend, task, run_dir)
                continue
            row, segs = analyze_run(run_dir, task, tag, backend, int(manifest["budget"]))
            rows.append(row)
            if tag == "N2L":
                segments_n2l[str(task)] = segs
    expected = len(TAGS) * len(manifest["tasks"])
    if len(rows) != expected:
        raise SystemExit(f"Incomplete four-way runs: {len(rows)} != {expected}")
    rows.sort(key=lambda r: (r["task"], r["backend_tag"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "episodes_fourway.csv", rows)
    summary = [agg(rows, tag, backend) for tag, backend in TAGS]
    write_csv(out_dir / "metrics_fourway.csv", summary)
    p_n2l_n2 = paired_compare(rows, base_tag="N2", other_tag="N2L")
    p_n2l_n1 = paired_compare(rows, base_tag="N1", other_tag="N2L")
    p_n2l_n0 = paired_compare(rows, base_tag="N0", other_tag="N2L")
    write_csv(out_dir / "paired_n2l_vs_n2.csv", p_n2l_n2)
    write_csv(out_dir / "paired_n2l_vs_n1.csv", p_n2l_n1)
    write_csv(out_dir / "paired_n2l_vs_n0.csv", p_n2l_n0)

    # Per-scene summary
    scene_rows = []
    for scene in sorted({r["scene"] for r in rows}):
        for tag, backend in TAGS:
            sr = [r for r in rows if r["scene"] == scene and r["backend_tag"] == tag]
            if not sr:
                continue
            rr = [r["frontier_reach_rate"] for r in sr
                  if r["frontier_reach_rate"] is not None]
            scene_rows.append(dict(
                scene=scene, backend_tag=tag, backend=backend, n=len(sr),
                success=float(np.mean([r["success"] for r in sr])),
                spl=float(np.mean([r["spl"] for r in sr])),
                discovery_auc=float(np.mean([r["discovery_auc"] for r in sr])),
                steps=float(np.mean([r["steps"] for r in sr])),
                collision_count=int(sum(r["collision_count"] for r in sr)),
                oscillation_steps=int(sum(r["oscillation_steps"] for r in sr)),
                no_progress_steps=int(sum(r["no_progress_steps"] for r in sr)),
                frontier_reach_rate=(float(np.mean(rr)) if rr else None),
                mean_scan_step_ms=(float(np.mean([
                    r["mean_scan_step_ms"] for r in sr
                    if r["mean_scan_step_ms"] is not None]))
                    if tag in ("N2", "N2L") else None),
                mean_cloud_low_points=(float(np.mean([
                    r["mean_cloud_low_points"] for r in sr
                    if r["mean_cloud_low_points"] is not None]))
                    if tag == "N2L" else None),
            ))
    write_csv(out_dir / "scene_summary_fourway.csv", scene_rows)
    (out_dir / "frontier_segments_n2l.json").write_text(json.dumps(
        segments_n2l, indent=2,
        default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))

    # LiDAR low-point diagnostics (N2-L only; frozen N2 telemetry predates field)
    rel_rows = []
    step_data = []
    for r in rows:
        if r["backend_tag"] != "N2L":
            continue
        run_dir = runs_dir / "N2L" / f"task_{int(r['task']):02d}"
        per_task, steps = cloud_low_relationship(
            run_dir, r["task"], r["scene"], r["target"], r["success"],
            r["steps"], r["collision_count"], r["mean_scan_step_ms"],
            r["max_scan_step_ms"])
        if per_task is not None:
            rel_rows.append(per_task)
            step_data.append(steps)
    if rel_rows:
        write_csv(out_dir / "cloud_low_points_relationships.csv", rel_rows)
    if step_data:
        all_low = np.concatenate([d["low_points"] for d in step_data])
        all_geom = np.concatenate([d["geometric"] for d in step_data])
        all_timeout = np.concatenate([d["timeout"] for d in step_data])
        all_replan = np.concatenate([d["replanned"] for d in step_data])
        all_ms = np.concatenate([d["scan_step_ms"] for d in step_data])
        all_cloud = np.concatenate([d["cloud_points"] for d in step_data])
        low_mask = all_low <= np.median(all_low)
        high_mask = ~low_mask
        ep_means = np.array([r["mean_cloud_low_points"] for r in rel_rows])
        ep_geom = np.array([r["geom_fraction"] for r in rel_rows])
        ep_timeout = np.array([r["timeout_per_plan_call"] for r in rel_rows
                               if r["timeout_per_plan_call"] is not None])
        ep_low_for_timeout = np.array([
            r["mean_cloud_low_points"] for r in rel_rows
            if r["timeout_per_plan_call"] is not None])
        ep_unreach = np.array([r["unreachable_per_plan_call"] for r in rel_rows
                               if r["unreachable_per_plan_call"] is not None])
        summary_rel = dict(
            note=("cloud_low_points was added for N2-L; frozen N2 RGB-D telemetry does not "
                  "contain it, so low-point relation statistics use N2-L only."),
            n2l_total_steps=int(len(all_low)),
            n2l_mean_cloud_low_points=float(np.mean(all_low)),
            n2l_median_cloud_low_points=float(np.median(all_low)),
            n2l_total_geometric_steps=int(np.sum(all_geom)),
            n2l_total_timeout_flags=int(np.sum(all_timeout)),
            n2l_total_replan_flags=int(np.sum(all_replan)),
            low_half_mask_n=int(np.sum(low_mask)),
            high_half_mask_n=int(np.sum(high_mask)),
            low_half_geom_fraction=float(np.mean(all_geom[low_mask])) if np.any(low_mask) else None,
            high_half_geom_fraction=float(np.mean(all_geom[high_mask])) if np.any(high_mask) else None,
            low_half_timeout_flag_rate=float(np.mean(all_timeout[low_mask])) if np.any(low_mask) else None,
            high_half_timeout_flag_rate=float(np.mean(all_timeout[high_mask])) if np.any(high_mask) else None,
            low_half_replan_flag_rate=float(np.mean(all_replan[low_mask])) if np.any(low_mask) else None,
            high_half_replan_flag_rate=float(np.mean(all_replan[high_mask])) if np.any(high_mask) else None,
            low_half_mean_scan_step_ms=float(np.mean(all_ms[low_mask])) if np.any(low_mask) else None,
            high_half_mean_scan_step_ms=float(np.mean(all_ms[high_mask])) if np.any(high_mask) else None,
            low_half_mean_cloud_points=float(np.mean(all_cloud[low_mask])) if np.any(low_mask) else None,
            high_half_mean_cloud_points=float(np.mean(all_cloud[high_mask])) if np.any(high_mask) else None,
            step_corr_low_points_vs_scan_step_ms=_corr(all_low, all_ms),
            step_corr_low_points_vs_cloud_points=_corr(all_low, all_cloud),
            episode_corr_mean_low_points_vs_geom_fraction=_corr(ep_means, ep_geom),
            episode_corr_mean_low_points_vs_timeout_per_plan_call=(
                _corr(ep_low_for_timeout, ep_timeout) if len(ep_timeout) == len(ep_low_for_timeout) else None),
            episode_corr_mean_low_points_vs_unreachable_per_plan_call=(
                _corr(ep_low_for_timeout, ep_unreach) if len(ep_unreach) == len(ep_low_for_timeout) else None),
        )
        (out_dir / "cloud_low_points_relationships.json").write_text(
            json.dumps(dict(summary=summary_rel, per_task=rel_rows), indent=2))
    else:
        summary_rel = None
    print(json.dumps(dict(metrics=summary, paired_n2l_vs_n2=p_n2l_n2,
                          paired_n2l_vs_n1=p_n2l_n1,
                          cloud_low_relationship=summary_rel), indent=2))


if __name__ == "__main__":
    main()
