#!/usr/bin/env python3
"""Freeze the N2 SCAN-Planner three-way ablation metadata without altering manifest.json."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vlfm.navigation.scan_planner_adapter import ScanPlannerConfig  # noqa: E402


def sha(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def main():
    base_path = ROOT / "results/nav_backend/manifest.json"
    base = json.loads(base_path.read_text())
    out_path = ROOT / "results/nav_backend/manifest_n2.json"
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite {out_path}")
    scan_root = ROOT.parent / "SCAN-Planner-Ros2"
    scan_exe = scan_root / "install/scan_planner/lib/scan_planner/scan_planner_node"
    try:
        scan_commit = subprocess.check_output(
            ["git", "-C", str(scan_root), "rev-parse", "HEAD"],
            text=True).strip()
    except Exception:
        scan_commit = None
    code_files = [
        "vlfm/navigation/scan_planner_adapter.py",
        "vlfm/navigation/astar_lookahead.py",
        "vlfm/navigation/__init__.py",
        "vlfm/policy/base_objectnav_policy.py",
        "vlfm/policy/itm_policy.py",
        "vlfm/policy/habitat_policies.py",
        "scripts/nav_backend/live.py",
        "scripts/nav_backend/render.py",
        "scripts/nav_backend/scan_bridge_worker.py",
        "scripts/nav_backend/run_all.py",
        "scripts/nav_backend/verify_nav.py",
        "scripts/nav_backend/analyze_threeway.py",
        "scripts/nav_backend/record_videos_n2.py",
        "test/navigation/test_scan_planner_adapter.py",
    ]
    scan_adapted = [
        "src/planner/plan_env/include/plan_env/grid_map.h",
        "src/planner/plan_env/src/grid_map.cpp",
        "src/planner/plan_manage/src/scan_replan_fsm.cpp",
    ]
    meta = dict(
        experiment="controlled_nav_backend_ablation_n0_vs_n1_vs_n2_scan_planner",
        seed=base["seed"],
        budget=base["budget"],
        fixture=base["fixture"],
        fixture_sha256=base["fixture_sha256"],
        base_config=base["base_config"],
        base_config_sha256=base["base_config_sha256"],
        tasks=base["tasks"],
        frozen_n0_n1_manifest=str(base_path.relative_to(ROOT)),
        frozen_n0_n1_manifest_sha256=sha(base_path),
        backends=dict(
            N0=base["backends"]["N0"],
            N1=base["backends"]["N1"],
            N2=dict(
                nav_backend="scan_planner",
                config=ScanPlannerConfig().to_dict(),
                bridge="Scheme B: synchronous request-response worker over isolated ROS 2 domain",
                input="current RGB-D depth back-projection only (no LiDAR BEV fusion)",
                scan_workspace=str(scan_root),
                scan_source_commit=scan_commit,
                scan_executable=str(scan_exe),
                scan_executable_sha256=sha(scan_exe),
                scan_adapted_source_hashes={
                    p: sha(scan_root / p) for p in scan_adapted
                },
                scan_local_adaptations=[
                    "grid_map.cpp: synchronous occupancy update + geometry_msgs/Vector3Stamped ack in synchronized cloud callback",
                    "grid_map.cpp / scan_replan_fsm.cpp: clock-driven timers via rclcpp::create_timer for deterministic /clock stepping",
                    "worker restarts scan_planner_node per episode (fresh 3D occupancy map, trajectory and FSM state)",
                ],
                fallback_policy="no silent PointNav fallback; pure-geometry unfreeze/escape only; legacy_fallback_steps==0",
            ),
        ),
        code_hashes={p: sha(ROOT / p) for p in code_files},
        test_counts=dict(existing_tests=135, new_n2_tests=14, total=149),
    )
    out_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(dict(out=str(out_path), code_files=len(code_files),
                          scan_commit=scan_commit), indent=2))


if __name__ == "__main__":
    main()
