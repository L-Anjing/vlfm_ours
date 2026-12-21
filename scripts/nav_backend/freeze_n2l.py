#!/usr/bin/env python3
"""Freeze N2-L (SCAN LiDAR) four-way evaluation metadata before formal runs."""
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vlfm.navigation.scan_planner_adapter import make_lidar_scan_config  # noqa: E402


def sha(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def main():
    base_path = ROOT / "results/nav_backend/manifest.json"
    base = json.loads(base_path.read_text())
    n2_path = ROOT / "results/nav_backend/manifest_n2.json"
    n2 = json.loads(n2_path.read_text())
    out_path = ROOT / "results/nav_backend/manifest_n2l.json"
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
    try:
        from vlfm.lidar.sensor import Config as LidarConfig
        lidar_sensor_spec = asdict(LidarConfig())
    except Exception:
        lidar_sensor_spec = None
    code_files = [
        "vlfm/navigation/scan_planner_adapter.py",
        "vlfm/navigation/astar_lookahead.py",
        "vlfm/navigation/__init__.py",
        "vlfm/policy/base_objectnav_policy.py",
        "vlfm/policy/itm_policy.py",
        "vlfm/policy/habitat_policies.py",
        "vlfm/lidar/sensor.py",
        "scripts/nav_backend/live.py",
        "scripts/nav_backend/render.py",
        "scripts/nav_backend/scan_bridge_worker.py",
        "scripts/nav_backend/run_all.py",
        "scripts/nav_backend/verify_nav.py",
        "scripts/nav_backend/analyze_fourway.py",
        "scripts/nav_backend/record_videos_n2l.py",
        "test/navigation/test_scan_planner_adapter.py",
        "test/navigation/test_scan_planner_lidar.py",
    ]
    scan_adapted = [
        "src/planner/plan_env/include/plan_env/grid_map.h",
        "src/planner/plan_env/src/grid_map.cpp",
        "src/planner/plan_manage/src/scan_replan_fsm.cpp",
    ]
    meta = dict(
        experiment="controlled_nav_backend_ablation_fourway_n2l_scan_lidar",
        seed=base["seed"],
        budget=base["budget"],
        fixture=base["fixture"],
        fixture_sha256=base["fixture_sha256"],
        base_config=base["base_config"],
        base_config_sha256=base["base_config_sha256"],
        tasks=base["tasks"],
        frozen_n0_n1_manifest=str(base_path.relative_to(ROOT)),
        frozen_n0_n1_manifest_sha256=sha(base_path),
        frozen_n2_manifest=str(n2_path.relative_to(ROOT)),
        frozen_n2_manifest_sha256=sha(n2_path),
        backends=dict(
            N0=base["backends"]["N0"],
            N1=base["backends"]["N1"],
            N2=n2["backends"]["N2"],
            N2L=dict(
                nav_backend="scan_planner_lidar",
                config=make_lidar_scan_config().to_dict(),
                lidar_sensor_source="vlfm/lidar/sensor.py (read-only reuse)",
                lidar_sensor_file_sha256=sha(ROOT / "vlfm/lidar/sensor.py"),
                lidar_sensor_spec=lidar_sensor_spec,
                input=("world-frame MID-360-like simulated LiDAR points only; "
                       "no RGB-D fallback, no PointNav fallback, no LiDAR BEV "
                       "feature fusion into upper frontier/value-map"),
                scan_workspace=str(scan_root),
                scan_source_commit=scan_commit,
                scan_executable=str(scan_exe),
                scan_executable_sha256=sha(scan_exe),
                scan_adapted_source_hashes={
                    p: sha(scan_root / p) for p in scan_adapted
                },
                fallback_policy=("no silent RGB-D/PointNav fallback; pure-geometry "
                                 "unfreeze/scan/open-space recovery"),
            ),
        ),
        code_hashes={p: sha(ROOT / p) for p in code_files},
        test_counts=dict(existing_tests=135, n2_tests=14, n2l_tests=7, total=156),
        notes=[
            "N0/N1/N2 existing runtime/nav_backend/runs and results/nav_backend files are frozen and untouched.",
            "Frozen N2 telemetry predates cloud_low_points; low-point relation statistics use N2-L only.",
            "Model services 12181-12184 reused as-is, never restarted.",
        ],
    )
    out_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(dict(out=str(out_path), code_files=len(code_files),
                          scan_commit=scan_commit), indent=2))


if __name__ == "__main__":
    main()
