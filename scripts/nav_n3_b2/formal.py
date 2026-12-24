"""Freeze N3-B2 manifest and run the 12 frozen episodes (no historical writes)."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from navdata_b2 import (
    ROOT, B2_BASE, B2_DEST, manifest, tasks, fixture, cfgfile, read, sha,
    path,
)
from vlfm.navigation.discrete import Params
from vlfm.navigation.discrete_b2 import (
    EXPLORE_COOLDOWN, APPROACH_RELAX_FACTOR, TARGET_COOLDOWN,
    LOCAL_STALL_STEPS, LOCAL_STALL_IMPROVEMENT_M, SELF_COLLISION_DISP_M,
    PARTIAL_COLLISION_SHORTFALL_M, PLANNER_SAFETY_MARGIN_M,
)


def freeze():
    files = [
        Path("vlfm/navigation/discrete_b2.py"),
        Path("vlfm/navigation/discrete.py"),
        Path("vlfm/navigation/discrete.cpp"),
        Path("vlfm/navigation/goal_resolver.py"),
        Path("vlfm/policy/base_objectnav_policy.py"),
        Path("vlfm/policy/itm_policy.py"),
        Path("scripts/nav_backend/live.py"),
        Path("scripts/nav_n3_b2/runner.py"),
        Path("scripts/nav_n3_b2/navdata_b2.py"),
        Path("scripts/run_n3_b2.sh"),
        Path("test/navigation/test_discrete_b2.py"),
    ]
    hist_files = [
        Path("results/nav_backend_n3/manifest_n3.json"),
        Path("results/nav_backend_n3/README.md"),
        Path("results/nav_backend_n3/episodes.csv"),
        Path("results/nav_backend_n3/metrics.csv"),
        Path("results/nav_backend_n3/frontier_reach_audit.csv"),
        Path("results/nav_backend_n3/video_index.csv"),
    ]
    # Hash every historical N3-B/N1c/N0 formal episode artifact to prove no
    # archived run is modified while producing B2.
    for g in ["N0", "N1c", "N3_full"]:
        root = (ROOT / "runtime/nav_backend/runs") if g == "N0" else (
            ROOT / "runtime/nav_n3/runs")
        for i in tasks:
            p = root / g / f"task_{i:02d}" / "episode.json"
            if p.exists():
                hist_files.append(p)
    spec = dict(
        tag="N3_B2",
        experiment="N3-B2 fixed Discrete Action-Space Planner + Explore Resolver + Local Horizon",
        seed=int(manifest["seed"]),
        budget=int(manifest["budget"]),
        tasks=manifest["tasks"],
        fixture_hash=sha(fixture),
        config_hash=sha(cfgfile),
        history=["N0", "N1c", "N3_full"],
        reference_manifest=str(Path("results/nav_backend_n3/manifest_n3.json")),
        reference_manifest_sha256=sha(ROOT / "results/nav_backend_n3/manifest_n3.json"),
        planner=replace(Params.load(__import__("omegaconf").OmegaConf.load(cfgfile)),
                        cooldown=EXPLORE_COOLDOWN).to_dict(),
        extra_planner=dict(
            explore_cooldown=EXPLORE_COOLDOWN,
            approach_relax_factor=APPROACH_RELAX_FACTOR,
            target_cooldown=TARGET_COOLDOWN,
            local_stall_steps=LOCAL_STALL_STEPS,
            local_stall_improvement_m=LOCAL_STALL_IMPROVEMENT_M,
            self_collision_disp_m=SELF_COLLISION_DISP_M,
            partial_collision_shortfall_m=PARTIAL_COLLISION_SHORTFALL_M,
            planner_safety_margin_m=PLANNER_SAFETY_MARGIN_M,
            inflation_kernel="9x9 octagonal full-radius kernel (4-cell cardinal 0.20 m incl. 0.02 m margin; corners trimmed)",
            collision_block_radius_cells="ceil((agent_radius+0) * 20) = 4 cells (0.20 m), full robot-radius block",
            surface_safety_height_band=[0.10, "pc.min_obstacle_height"],
            surface_safety_subsample_stride=2,
            navigate_stop="Navigate only, within frozen 0.9 m radius AND currently valid ObjectApproach goal set",
            explore_stop="never (Local Horizon staging fallback then geometry-only safe fallback)",
            explore_no_solution="blacklist 50-step cooldown -> switch -> unfreeze shortest + relaxed approach once -> Local Horizon staging goal",
            navigate_no_solution="Local Horizon Approach; unconfirmed target never STOP; local-horizon stall abandons target with 60-step cooldown",
        ),
        stop=float(manifest.get("stop", 0.9)),
        approach_radius=0.25,
        thresholds=[0.25, 0.50, 0.75],
        code={str(p): sha(ROOT / p) for p in files},
        historical={(str(p) if not p.is_absolute() else str(p.relative_to(ROOT))): sha(p if p.is_absolute() else ROOT / p) for p in hist_files},
        revision=subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
    )
    B2_DEST.mkdir(parents=True, exist_ok=True)
    out = B2_DEST / "manifest_n3b2.json"
    if out.exists():
        assert read(out) == spec, "manifest_n3b2 frozen but current code differs"
    else:
        out.write_text(json.dumps(spec, indent=2))
    return spec


def one(i):
    p = path("N3_B2", i)
    if (p / "complete").exists():
        return 0
    log = B2_BASE / "logs" / f"N3_B2_{i}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as out:
        rc = subprocess.call(
            ["bash", "scripts/run_n3_b2.sh", "runner", "N3_B2", str(i),
             "formal", "500"], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
    print("EXIT", i, rc, flush=True)
    return rc


if __name__ == "__main__":
    freeze()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, tasks))
    print("DONE", results)
