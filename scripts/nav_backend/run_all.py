#!/usr/bin/env python3
"""Run all frozen tasks for N0 (PointNav), N1 (A* lookahead) and N2 (SCAN)."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runtime/nav_backend/runs"


def run_one(task, backend, max_steps, video_out=None):
    tag = {"pointnav": "N0", "astar_lookahead": "N1",
           "scan_planner": "N2", "scan_planner_lidar": "N2L"}[backend]
    out = RUNS / tag / f"task_{int(task):02d}"
    if (out / "episode.json").exists():
        print("REUSE", tag, task, flush=True)
        return (tag, task, "reuse")
    if out.exists():
        raise RuntimeError(f"Refusing to overwrite partial run {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(ROOT / "scripts/nav_backend/live.py"),
           "--task", str(int(task)), "--backend", backend,
           "--out", str(out), "--max-steps", str(int(max_steps))]
    if video_out:
        cmd += ["--video-out", str(video_out)]
    env = os.environ.copy()
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT),
        "CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES", "0"),
        "MPLCONFIGDIR": str(ROOT / "runtime/matplotlib"),
        "MAGNUM_LOG": "quiet", "HABITAT_SIM_LOG": "quiet",
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        "VLFM_NAV_BACKEND": backend,
    })
    log = RUNS.parent / "logs" / f"{tag}_task_{int(task):02d}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log.open("w") as f:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not (out / "episode.json").exists():
        raise RuntimeError(f"Run failed {tag} task {task}; inspect {log}")
    print("DONE", tag, task, round(time.time() - t0, 1), "s", flush=True)
    return (tag, task, "done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "results/nav_backend/manifest.json"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tasks", nargs="*", type=int)
    ap.add_argument("--backends", nargs="+", choices=["N0", "N1", "N2", "N2L"],
                    default=["N0", "N1"])
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    tasks = args.tasks if args.tasks else [int(t["task"]) for t in manifest["tasks"]]
    jobs = []
    for task in tasks:
        for tag in args.backends:
            backend = {"N0": "pointnav", "N1": "astar_lookahead",
                       "N2": "scan_planner", "N2L": "scan_planner_lidar"}[tag]
            jobs.append((task, backend))
    errors = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = {ex.submit(run_one, t, b, manifest["budget"]): (t, b) for t, b in jobs}
        for fut in as_completed(futs):
            t, b = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                errors.append((t, b, repr(exc)))
                print("ERROR", t, b, repr(exc), flush=True)
    if errors:
        raise SystemExit(f"Failed runs: {errors}")


if __name__ == "__main__":
    main()
