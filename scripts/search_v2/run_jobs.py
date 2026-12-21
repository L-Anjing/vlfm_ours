#!/usr/bin/env python3
"""Parallel shard scheduler with explicit GPU device slots.

Runs the frozen shard partitions through scripts/run_search_v2.py. Completed
shards are reused; partial shards are never overwritten.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "results/search_v2"
RUNTIME = ROOT / "runtime/search_v2"
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--groups", nargs="+", required=True)
    ap.add_argument("--shard-manifest", required=True)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--devices", default="0,1,0,1,0,1,0")
    ap.add_argument("--miss", type=float, default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()
    sm = json.loads(Path(args.shard_manifest).read_text())
    jobs = []
    for group in args.groups:
        for shard in sm["shards"]:
            jobs.append(dict(group=group, shard_id=int(shard["shard_id"]),
                             shard_manifest=str(Path(args.shard_manifest).resolve())))
    device_q = queue.Queue()
    for d in args.devices.split(","):
        device_q.put(d.strip())
    job_q = queue.Queue()
    for j in jobs:
        job_q.put(j)
    log_dir = RUNTIME / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    lock = threading.Lock()

    def worker():
        while True:
            try:
                job = job_q.get_nowait()
            except queue.Empty:
                return
            try:
                device = device_q.get()
            except queue.Empty:
                return
            try:
                stage_dir = args.stage if not args.label else f"{args.stage}_{args.label}"
                out_dir = RUNTIME / stage_dir / f"{job['group']}_s{job['shard_id']}"
                log_path = log_dir / f"{stage_dir}_{job['group']}_s{job['shard_id']}.log"
                cmd = [
                    sys.executable, "-u", str(ROOT / "scripts/run_search_v2.py"),
                    "--stage", args.stage, "--groups", job["group"],
                    "--shard-manifest", job["shard_manifest"], "--shard-id", str(job["shard_id"]),
                    "--cuda", device,
                ]
                if args.miss is not None:
                    cmd += ["--miss", str(args.miss)]
                if args.label:
                    cmd += ["--label", args.label]
                if args.max_steps is not None:
                    cmd += ["--max-steps", str(args.max_steps)]
                if args.video:
                    cmd += ["--video", args.video]
                env = os.environ.copy()
                env["PYTHONPATH"] = str(ROOT)
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                print("SCHED_START", args.stage, job["group"], job["shard_id"], "gpu", device, flush=True)
                with log_path.open("w") as log:
                    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                if proc.returncode != 0:
                    with lock:
                        errors.append((job, proc.returncode, str(log_path)))
                    print("SCHED_FAIL", job, log_path, flush=True)
                else:
                    print("SCHED_DONE", args.stage, job["group"], job["shard_id"], flush=True)
            finally:
                device_q.put(device)
                job_q.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(args.workers, len(jobs)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        print("ERRORS", errors, flush=True)
        raise SystemExit(1)
    print("SCHED_ALL_DONE", args.stage, len(jobs), flush=True)


if __name__ == "__main__":
    main()
