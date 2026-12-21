#!/usr/bin/env python3
"""Record real closed-loop N1 vs N2 (SCAN-Planner) comparison videos.

Reuses the frozen N1 formal runs (and existing N1 panel videos for tasks that
already have them) and records fresh N2 panel videos, asserting every recorded
action hash matches its formal run before composing the side-by-side MP4.
Does not overwrite the existing N0-vs-N1 videos.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/nav_backend"))
from compose_videos import compose  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_live(task, backend, out_dir, video_path, max_steps):
    out_dir = Path(out_dir)
    if (out_dir / "episode.json").exists():
        return out_dir
    if out_dir.exists():
        raise RuntimeError(f"Refusing to overwrite partial video run {out_dir}")
    if Path(video_path).exists():
        raise RuntimeError(f"Refusing to overwrite video {video_path}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    Path(video_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(ROOT / "scripts/nav_backend/live.py"),
           "--task", str(int(task)), "--backend", backend,
           "--out", str(out_dir), "--max-steps", str(int(max_steps)),
           "--video-out", str(video_path)]
    env = os.environ.copy()
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT),
        "CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES", "0"),
        "MPLCONFIGDIR": str(ROOT / "runtime/matplotlib"),
        "MAGNUM_LOG": "quiet", "HABITAT_SIM_LOG": "quiet",
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1", "VLFM_NAV_BACKEND": backend,
    })
    tag = "N1" if backend == "astar_lookahead" else "N2"
    log = ROOT / "runtime/nav_backend/video_runs_n2" / f"{tag}_task_{int(task):02d}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f,
                              stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not (out_dir / "episode.json").exists():
        raise RuntimeError(f"video run failed {tag} task {task}; see {log}")
    return out_dir


def decode_check(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="+", default=[4, 7, 8, 18])
    ap.add_argument("--manifest", default=str(ROOT / "results/nav_backend/manifest.json"))
    ap.add_argument("--formal-runs", default=str(ROOT / "runtime/nav_backend/runs"))
    ap.add_argument("--video-runs", default=str(ROOT / "runtime/nav_backend/video_runs_n2"))
    ap.add_argument("--existing-n1-video-runs",
                    default=str(ROOT / "runtime/nav_backend/video_runs"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/nav_backend/videos"))
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vr = Path(args.video_runs)
    for task in args.tasks:
        task = int(task)
        meta_task = next(t for t in manifest["tasks"] if int(t["task"]) == task)
        n1_out = Path(args.existing_n1_video_runs) / "N1" / f"task_{task:02d}"
        n1_vid = Path(args.existing_n1_video_runs) / f"N1_task_{task:02d}.mp4"
        if not ((n1_out / "episode.json").exists() and n1_vid.exists()):
            # Task 07 has no pre-existing N1 video panel: re-run N1 with video.
            n1_out = vr / "N1" / f"task_{task:02d}"
            n1_vid = vr / f"N1_task_{task:02d}.mp4"
            run_live(task, "astar_lookahead", n1_out, n1_vid, int(manifest["budget"]))
        n1_formal = json.loads(
            (Path(args.formal_runs) / "N1" / f"task_{task:02d}" /
             "episode.json").read_text())
        n1_rec = json.loads((n1_out / "episode.json").read_text())
        if n1_formal["actions_sha256"] != n1_rec["actions_sha256"]:
            raise SystemExit(
                f"N1 panel actions differ from formal task {task}: "
                f"{n1_rec['actions_sha256']} vs {n1_formal['actions_sha256']}")

        n2_out = vr / "N2" / f"task_{task:02d}"
        n2_vid = vr / f"N2_task_{task:02d}.mp4"
        run_live(task, "scan_planner", n2_out, n2_vid, int(manifest["budget"]))
        n2_formal = json.loads(
            (Path(args.formal_runs) / "N2" / f"task_{task:02d}" /
             "episode.json").read_text())
        n2_rec = json.loads((n2_out / "episode.json").read_text())
        if n2_formal["actions_sha256"] != n2_rec["actions_sha256"]:
            raise SystemExit(
                f"N2 panel actions differ from formal task {task}: "
                f"{n2_rec['actions_sha256']} vs {n2_formal['actions_sha256']}")

        comparison = out_dir / f"task_{task:02d}_compare_n1_n2.mp4"
        if comparison.exists():
            raise SystemExit(f"Refusing to overwrite {comparison}")
        title = (f"Task {task} {meta_task['scene_name']} {meta_task['target']} | "
                 f"N1 A* Lookahead (left) vs N2 SCAN-Planner (right)")
        frames = compose(n1_vid, n2_vid, comparison, title=title)
        decoded = decode_check(comparison)
        if decoded != frames:
            raise SystemExit(f"decode mismatch {decoded} != {frames}")
        meta = dict(
            task=task, scene=meta_task["scene_name"], target=meta_task["target"],
            comparison_video=str(comparison.relative_to(ROOT)),
            comparison_frames=int(frames), comparison_decoded_frames=int(decoded),
            comparison_sha256=sha(comparison),
            n1_video=str(Path(n1_vid).resolve().relative_to(ROOT)),
            n2_video=str(Path(n2_vid).resolve().relative_to(ROOT)),
            n1_run=str(Path(n1_out).resolve().relative_to(ROOT)),
            n2_run=str(Path(n2_out).resolve().relative_to(ROOT)),
            n1_actions_sha256=n1_formal["actions_sha256"],
            n2_actions_sha256=n2_formal["actions_sha256"],
            n1_steps=n1_formal["steps"], n2_steps=n2_formal["steps"],
            n1_success=n1_formal["success"], n2_success=n2_formal["success"],
            n1_spl=n1_formal["spl"], n2_spl=n2_formal["spl"],
            n1_collisions=n1_formal["collision_count"],
            n2_collisions=n2_formal["collision_count"],
        )
        (out_dir / f"task_{task:02d}_meta_n1_n2.json").write_text(
            json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
