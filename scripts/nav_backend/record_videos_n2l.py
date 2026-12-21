#!/usr/bin/env python3
"""Record real closed-loop N2 (SCAN RGB-D) vs N2-L (SCAN LiDAR) videos.

Reuses the already recorded N2 panels (asserting their action SHA-256 matches
the frozen N2 formal runs), records fresh N2-L panels, asserts every recorded
action hash matches its formal run, and composes side-by-side MP4s via
compose_videos.compose.  Never overwrites frozen N0/N1/N2 videos.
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
    tag = {"scan_planner": "N2", "scan_planner_lidar": "N2L"}[backend]
    log = ROOT / "runtime/nav_backend/video_runs_n2l" / f"{tag}_task_{int(task):02d}.log"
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
    ap.add_argument("--n2-video-runs",
                    default=str(ROOT / "runtime/nav_backend/video_runs_n2"))
    ap.add_argument("--n2l-video-runs",
                    default=str(ROOT / "runtime/nav_backend/video_runs_n2l"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/nav_backend/videos"))
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n2r = Path(args.n2_video_runs)
    n2lr = Path(args.n2l_video_runs)
    for task in args.tasks:
        task = int(task)
        meta_task = next(t for t in manifest["tasks"] if int(t["task"]) == task)
        # N2 panel: reuse existing real closed-loop recording if present.
        n2_out = n2r / "N2" / f"task_{task:02d}"
        n2_vid = n2r / f"N2_task_{task:02d}.mp4"
        if not ((n2_out / "episode.json").exists() and n2_vid.exists()):
            n2_out = n2lr / "N2" / f"task_{task:02d}"
            n2_vid = n2lr / f"N2_task_{task:02d}.mp4"
            run_live(task, "scan_planner", n2_out, n2_vid, int(manifest["budget"]))
        n2_formal = json.loads(
            (Path(args.formal_runs) / "N2" / f"task_{task:02d}" /
             "episode.json").read_text())
        n2_rec = json.loads((n2_out / "episode.json").read_text())
        if n2_formal["actions_sha256"] != n2_rec["actions_sha256"]:
            raise SystemExit(
                f"N2 panel actions differ from formal task {task}: "
                f"{n2_rec['actions_sha256']} vs {n2_formal['actions_sha256']}")

        n2l_out = n2lr / "N2L" / f"task_{task:02d}"
        n2l_vid = n2lr / f"N2L_task_{task:02d}.mp4"
        run_live(task, "scan_planner_lidar", n2l_out, n2l_vid,
                 int(manifest["budget"]))
        n2l_formal = json.loads(
            (Path(args.formal_runs) / "N2L" / f"task_{task:02d}" /
             "episode.json").read_text())
        n2l_rec = json.loads((n2l_out / "episode.json").read_text())
        if n2l_formal["actions_sha256"] != n2l_rec["actions_sha256"]:
            raise SystemExit(
                f"N2L panel actions differ from formal task {task}: "
                f"{n2l_rec['actions_sha256']} vs {n2l_formal['actions_sha256']}")

        comparison = out_dir / f"task_{task:02d}_compare_n2_n2l.mp4"
        if comparison.exists():
            raise SystemExit(f"Refusing to overwrite {comparison}")
        title = (f"Task {task} {meta_task['scene_name']} {meta_task['target']} | "
                 f"N2 SCAN RGB-D (left) vs N2-L SCAN LiDAR (right)")
        frames = compose(n2_vid, n2l_vid, comparison, title=title)
        decoded = decode_check(comparison)
        if decoded != frames:
            raise SystemExit(f"decode mismatch {decoded} != {frames}")
        meta = dict(
            task=task, scene=meta_task["scene_name"], target=meta_task["target"],
            comparison_video=str(comparison.relative_to(ROOT)),
            comparison_frames=int(frames), comparison_decoded_frames=int(decoded),
            comparison_sha256=sha(comparison),
            n2_video=str(Path(n2_vid).resolve().relative_to(ROOT)),
            n2l_video=str(Path(n2l_vid).resolve().relative_to(ROOT)),
            n2_run=str(Path(n2_out).resolve().relative_to(ROOT)),
            n2l_run=str(Path(n2l_out).resolve().relative_to(ROOT)),
            n2_actions_sha256=n2_formal["actions_sha256"],
            n2l_actions_sha256=n2l_formal["actions_sha256"],
            n2_steps=n2_formal["steps"], n2l_steps=n2l_formal["steps"],
            n2_success=n2_formal["success"], n2l_success=n2l_formal["success"],
            n2_spl=n2_formal["spl"], n2l_spl=n2l_formal["spl"],
            n2_collisions=n2_formal["collision_count"],
            n2l_collisions=n2l_formal["collision_count"],
        )
        (out_dir / f"task_{task:02d}_meta_n2_n2l.json").write_text(
            json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
