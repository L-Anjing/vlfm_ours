#!/usr/bin/env python3
"""Record and compose real closed-loop comparison videos for selected episodes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/nav_backend"))
from compose_videos import compose


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_one(task, backend, out_dir, video_path, max_steps):
    tag = "N0" if backend == "pointnav" else "N1"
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
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        "VLFM_NAV_BACKEND": backend,
    })
    log = ROOT / "runtime/nav_backend/video_runs" / f"{tag}_task_{int(task):02d}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not (out_dir / "episode.json").exists():
        raise RuntimeError(f"video run failed {tag} task {task}; see {log}")
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="+", required=True)
    ap.add_argument("--manifest", default=str(ROOT / "results/nav_backend/manifest.json"))
    ap.add_argument("--formal-runs", default=str(ROOT / "runtime/nav_backend/runs"))
    ap.add_argument("--video-runs", default=str(ROOT / "runtime/nav_backend/video_runs"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/nav_backend/videos"))
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        task = int(task)
        meta_task = next(t for t in manifest["tasks"] if int(t["task"]) == task)
        videos = {}
        runs = {}
        for tag, backend in (("N0", "pointnav"), ("N1", "astar_lookahead")):
            out = Path(args.video_runs) / tag / f"task_{task:02d}"
            vid = Path(args.video_runs) / f"{tag}_task_{task:02d}.mp4"
            run_one(task, backend, out, vid, int(manifest["budget"]))
            formal_ep = json.loads((Path(args.formal_runs) / tag / f"task_{task:02d}" /
                                    "episode.json").read_text())
            rec_ep = json.loads((out / "episode.json").read_text())
            if formal_ep["actions_sha256"] != rec_ep["actions_sha256"]:
                raise SystemExit(
                    f"Recorded actions differ from formal run for {tag} task {task}: "
                    f"{rec_ep['actions_sha256']} vs {formal_ep['actions_sha256']}")
            videos[tag] = str(vid.relative_to(ROOT))
            runs[tag] = str(out.relative_to(ROOT))
        comparison = out_dir / f"task_{task:02d}_compare.mp4"
        if comparison.exists():
            raise SystemExit(f"Refusing to overwrite {comparison}")
        title = (f"Task {task} {meta_task['scene_name']} {meta_task['target']} | "
                 f"N0 PointNav (left) vs N1 A* Lookahead (right)")
        frames = compose(videos["N0"], videos["N1"], comparison, title=title)
        meta = dict(
            task=task, scene=meta_task["scene_name"], target=meta_task["target"],
            comparison_video=str(comparison.relative_to(ROOT)),
            comparison_frames=int(frames),
            comparison_sha256=sha(comparison),
            n0_video=videos["N0"], n1_video=videos["N1"],
            n0_run=runs["N0"], n1_run=runs["N1"],
        )
        for tag in ("N0", "N1"):
            ep = json.loads((Path(args.video_runs) / tag / f"task_{task:02d}" /
                             "episode.json").read_text())
            meta[f"{tag.lower()}_actions_sha256"] = ep["actions_sha256"]
            meta[f"{tag.lower()}_steps"] = ep["steps"]
            meta[f"{tag.lower()}_success"] = ep["success"]
            meta[f"{tag.lower()}_spl"] = ep["spl"]
            meta[f"{tag.lower()}_collisions"] = ep["collision_count"]
        (out_dir / f"task_{task:02d}_meta.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
