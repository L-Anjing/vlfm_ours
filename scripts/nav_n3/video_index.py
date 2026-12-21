"""Independent full-decode verification and video_index.csv for all N3 deliverables."""
import hashlib
import json
from pathlib import Path

import cv2
import imageio_ffmpeg as ff
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "results/nav_backend_n3"
MP4 = DEST / "MP4"
RUNTIME = ROOT / "runtime/nav_n3"
CHECKED = RUNTIME / "checked"
META = RUNTIME / "products_meta"
HIST = {"N0", "N1", "N2", "N2L"}
GROUPS = ["N0", "N1", "N2", "N2L", "N1c", "N2c", "N2Lc", "N3_A", "N3_full", "N3_C", "N3_raw"]
TASKS = [0, 1, 4, 7, 8, 11, 12, 14, 17, 18, 20, 21]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify(path, expected_frames=None):
    gen = ff.read_frames(str(path), pix_fmt="bgr24", input_params=["-threads", "2"],
                         output_params=["-threads", "1"])
    info = next(gen)
    n = 0
    nonblank = 0
    sample_idx = {0, (expected_frames or 1) // 2, max(0, (expected_frames or 1) - 1)}
    for j, buf in enumerate(gen):
        if j in sample_idx:
            w, h = info["size"]
            img = __import__("numpy").frombuffer(buf, "B").reshape(h, w, 3)
            if float(img.std()) > 5:
                nonblank += 1
        n += 1
    ok = (info.get("codec") == "h264" and "yuv420p" in info.get("pix_fmt", "") and
          (expected_frames is None or n == expected_frames) and nonblank >= min(3, max(1, n)))
    return dict(width=int(info["size"][0]), height=int(info["size"][1]),
                frames=n, decoded_frames=n, decode_ok=bool(ok),
                codec=info.get("codec"), pix_fmt=info.get("pix_fmt"))


def run_path(g, i):
    base = (ROOT / "runtime/nav_backend/runs") if g in HIST else (RUNTIME / "runs")
    return base / g / f"task_{i:02d}"


def episodes():
    rows = []
    for g in GROUPS:
        for i in TASKS:
            p = MP4 / g / f"{g}_task{i:02d}.mp4"
            ck = json.loads((CHECKED / f"{g}_task{i:02d}.json").read_text())
            ep = json.loads((run_path(g, i) / "episode.json").read_text())
            if ck["actions"] != ep["actions_sha256"]:
                raise RuntimeError(f"action hash mismatch {g} task {i}")
            if ck["video_sha256"] != sha(p):
                raise RuntimeError(f"video hash changed {g} task {i}")
            v = verify(p, int(ck["frames"]))
            if not v["decode_ok"]:
                raise RuntimeError(f"decode check failed {p}: {v}")
            if (v["width"], v["height"]) != (1600, 900):
                raise RuntimeError(f"unexpected size {p}: {v}")
            rows.append(dict(
                category="single", task=i, methods=g,
                title=f"{g} formal task {i:02d}",
                video=str(p.relative_to(ROOT)), frames=int(ck["frames"]), fps=8,
                width=v["width"], height=v["height"], decode_ok=v["decode_ok"],
                decoded_frames=v["decoded_frames"], codec=v["codec"], pix_fmt=v["pix_fmt"],
                video_sha256=ck["video_sha256"], actions_sha256=ck["actions"],
                source_videos=json.dumps({g: str(p.relative_to(ROOT))}, sort_keys=True),
                source_actions_sha256=json.dumps({g: ep["actions_sha256"]}, sort_keys=True),
                clip_actions_sha256=json.dumps({g: ep["actions_sha256"]}, sort_keys=True),
                clip_start_step=0, clip_end_step=int(ck["frames"]) - 1,
                success=float(ep["success"]), spl=float(ep["spl"]),
                steps=int(ep["steps"]),
                notes="formal closed-loop; action SHA-256 matches episode.json",
            ))
    return rows


def products():
    rows = []
    for meta_path in sorted(META.glob("*.json")):
        m = json.loads(meta_path.read_text())
        p = ROOT / m["video"]
        if not p.exists():
            continue
        v = verify(p, int(m["frames"]))
        if not v["decode_ok"]:
            raise RuntimeError(f"decode check failed {p}: {v}")
        methods = "+".join(s["method"] for s in m["sources"])
        src_videos = {s["method"]: s["source_video"] for s in m["sources"]}
        src_hashes = {s["method"]: s["source_actions_sha256"] for s in m["sources"]}
        clip_hashes = {s["method"]: s["clip_actions_sha256"] for s in m["sources"]}
        rows.append(dict(
            category=m["kind"], task=m["task"], methods=methods,
            title=m["title"], video=m["video"], frames=int(m["frames"]), fps=m["fps"],
            width=v["width"], height=v["height"], decode_ok=v["decode_ok"],
            decoded_frames=v["decoded_frames"], codec=v["codec"], pix_fmt=v["pix_fmt"],
            video_sha256=sha(p), actions_sha256=json.dumps(src_hashes, sort_keys=True),
            source_videos=json.dumps(src_videos, sort_keys=True),
            source_actions_sha256=json.dumps(src_hashes, sort_keys=True),
            clip_actions_sha256=json.dumps(clip_hashes, sort_keys=True),
            clip_start_step=m["clip_start_step"], clip_end_step=m["clip_end_step"],
            success=";".join(f"{s['method']}={int(s['source_success'])}" for s in m["sources"]),
            spl=";".join(f"{s['method']}={s['source_spl']:.3f}" for s in m["sources"]),
            steps=";".join(f"{s['method']}={s['source_steps']}" for s in m["sources"]),
            notes=(" | ".join(m.get("notes") or [])) or m.get("caption", ""),
        ))
    return rows


if __name__ == "__main__":
    rows = episodes() + products()
    df = pd.DataFrame(rows)
    df.to_csv(DEST / "video_index.csv", index=False)
    print("WROTE", DEST / "video_index.csv", len(df))
    print(df.groupby("category").size().to_string())
