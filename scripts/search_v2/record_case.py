#!/usr/bin/env python3
"""Run one frozen task as a real closed-loop video case and copy verified MP4."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "results/search_v2"
RUNTIME = ROOT / "runtime/search_v2"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/search_v2"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--stage", required=True)  # normal or multi_main
    ap.add_argument("--group", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--cuda", default="0")
    ap.add_argument("--copy-to", required=True)
    args = ap.parse_args()
    src = (ROOT / args.source).resolve() if not os.path.isabs(args.source) else Path(args.source)
    data = json.loads(gzip.decompress(src.read_bytes()))
    ep = data["episodes"][args.index]
    result = dict(data)
    result["episodes"] = [ep]
    case_dir = RUNTIME / "case_fixtures"
    case_dir.mkdir(parents=True, exist_ok=True)
    fixture = case_dir / f"hm3d_case_{args.name}.json.gz"
    if fixture.exists():
        raise SystemExit(f"Refusing to overwrite case fixture {fixture}")
    blob = gzip.compress(json.dumps(result).encode(), mtime=0)
    fixture.write_bytes(blob)
    meta = dict(name=args.name, source=str(src.relative_to(ROOT)), fixture_index=args.index,
                source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                scene=ep["scene_id"], target=ep.get("object_category"),
                start_position=ep.get("start_position"),
                fixture=str(fixture.relative_to(ROOT)),
                fixture_sha256=hashlib.sha256(blob).hexdigest())
    (case_dir / f"hm3d_case_{args.name}.json").write_text(json.dumps(meta, indent=2))
    stage_out = args.stage
    label = f"case_{args.name}"
    cmd = [sys.executable, "-u", str(ROOT / "scripts/run_search_v2.py"),
           "--stage", stage_out, "--groups", args.group, "--fixture", str(fixture),
           "--count", "1", "--label", label, "--video", "all", "--cuda", args.cuda]
    if args.max_steps is not None:
        cmd += ["--max-steps", str(args.max_steps)]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    log = RUNTIME / f"case_{args.name}.log"
    print("RECORD_CASE_START", args.name, args.stage, args.group, args.index, flush=True)
    with log.open("w") as f:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"case record failed; inspect {log}")
    out_dir = RUNTIME / f"{stage_out}_{label}" / args.group
    if args.stage in ("multi_main", "multi_holdout"):
        out_dir = RUNTIME / f"{stage_out}_{label}" / args.group
    import cv2
    mp4s = sorted((out_dir / "video").glob("*.mp4"))
    if len(mp4s) != 1:
        raise SystemExit(f"expected one MP4, found {mp4s}")
    src_mp4 = mp4s[0]
    ep_record = json.loads((out_dir / "episodes.jsonl").read_text().splitlines()[0])
    cap = cv2.VideoCapture(str(src_mp4))
    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
    cap.release()
    if frames != int(ep_record["episode_steps"]):
        raise SystemExit(f"video decode mismatch {frames} vs {ep_record['episode_steps']}")
    dest = ART / args.copy_to
    if dest.exists():
        raise SystemExit(f"refusing overwrite {dest}")
    shutil.copyfile(src_mp4, dest)
    meta.update(episode_steps=int(ep_record["episode_steps"]),
                success=float(ep_record.get("success", 0)),
                spl=float(ep_record.get("spl", 0)),
                path_length_m=float(ep_record.get("path_length", 0)),
                actions_sha256=hashlib.sha256(json.dumps(ep_record.get("actions", [])).encode()).hexdigest(),
                frames_decoded=frames, mp4=str(dest.relative_to(ROOT)),
                run_dir=str(out_dir.relative_to(ROOT)),
                mp4_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    (ART / (Path(args.copy_to).stem + "_meta.json")).write_text(json.dumps(meta, indent=2))
    print("RECORD_CASE_DONE", args.name, frames, "frames", "->", dest, flush=True)


if __name__ == "__main__":
    main()
