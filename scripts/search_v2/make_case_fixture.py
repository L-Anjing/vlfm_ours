#!/usr/bin/env python3
"""Extract one frozen fixture task for a real closed-loop video/rerun case."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    source = Path(args.source).resolve()
    data = json.loads(gzip.decompress(source.read_bytes()))
    ep = data["episodes"][args.index]
    result = dict(data)
    result["episodes"] = [ep]
    out = Path(args.output)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}")
    blob = gzip.compress(json.dumps(result).encode(), mtime=0)
    out.write_bytes(blob)
    meta = dict(source=str(source.relative_to(ROOT)), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                fixture_index=args.index, scene=ep["scene_id"], target=ep.get("object_category"),
                episode_id=ep.get("episode_id"), start_position=ep.get("start_position"),
                output=str(out.resolve().relative_to(ROOT)),
                output_sha256=hashlib.sha256(blob).hexdigest())
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
