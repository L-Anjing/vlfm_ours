#!/usr/bin/env python3
"""Archive detailed raw logs/verification records without cluttering results/search_v2."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "runtime/search_v2"
ART = ROOT / "results/search_v2"
ARCHIVES = ROOT / "archives"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ARCHIVES / "search_v2.zip"))
    args = ap.parse_args()
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"Refusing to overwrite archive {out}")
    skip_dirs = {"video_cases", "__pycache__"}
    files = []
    for p in sorted(RUNTIME.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(RUNTIME)
        if any(part in skip_dirs for part in rel.parts):
            continue
        # Keep raw JSONL/logs/verification caches, but not duplicate rendered
        # videos/images (the concise MP4s and PNGs already live in results/).
        if p.suffix.lower() in (".mp4", ".png", ".pyc"):
            continue
        files.append(p)
    # Also include offline evaluation scripts/configs and hashes for reproducibility.
    extra = [
        ROOT / "scripts/run_search_v2.py",
        ROOT / "scripts/search_v2",
        ROOT / "vlfm/search_v2",
        ROOT / "test/search_v2",
        ART / "experiment_manifest.json",
        ART / "multi_manifest.json",
        ART / "multi_shards",
        ART / "multi_primary_shards",
        ART / "single_shards",
        ART / "README.md",
        ART / "manifest.json",
        ART / "metrics.csv",
        ART / "episodes.csv",
        ART / "multi_metrics.csv",
        ART / "multi_episodes.csv",
        ART / "paired_single.csv",
        ART / "paired_multi.csv",
        ART / "frontier_metrics.csv",
        ART / "evidence_quality.csv",
        ART / "historical_verification.json",
        ART / "discovery.png",
        ART / "repetition.png",
        ART / "evidence.png",
    ]
    for stem in ("win", "win_original", "similar", "loss", "frontier", "multi_instance"):
        for suffix in (".mp4", "_meta.json"):
            p = ART / (stem + suffix)
            if p.exists():
                extra.append(p)
    seen = set(files)
    for item in extra:
        if item.is_dir():
            for p in sorted(item.rglob("*")):
                if p.is_file() and p.suffix != ".pyc" and p not in seen:
                    files.append(p)
                    seen.add(p)
        elif item.exists() and item not in seen:
            files.append(item)
            seen.add(item)
    count = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in files:
            try:
                rel = p.resolve().relative_to(ROOT)
            except Exception:
                continue
            z.write(p, str(rel))
            count += 1
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    meta = dict(path=str(out.relative_to(ROOT)), files=count,
                bytes=out.stat().st_size, sha256=digest)
    (ART / "archive_manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
