#!/usr/bin/env python3
"""Deterministic task shards for parallel evaluation. Task set is unchanged:
shards only partition the already frozen fixture/manifest, preserving global
task indices in shard_spec.json for offline pairing and GT denominators."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "results/search_v2"
FIX_SINGLE = ROOT / "results/fixtures/hm3d_24.json.gz"
FIX_MULTI = ART / "hm3d_multi.json.gz"


def make_set(name, fixture_path, task_indices_groups, shard_size, out_dir, parent_sha):
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(gzip.decompress(fixture_path.read_bytes()))
    spec = dict(
        name=name, parent_fixture=str(fixture_path.relative_to(ROOT)),
        parent_sha256=parent_sha, shard_size=shard_size, shards=[])
    for si, chunk in enumerate(task_indices_groups):
        eps = [data["episodes"][i] for i in chunk]
        # Preserve original episode fields; Habitat loader reindexes locally and
        # shard_spec.task_indices maps local order back to the frozen fixture.
        result = dict(data)
        result["episodes"] = eps
        blob = gzip.compress(json.dumps(result).encode(), mtime=0)
        rel = Path("results/search_v2") / out_dir.name / f"hm3d_{name}_shard{si}.json.gz"
        path = ROOT / rel
        path.write_bytes(blob)
        spec["shards"].append(dict(
            shard_id=si, fixture=str(rel), sha256=hashlib.sha256(blob).hexdigest(),
            task_indices=list(map(int, chunk)), count=len(chunk)))
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(spec, indent=2))
    return spec


def chunks(seq, n):
    return [list(seq[i:i + n]) for i in range(0, len(seq), n)]


def main():
    if (ART / "single_shards/manifest.json").exists() or (ART / "multi_shards/manifest.json").exists():
        raise SystemExit("Shard manifests already exist; refusing to replace")
    # Single fixture: partition all 24 tasks into 4 shards of 6.
    make_set("single", FIX_SINGLE, chunks(list(range(24)), 6),
             6, ART / "single_shards",
             hashlib.sha256(FIX_SINGLE.read_bytes()).hexdigest())
    manifest = json.loads((ART / "multi_manifest.json").read_text())
    main = [e["fixture_index"] for e in manifest["episodes"] if e["split"] == "main"]
    hold = [e["fixture_index"] for e in manifest["episodes"] if e["split"] == "holdout"]
    make_set("main", FIX_MULTI, chunks(main, 6), 6, ART / "multi_shards",
             hashlib.sha256(FIX_MULTI.read_bytes()).hexdigest())
    make_set("holdout", FIX_MULTI, chunks(hold, 3), 3, ART / "multi_holdout_shards",
             hashlib.sha256(FIX_MULTI.read_bytes()).hexdigest())
    print("single shards", len(json.loads((ART / "single_shards/manifest.json").read_text())["shards"]))
    print("multi main shards", len(json.loads((ART / "multi_shards/manifest.json").read_text())["shards"]),
          "holdout shards", len(json.loads((ART / "multi_holdout_shards/manifest.json").read_text())["shards"]))


if __name__ == "__main__":
    main()
