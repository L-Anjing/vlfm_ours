#!/usr/bin/env python3
"""Freeze a compute-bounded primary multi-instance set before formal multi runs.

Primary set: 6 scenes x first 2 fixed starts = 12 tasks (indices into the frozen
24-task multi manifest). Remaining 12 main tasks + 6 holdout tasks stay frozen
as held-out validation tasks. One shard = one task for dynamic parallelism.
"""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "results/search_v2"
FULL_FIX = ART / "hm3d_multi.json.gz"
OUT = ART / "multi_primary_shards"


def main():
    if OUT.exists():
        raise SystemExit("Primary multi shard manifest already exists")
    OUT.mkdir()
    manifest = json.loads((ART / "multi_manifest.json").read_text())
    data = json.loads(gzip.decompress(FULL_FIX.read_bytes()))
    main_items = [x for x in manifest["episodes"] if x["split"] == "main"]
    by_scene = {}
    for item in main_items:
        by_scene.setdefault(item["scene"], []).append(item)
    scenes = sorted(by_scene, key=lambda s: min(x["fixture_index"] for x in by_scene[s]))
    primary = []
    for scene in scenes:
        items = sorted(by_scene[scene], key=lambda x: x["fixture_index"])[:2]
        primary.extend(items)
        if len(primary) >= 12:
            break
    assert len(primary) == 12 and len({x["scene"] for x in primary}) == 6
    primary_indices = [int(x["fixture_index"]) for x in primary]
    remaining_indices = [int(x["fixture_index"]) for x in manifest["episodes"]
                         if int(x["fixture_index"]) not in primary_indices]
    shards = []
    for shard_id, global_idx in enumerate(primary_indices):
        result = dict(data)
        result["episodes"] = [data["episodes"][global_idx]]
        blob = gzip.compress(json.dumps(result).encode(), mtime=0)
        rel = f"results/search_v2/multi_primary_shards/primary_s{shard_id}.json.gz"
        (ROOT / rel).write_bytes(blob)
        shards.append(dict(shard_id=shard_id, fixture=rel,
                           sha256=hashlib.sha256(blob).hexdigest(),
                           task_indices=[global_idx], count=1))
    spec = dict(
        name="primary", parent_fixture=str(FULL_FIX.relative_to(ROOT)),
        parent_sha256=hashlib.sha256(FULL_FIX.read_bytes()).hexdigest(),
        primary_task_indices=primary_indices,
        primary_scenes=scenes[:6],
        remaining_validation_indices=remaining_indices,
        selection_rule="first 6 frozen main scenes x first 2 fixed starts; frozen before any formal multi-instance run; selected by compute budget, not outcomes",
        shards=shards)
    (OUT / "manifest.json").write_text(json.dumps(spec, indent=2))
    print("primary tasks", len(primary_indices), "scenes", len(spec["primary_scenes"]),
          "remaining validation", len(remaining_indices))


if __name__ == "__main__":
    main()
