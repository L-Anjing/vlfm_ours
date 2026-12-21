#!/usr/bin/env python3
"""Freeze navigation backend ablation tasks and configs before formal runs."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vlfm.navigation.astar_lookahead import AStarLookaheadConfig


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lrl_and_flips(actions):
    lrl = sum(1 for a, b, c in zip(actions, actions[1:], actions[2:])
              if (a, b, c) in ((2, 3, 2), (3, 2, 3)))
    turns = [a for a in actions if a in (2, 3)]
    flips = sum(1 for a, b in zip(turns, turns[1:]) if a != b)
    return lrl, flips


def main():
    out = ROOT / "results/nav_backend"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "manifest.json"
    if target.exists():
        raise SystemExit(f"Frozen manifest already exists: {target}")
    fixture_path = ROOT / "results/fixtures/hm3d_24.json.gz"
    fixture = json.loads(gzip.decompress(fixture_path.read_bytes()))
    hist_path = ROOT / "runtime/search_v2/normal/A/episodes.jsonl"
    hist = [json.loads(line) for line in hist_path.read_text().splitlines()]
    # Frozen selection: two tasks per scene (all 6 scenes), prioritising the
    # largest historical PointNav turn alternation counts while keeping both
    # successful and failed tasks. Chosen before any nav_backend outcome exists.
    selected = [0, 1, 4, 7, 8, 11, 12, 14, 17, 18, 20, 21]
    tasks = []
    for idx in selected:
        ep = fixture["episodes"][idx]
        r = hist[idx]
        lrl, flips = lrl_and_flips(r.get("actions", []))
        tasks.append(dict(
            task=int(idx),
            scene=Path(ep["scene_id"]).name,
            scene_name=Path(ep["scene_id"]).name.replace(".basis.glb", ""),
            target=ep.get("object_category"),
            historical_a_steps=len(r.get("actions", [])),
            historical_a_success=float(r.get("success", 0.0)),
            historical_a_spl=float(r.get("spl", 0.0)),
            historical_a_lrl_triples=int(lrl),
            historical_a_turn_alternations=int(flips),
        ))
    scenes = sorted({t["scene"] for t in tasks})
    assert len(scenes) == 6, scenes
    base_cfg = ROOT / "runtime/nav_backend/base_config.yaml"
    meta = dict(
        experiment="controlled_nav_backend_ablation_pointnav_vs_astar_lookahead",
        seed=100,
        budget=500,
        fixture=str(fixture_path.relative_to(ROOT)),
        fixture_sha256=sha(fixture_path),
        base_config=str(base_cfg.relative_to(ROOT)),
        base_config_sha256=sha(base_cfg),
        historical_reference=str(hist_path.relative_to(ROOT)),
        tasks=tasks,
        selection_rule=(
            "Frozen before formal runs: 12 single-goal episodes, 2 per HM3D val scene, "
            "prioritising largest historical PointNav L/R turn alternations while retaining "
            "both successful and failed tasks; upper exploration/frontier logic identical."),
        backends=dict(
            N0=dict(nav_backend="pointnav", description="original wrapped PointNav"),
            N1=dict(nav_backend="astar_lookahead",
                    config=AStarLookaheadConfig().to_dict()),
        ),
        code_hashes={
            str(p.relative_to(ROOT)): sha(p) for p in [
                ROOT / "vlfm/navigation/astar_lookahead.py",
                ROOT / "vlfm/navigation/__init__.py",
                ROOT / "vlfm/policy/base_objectnav_policy.py",
                ROOT / "vlfm/policy/itm_policy.py",
                ROOT / "vlfm/policy/habitat_policies.py",
                ROOT / "scripts/nav_backend/live.py",
                ROOT / "scripts/nav_backend/render.py",
                ROOT / "test/navigation/test_astar_lookahead.py",
            ]},
    )
    target.write_text(json.dumps(meta, indent=2))
    print(json.dumps(dict(tasks=selected, scenes=scenes, n=len(tasks)), indent=2))


if __name__ == "__main__":
    main()
