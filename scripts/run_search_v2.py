#!/usr/bin/env python3
"""Serial paired experiment runner for search_v2 (single-goal + multi-instance).

Reuses existing model services on ports 12181-12184 by default; never starts or
stops a service.  Completed runs are reused only after config validation;
partial directories are never overwritten.
"""
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlfm.search_v2.config import SearchV2Config

OUT = ROOT / "runtime/search_v2"
ART = ROOT / "results/search_v2"
FIX = ROOT / "results/fixtures/hm3d_24.json.gz"
HOLD = ROOT / "results/search/hm3d_holdout.json.gz"
MULTI = ART / "hm3d_multi.json.gz"
BASELINE_OBJECT_CONFIG = ROOT / "config/object_bayes/baseline.json"

# Shared public control logic across C/D/F/G: cycle fix on, evidence surface
# implementation identical, thresholds fixed before experiments.
SINGLE = {
    "A": None,  # untouched original VLFM
    "B": dict(mode="active", cycle_fix=True, selection="original",
              persistence="original", evidence="off", semantic_ranking=True),
    "C": dict(mode="active", cycle_fix=True, selection="original",
              persistence="progress", evidence="off", semantic_ranking=True),
    "D": dict(mode="active", cycle_fix=True, selection="evidence",
              persistence="progress", evidence="binary", semantic_ranking=True),
    "E": dict(mode="active", cycle_fix=True, selection="evidence",
              persistence="original", evidence="accumulated", semantic_ranking=True),
    "F": dict(mode="active", cycle_fix=True, selection="original",
              persistence="progress", evidence="accumulated", semantic_ranking=True),
    "G": dict(mode="active", cycle_fix=True, selection="evidence",
              persistence="progress", evidence="accumulated", semantic_ranking=True),
}
MULTI_GROUPS = {
    # M0: original VLFM semantics + cycle/hold unchanged + minimal instance memory/report.
    "M0": dict(mode="active", cycle_fix=False, selection="original",
               persistence="original", evidence="off", semantic_ranking=True,
               multi_instance=True),
    # M1: geometry/navigation progress only (same control path as M4, E off).
    "M1": dict(mode="active", cycle_fix=True, selection="original",
               persistence="progress", evidence="off", semantic_ranking=True,
               multi_instance=True),
    # M2: binary surface evidence full control.
    "M2": dict(mode="active", cycle_fix=True, selection="evidence",
               persistence="progress", evidence="binary", semantic_ranking=True,
               multi_instance=True),
    # M3: accumulated evidence-aware persistence, original semantic ordering.
    "M3": dict(mode="active", cycle_fix=True, selection="original",
               persistence="progress", evidence="accumulated", semantic_ranking=True,
               multi_instance=True),
    # M4: Full method (same as single-goal G + multi-instance memory/report).
    "M4": dict(mode="active", cycle_fix=True, selection="evidence",
               persistence="progress", evidence="accumulated", semantic_ranking=True,
               multi_instance=True),
    # M5: Full method without semantic ranking (nearest geometric frontier order).
    "M5": dict(mode="active", cycle_fix=True, selection="evidence",
               persistence="progress", evidence="accumulated", semantic_ranking=False,
               multi_instance=True),
}
STAGES = ("smoke", "normal", "miss0.2", "miss0.4", "holdout", "multi_main", "multi_holdout")
MULTI_STAGES = ("multi_main", "multi_holdout")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_config(values):
    return SearchV2Config.from_dict(values) if values is not None else None


def freeze_spec():
    ART.mkdir(parents=True, exist_ok=True)
    if not MULTI.exists():
        raise SystemExit("Multi manifest must be frozen before experiments")
    multi = json.loads((ART / "multi_manifest.json").read_text())
    main_count = sum(x["split"] == "main" for x in multi["episodes"])
    hold_count = sum(x["split"] == "holdout" for x in multi["episodes"])
    spec = dict(
        version="search_v2_v1.4_v1.5_minimal_multi_v2",
        seed=100,
        single_settings={k: (None if v is None else asdict(make_config(v))) for k, v in SINGLE.items()},
        multi_settings={k: asdict(make_config(v)) for k, v in MULTI_GROUPS.items()},
        single_fixture=str(FIX.relative_to(ROOT)), single_sha256=sha(FIX),
        holdout_fixture=str(HOLD.relative_to(ROOT)), holdout_sha256=sha(HOLD),
        multi_fixture=str(MULTI.relative_to(ROOT)), multi_sha256=sha(MULTI),
        multi_main_count=main_count, multi_holdout_count=hold_count,
        multi_manifest_sha256=sha(ART / "multi_manifest.json"),
        ports=dict(GROUNDING_DINO_PORT=12181, BLIP2ITM_PORT=12182, SAM_PORT=12183, YOLOV7_PORT=12184),
        conditions=dict(normal=0.0, **{"miss0.2": 0.2, "miss0.4": 0.4}),
        fixed_threshold_note="All search thresholds are fixed before any closed-loop outcome is inspected; only synthetic unit/smoke checks are used for implementation debugging.",
    )
    path = ART / "experiment_manifest.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != json.loads(json.dumps(spec)):
            raise SystemExit("Frozen experiment manifest differs; refusing to replace")
    else:
        path.write_text(json.dumps(spec, indent=2))
    return spec


def trial(stage, group, count=None, miss=0.0, video=None, label=None, max_steps=None,
          shard_manifest=None, shard_id=None, cuda=None, fixture_override=None):
    multi = stage in MULTI_STAGES
    group_cfg = (MULTI_GROUPS if multi else SINGLE)[group]
    if stage in ("normal", "smoke", "holdout", "miss0.2", "miss0.4") and group not in SINGLE:
        raise SystemExit(f"unknown single group {group}")
    if multi and group not in MULTI_GROUPS:
        raise SystemExit(f"unknown multi group {group}")
    fixture = Path(fixture_override).resolve() if fixture_override is not None else (
        MULTI if multi else (HOLD if stage == "holdout" else FIX))
    shard = None
    if shard_manifest is not None:
        sm = json.loads(Path(shard_manifest).read_text())
        shard = next(s for s in sm["shards"] if int(s["shard_id"]) == int(shard_id))
        fixture = ROOT / shard["fixture"]
        if count is None:
            count = int(shard["count"])
    if count is None:
        if multi:
            spec = json.loads((ART / "multi_manifest.json").read_text())
            count = sum(x["split"] == ("main" if stage == "multi_main" else "holdout") for x in spec["episodes"])
        else:
            count = 3 if stage == "holdout" else (2 if stage == "smoke" else 24)
    if video is None:
        video = os.environ.get("SEARCH_V2_VIDEO_EPISODES", "")
    stage_name = stage if not label else f"{stage}_{label}"
    d = OUT / stage_name / (f"{group}_s{int(shard_id)}" if shard is not None else group)
    if (d / "COMPLETED.json").exists():
        assert (d / "trial_spec.json").exists(), d
        spec = json.loads((d / "trial_spec.json").read_text())
        expected = make_trial_spec(stage, group, count, miss, group_cfg, video, fixture)
        assert json.loads(d.joinpath("search_v2_config.json").read_text() if group_cfg is not None
                          else "null") == json.loads(json.dumps(expected["config"])), (stage, group, "config mismatch")
        assert spec["count"] == count and spec["miss"] == miss
        if shard is not None:
            assert spec.get("shard_id") == int(shard_id)
        print("REUSE", stage_name, group, count, flush=True)
        return d
    if d.exists():
        raise SystemExit(f"Refusing to overwrite partial run directory: {d}")
    d.mkdir(parents=True)
    expected = make_trial_spec(stage, group, count, miss, group_cfg, video, fixture)
    expected["max_steps"] = max_steps
    if shard is not None:
        expected["shard_id"] = int(shard_id)
        expected["shard_manifest"] = str(Path(shard_manifest).resolve().relative_to(ROOT))
        expected["task_indices"] = list(shard["task_indices"])
        (d / "shard_spec.json").write_text(json.dumps(dict(
            task_indices=list(shard["task_indices"]), shard_id=int(shard_id),
            shard_count=len(sm["shards"]), shard_fixture=shard["fixture"],
            parent_fixture=str(sm.get("parent_fixture", str(Path(fixture).resolve().relative_to(ROOT)))),
            shard_manifest=str(Path(shard_manifest).resolve().relative_to(ROOT))), indent=2))
    (d / "trial_spec.json").write_text(json.dumps(expected, indent=2))
    cfg_path = None
    if group_cfg is not None:
        cfg = make_config(group_cfg)
        cfg_path = d / "search_v2_config.json"
        cfg_path.write_text(json.dumps(asdict(cfg)))
    env = os.environ.copy()
    env.update({
        "OBJECT_BAYES_MODE": "baseline",
        "OBJECT_BAYES_CONFIG": str(BASELINE_OBJECT_CONFIG),
        "BAMOS_MODE": "baseline",
        "BAMOS_SEED": "100",
        "BAMOS_MISS_RATE": str(miss),
        "OBJECT_ERROR_CONDITION": "normal",
        "BAMOS_OUTPUT": str(d),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": str(cuda) if cuda is not None else env.get("CUDA_VISIBLE_DEVICES", "0"),
        "GROUNDING_DINO_PORT": env.get("GROUNDING_DINO_PORT", "12181"),
        "BLIP2ITM_PORT": env.get("BLIP2ITM_PORT", "12182"),
        "SAM_PORT": env.get("SAM_PORT", "12183"),
        "YOLOV7_PORT": env.get("YOLOV7_PORT", "12184"),
        "SEARCH_V2_REUSE_PORTS": "1",
        "SEARCH_V2_GROUP": group,
    })
    env.pop("SEARCH_SETTINGS", None)
    env.pop("BAMOS_CONFIG", None)
    env.pop("OBJECT_VIDEO_EPISODES", None)
    if group_cfg is None:
        env.pop("SEARCH_V2_CONFIG", None)
    else:
        env["SEARCH_V2_CONFIG"] = str(cfg_path)
    if video:
        env["SEARCH_V2_VIDEO_EPISODES"] = video
    else:
        env.pop("SEARCH_V2_VIDEO_EPISODES", None)
    args = [str(ROOT / "scripts/run_baseline.sh"),
            f"habitat.dataset.data_path={fixture}",
            f"habitat_baselines.test_episode_count={count}"]
    if multi:
        args.append(f"habitat.environment.max_episode_steps={int(max_steps or 500)}")
    elif max_steps is not None:
        args.append(f"habitat.environment.max_episode_steps={int(max_steps)}")
    log_path = d / "runner.log"
    print("START", stage_name, group, count, "miss", miss, flush=True)
    start = time.time()
    with log_path.open("w") as log:
        proc = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not (d / "COMPLETED.json").exists():
        raise SystemExit(f"Trial failed ({proc.returncode}): {d}; inspect {log_path}")
    print("DONE", stage_name, group, round(time.time() - start, 1), "s", flush=True)
    return d


def make_trial_spec(stage, group, count, miss, group_cfg, video, fixture):
    cfg = None if group_cfg is None else asdict(make_config(group_cfg))
    return dict(stage=stage, group=group, count=int(count), miss=float(miss),
                fixture=str(Path(fixture).relative_to(ROOT)),
                fixture_sha256=sha(fixture), config=cfg,
                video=str(video), backend="original VLFM",
                group_type="multi_instance" if stage in MULTI_STAGES else "single_goal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, action="append")
    ap.add_argument("--groups", nargs="+")
    ap.add_argument("--count", type=int)
    ap.add_argument("--miss", type=float)
    ap.add_argument("--video", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--shard-manifest", default=None)
    ap.add_argument("--shard-id", type=int, default=None)
    ap.add_argument("--cuda", default=None)
    ap.add_argument("--fixture", default=None)
    ap.add_argument("--freeze-only", action="store_true")
    args = ap.parse_args()
    spec = freeze_spec()
    if args.freeze_only:
        print("frozen", len(spec["single_settings"]), "single groups,", len(spec["multi_settings"]), "multi groups,",
              "main", spec["multi_main_count"], "holdout", spec["multi_holdout_count"])
        return
    stages = args.stage or ["normal"]
    for stage in stages:
        default_groups = list(MULTI_GROUPS) if stage in MULTI_STAGES else list(SINGLE)
        groups = args.groups or default_groups
        miss = args.miss
        if miss is None:
            miss = 0.2 if stage == "miss0.2" else 0.4 if stage == "miss0.4" else 0.0
        for group in groups:
            trial(stage, group, count=args.count, miss=miss, video=args.video,
                  label=args.label, max_steps=args.max_steps,
                  shard_manifest=args.shard_manifest, shard_id=args.shard_id,
                  cuda=args.cuda, fixture_override=args.fixture)


if __name__ == "__main__":
    main()
