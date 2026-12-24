"""Stable multi-instance task mapping for V2.3 (no historical asset writes).

The historical primary-only M0 shards cover 12 of the 18 V2.3 multi tasks.
Tasks 2,5,8,11,14,17 are main-split starts (not Holdout) that have no M0
shard.  Build an explicit, verified key from the historical multi manifest
and full multi fixture instead of relying on task_id/list order.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "results/search_v2"
MANIFEST = HIST / "multi_manifest.json"
FIXTURE = HIST / "hm3d_multi.json.gz"
PRIMARY_MANIFEST = HIST / "multi_primary_shards/manifest.json"
M0_ROOT = ROOT / "runtime/search_v2/multi_main"
META_ROOT = ROOT / "runtime/predictive_v23/formal_meta"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_mapping():
    manifest = json.loads(MANIFEST.read_text())["episodes"]
    pieces = FIXTURE.name.split(".")
    with gzip.open(FIXTURE, "rt") as f:
        fixture = json.load(f)["episodes"]
    assert len(manifest) == len(fixture) == 30
    mapping = {}
    keys = set()
    for i in range(18):
        m = manifest[i]
        f = fixture[i]
        assert int(m["fixture_index"]) == i, (i, m.get("fixture_index"))
        assert m["split"] == "main", (i, m["split"])
        assert str(f["episode_id"]) == str(i), (i, f.get("episode_id"))
        assert f["scene_id"] == m["scene"], (i, f.get("scene_id"), m["scene"])
        assert f["object_category"] == m["target_category"], i
        assert np.allclose(f["start_position"], m["start_position"], atol=1e-6), i
        assert np.allclose(f["start_rotation"], m["start_rotation"], atol=1e-6), i
        key = (
            m["split"], f["scene_id"], str(f["episode_id"]), int(i),
            tuple(round(float(x), 6) for x in f["start_position"]),
            tuple(round(float(x), 6) for x in f["start_rotation"]),
            f["object_category"],
        )
        assert key not in keys
        keys.add(key)
        mapping[i] = dict(
            global_task_id=int(i), split=m["split"], scene_id=f["scene_id"],
            scene_name=m["scene_name"],
            habitat_scene_id="data/scene_datasets/" + f["scene_id"],
            episode_id=str(f["episode_id"]),
            start_position=list(f["start_position"]),
            start_rotation=list(f["start_rotation"]),
            target_category=f["object_category"],
            manifest_fixture_index=int(m["fixture_index"]),
            key=list(key[:4]) + [list(key[4]), list(key[5]), key[6]],
        )
    return mapping


MAPPING = load_mapping()
_REV = {}


def _historical_dirs():
    for spec_path in sorted(M0_ROOT.glob("M0_s*/shard_spec.json")):
        spec = json.loads(spec_path.read_text())
        ids = spec.get("task_indices", [])
        if len(ids) != 1:
            continue
        gid = int(ids[0])
        d = spec_path.parent
        trial = json.loads((d / "trial_spec.json").read_text())
        fx = ROOT / trial["fixture"]
        with gzip.open(fx, "rt") as f:
            ep = json.load(f)["episodes"][0]
        ref = MAPPING[gid]
        assert ep["scene_id"] == ref["scene_id"], (gid, "scene mismatch")
        assert np.allclose(ep["start_position"], ref["start_position"], atol=1e-6), gid
        assert np.allclose(ep["start_rotation"], ref["start_rotation"], atol=1e-6), gid
        assert ep["object_category"] == ref["target_category"], gid
        _REV[gid] = d


def _virtual_dir(gid):
    ref = MAPPING[gid]
    d = META_ROOT / f"task_{gid:02d}"
    hydra = d / "hydra/.hydra"
    hydra.mkdir(parents=True, exist_ok=True)
    src = next(iter(sorted(M0_ROOT.glob("M0_s*"))))
    cfg = OmegaConf.load(src / "hydra/.hydra/config.yaml")
    cfg.habitat.dataset.data_path = str(FIXTURE.resolve())
    OmegaConf.save(cfg, hydra / "config.yaml")
    (d / "search_v2_config.json").write_bytes(
        (src / "search_v2_config.json").read_bytes())
    (d / "task_map.json").write_text(json.dumps(dict(
        mapping=ref,
        source_manifest=str(MANIFEST.relative_to(ROOT)),
        source_manifest_sha256=_sha(MANIFEST),
        source_fixture=str(FIXTURE.relative_to(ROOT)),
        source_fixture_sha256=_sha(FIXTURE),
        config_template=str((src / "hydra/.hydra/config.yaml").relative_to(ROOT)),
        config_template_sha256=_sha(src / "hydra/.hydra/config.yaml"),
    ), indent=2))
    return d


def m0_yield():
    """Yield (group='M0', global_task_id, metadata_dir, episode) for all 18 tasks.

    Existing historical shards are matched and verified by scene/start/rotation/
    category, never by directory order.  Missing main-split tasks use a virtual
    metadata directory pointing at the original full fixture and their exact
    global episode_id.  Historical files are read-only.
    """
    if not _REV:
        _historical_dirs()
    for gid in sorted(MAPPING):
        ref = MAPPING[gid]
        if gid in _REV:
            d = _REV[gid]
            lines = (d / "episodes.jsonl").read_text().splitlines()
            ep = json.loads(lines[0])
            # Historical shard loader rewrote episode_id to local '0'.
            assert ep["scene_id"] == ref["habitat_scene_id"]
            e = dict(ep)
            e["scene_id"] = ref["habitat_scene_id"]
            e["episode_id"] = "0"
            e["target_category"] = ref["target_category"]
            e["start_position"] = ref["start_position"]
            e["start_rotation"] = ref["start_rotation"]
            e["global_task_id"] = gid
        else:
            d = _virtual_dir(gid)
            e = dict(
                scene_id=ref["habitat_scene_id"],
                episode_id=ref["episode_id"],
                target_category=ref["target_category"],
                start_position=ref["start_position"],
                start_rotation=ref["start_rotation"],
                global_task_id=gid,
            )
        yield "M0", gid, d, e


def info(gid):
    ref = MAPPING[int(gid)]
    if not _REV:
        _historical_dirs()
    return dict(
        mapping=ref,
        historical_m0_shard=(str(_REV[int(gid)].relative_to(ROOT))
                             if int(gid) in _REV else None),
        execution="historical_m0_metadata" if int(gid) in _REV else "virtual_full_fixture_shard",
    )
