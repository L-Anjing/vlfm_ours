"""Shared offline GT/semantic verification helpers. Never imported online."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from verify_object_bayes_semantics import OfflineRenderer, episode_for, verify_report, annotation_ids


class SingleFrame:
    def __init__(self, obs):
        self.obs = obs

    def render(self, episode, pose):
        return self.obs


def _mask_validator(report):
    coords = []
    expected = []
    for det in report.get("detections", []):
        uv = np.asarray(det.get("mask_pixels", []), int).reshape(-1, 2)
        rgb = np.asarray(det.get("rgb_samples", []), float).reshape(-1, 3)
        if len(uv) and len(uv) == len(rgb):
            coords.append(uv)
            expected.append(rgb)
    if not coords:
        return lambda obs: False, None, None
    uv = np.vstack(coords)
    expected = np.vstack(expected)

    def check(obs):
        rgb = np.asarray(obs["rgb_eval"], float)[..., :3]
        actual = rgb[uv[:, 1], uv[:, 0]]
        diff = np.abs(actual - expected)
        return bool(diff.mean() <= 6.0 and (diff.max(axis=1) <= 12).mean() >= 0.75)

    return check, uv, expected


def checked_render_report(renderer, episode, report):
    """Render at report pose; only recover missing floor height offline if RGB matches."""
    pose = np.asarray(report["camera_pose"], float)
    check, _, _ = _mask_validator(report)
    obs = renderer.render(episode, pose)
    if check(obs):
        return obs, True, False
    sim = renderer.sim
    if sim.pathfinder.is_loaded:
        agent = sim.get_agent(0)
        state = agent.get_state()
        here = state.position.copy()
        surface = sim.pathfinder.snap_point(here)
        if (np.all(np.isfinite(surface)) and
                np.linalg.norm((surface - here)[[0, 2]]) <= 0.03 and
                abs(surface[1] - here[1]) <= 0.5):
            here[1] = surface[1]
            state.position = here
            agent.set_state(state, reset_sensors=True)
            retry = sim.get_sensor_observations()
            if check(retry):
                return retry, True, True
    return obs, False, False


def verify_detection_reports(directory, fixture, renderer):
    """Return verification rows for every detection frame.

    Each row has episode_id, frame_id, aligned, detections with GT label
    TRUE/FALSE/UNKNOWN.  No cached truth is written outside runtime.
    """
    import json
    source = Path(directory) / "detection_reports_eval.jsonl"
    if not source.exists():
        return []
    rows = []
    for line in source.open():
        report = json.loads(line)
        ep = episode_for(report["episode_id"], fixture)
        obs, aligned, recovered = checked_render_report(renderer, ep, report)
        detections = []
        if aligned:
            verified = verify_report(report, ep, fixture, SingleFrame(obs))
            detections = verified["detections"]
        range_m = None
        if aligned:
            try:
                key = Path(ep["scene_id"]).name + "_" + ep["object_category"]
                target_ids = [int(g["object_id"]) for g in fixture["goals_by_category"][key]]
                sem = np.asarray(obs["semantic_eval"]).astype(np.int64)
                depth = np.asarray(obs["depth_eval"], float)
                v, u = np.nonzero(np.isin(sem, target_ids))
                if len(u) >= 25:
                    okd = np.isfinite(depth[v, u]) & (depth[v, u] > 0)
                    if okd.any():
                        w, h = sem.shape[1], sem.shape[0]
                        d = depth[v[okd], u[okd]]
                        uu, vv = u[okd], v[okd]
                        rng = d * np.sqrt(1 + ((uu - w // 2) / float(report["fx"])) ** 2 +
                                          ((vv - h // 2) / float(report["fy"])) ** 2)
                        range_m = float(np.median(rng))
            except Exception:
                range_m = None
        rows.append(dict(
            episode_id=report["episode_id"], frame_id=int(report["frame_id"]),
            aligned=bool(aligned), floor_retry=bool(recovered),
            detections=detections, target_range_m=range_m,
            hit=bool(any(d.get("detector_label") == "TRUE" for d in detections)),
            unknown=bool((not aligned) or any(
                d.get("detector_label") == "UNKNOWN" for d in detections))))
    return rows
