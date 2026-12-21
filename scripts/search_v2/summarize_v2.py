#!/usr/bin/env python3
"""Assemble concise final results/search_v2 tables and paired statistics."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/search_v2"))
from eval_io import load_jsonl
from verify_single import frontier_episode_metrics

ART = ROOT / "results/search_v2"
RUNTIME = ROOT / "runtime/search_v2"
SINGLE_NAMES = {
    "A": "A Original VLFM", "B": "B VLFM + Cycle Fix",
    "C": "C Geometry Progress Only", "D": "D Binary Search Evidence",
    "E": "E Accumulated Search Evidence (ranking)",
    "F": "F Evidence-aware Persistence", "G": "G Full Method",
}
MULTI_NAMES = {
    "M0": "M0 VLFM Multi-instance Baseline", "M1": "M1 Geometry Progress Only",
    "M2": "M2 Binary Evidence + Progress",
    "M3": "M3 Accumulated Evidence + Persistence (no evidence ranking)",
    "M4": "M4 Full Method", "M5": "M5 Full without Semantic Ranking",
}


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("UNKNOWN" if r.get(k) is None else r.get(k)) for k in keys})


def load_cache(folder, stage):
    root = RUNTIME / folder / stage
    out = {}
    if not root.exists():
        return out
    for p in sorted(root.glob("*.json")):
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        name = p.stem
        import re
        m = re.match(r"^(.*)_s\d+$", name)
        base = m.group(1) if m else name
        if base not in out:
            out[base] = dict(per_episode=[])
        out[base].setdefault("per_episode", []).extend(data.get("per_episode", []))
    return out


def metric_values(rows, key):
    return [r.get(key) for r in rows if r.get(key) is not None]


def paired_stats(base_rows, other_rows, key, name, higher_is_better=True):
    a = {r["episode_id"]: r for r in base_rows}
    b = {r["episode_id"]: r for r in other_rows}
    keys = sorted(set(a) & set(b))
    diffs, scenes, pairs = [], [], []
    w = t = l = 0
    for k in keys:
        va, vb = a[k].get(key), b[k].get(key)
        if va is None or vb is None:
            continue
        d = float(vb) - float(va)
        diffs.append(d)
        scenes.append(b[k].get("scene") or a[k].get("scene") or "unknown")
        pairs.append(dict(episode_id=k, base=va, other=vb, diff=d))
        if abs(d) <= 1e-12:
            t += 1
        elif (d > 0) == bool(higher_is_better):
            w += 1
        else:
            l += 1
    if not diffs:
        return dict(metric=key, comparison=name, n=0)
    diffs = np.asarray(diffs)
    scenes = np.asarray(scenes)
    uniq = sorted(set(scenes))
    rng = np.random.RandomState(20261219 + (sum(ord(c) for c in (name + "|" + key)) % 10000))
    boot = []
    by_scene = {s: diffs[scenes == s] for s in uniq}
    for _ in range(2000):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        boot.append(float(np.mean(np.concatenate([by_scene[s] for s in chosen]))))
    return dict(
        metric=key, comparison=name, n=len(diffs),
        mean_base=float(np.mean([float(a[k][key]) for k in keys if a[k].get(key) is not None and b[k].get(key) is not None])),
        mean_other=float(np.mean([float(b[k][key]) for k in keys if a[k].get(key) is not None and b[k].get(key) is not None])),
        mean_diff=float(diffs.mean()), median_diff=float(np.median(diffs)),
        wins=w, ties=t, losses=l,
        scene_cluster_bootstrap_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        n_scenes=len(uniq), pairs=pairs)


def single_aggregate_from_episodes(rows):
    def mean(k):
        vals = metric_values(rows, k)
        return float(np.mean(vals)) if vals else None
    def sumk(k):
        return int(sum(r.get(k, 0) or 0 for r in rows))
    return dict(
        n=len(rows), sr=mean("success"), spl=mean("spl"),
        first_verified_mean=mean("first_verified_detection_step"),
        first_verified_count=sum(r.get("first_verified_detection_step") is not None for r in rows),
        first_certain_count=sum(r.get("first_certain_verified_step") is not None for r in rows),
        path_length_m=mean("path_length_m"), steps=mean("steps"),
        repeated_observation_fraction=mean("repeated_observation_fraction"),
        redundant_search_distance_m=mean("redundant_search_distance_m"),
        stall_distance_m=mean("common_stall_distance_m"),
        frontier_decisions=sumk("frontier_decisions"),
        frontier_switches=sumk("frontier_switches"),
        frontier_holds=sumk("frontier_holds"),
        frontier_releases=sumk("frontier_releases"),
        release_by_geometry=sumk("release_by_geometry"),
        release_by_evidence=sumk("release_by_evidence"),
        release_by_navigation_failure=sumk("release_by_navigation_failure"),
        frontier_revisit_count=sumk("frontier_revisit_count"),
        frontier_revisit_distance=sumk("frontier_revisit_distance"),
        frontier_reactivation_count=sumk("frontier_reactivation_count"),
        pointnav_reset_count=sum(r.get("pointnav_reset_count_eval") or 0 for r in rows),
        cyclic_suppression_count=sumk("cyclic_suppression_count"),
        top_rank_change_count=sumk("top_rank_change_count"),
        actual_choice_change_count=sumk("actual_choice_change_count"),
        changes_lost_by_hold=sumk("changes_lost_by_hold"),
        changes_lost_by_cycle=sumk("changes_lost_by_cycle"),
        evidence_independent_choice_count=sumk("evidence_independent_choice_count"),
        valid_search_evidence_gain_m2=mean("valid_search_evidence_gain"),
        geometry_increment_m2=mean("geometry_increment_m2"),
        new_surface_observation=sumk("new_surface_observation"),
        improved_surface_observation=sumk("improved_surface_observation"),
        repeated_surface_observation=sumk("repeated_surface_observation"),
        false_stops=sumk("false_stop"), stops=sumk("actions_stop"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-plots", action="store_true")
    args = ap.parse_args()
    manifest = json.loads((ART / "experiment_manifest.json").read_text())
    ART.mkdir(exist_ok=True)
    all_episodes = []
    single_metrics = []
    frontier_rows = []
    for stage in ("normal", "miss0.2", "miss0.4", "holdout", "smoke"):
        caches = load_cache("single_verified", stage)
        if not caches:
            continue
        base_rows = caches.get("A", {}).get("per_episode", [])
        for group in sorted(caches):
            data = caches[group]
            rows = data.get("per_episode", [])
            for r in rows:
                r = dict(r)
                r["method"] = SINGLE_NAMES.get(group, group)
                r["stage"] = stage
                r["group"] = group
                all_episodes.append(r)
                frontier_rows.append(dict(
                    experiment="single", stage=stage, group=group, method=r["method"],
                    episode_id=r["episode_id"], scene=r.get("scene"),
                    **{k: r.get(k) for k in (
                        "frontier_decisions", "frontier_switches", "frontier_holds",
                        "frontier_releases", "release_by_geometry", "release_by_evidence",
                        "release_by_navigation_failure", "frontier_revisit_count",
                        "frontier_revisit_distance", "frontier_reactivation_count",
                        "pointnav_reset_count_eval", "cyclic_suppression_count",
                        "top_rank_change_count", "actual_choice_change_count",
                        "changes_lost_by_hold", "changes_lost_by_cycle",
                        "evidence_independent_choice_count", "common_repeated_observation_fraction",
                        "common_redundant_search_distance_m", "common_stall_distance_m")}))
            agg = single_aggregate_from_episodes(rows)
            agg.update(stage=stage, group=group, method=SINGLE_NAMES.get(group, group))
            single_metrics.append(agg)
    write_csv(ART / "metrics.csv", single_metrics)
    write_csv(ART / "episodes.csv", all_episodes)
    # Paired single-goal statistics (normal, each group vs A and vs G).
    paired_single = []
    normal = load_cache("single_verified", "normal")
    if "A" in normal:
        base = normal["A"]["per_episode"]
        for group in sorted(normal):
            if group == "A":
                continue
            for key in ("success", "spl", "first_verified_detection_step", "path_length_m",
                        "repeated_observation_fraction", "redundant_search_distance_m",
                        "frontier_switches", "pointnav_reset_count_eval"):
                st = paired_stats(base, normal[group]["per_episode"], key, f"{group} vs A",
                                  higher_is_better=(key not in ("first_verified_detection_step",
                                                                "path_length_m",
                                                                "redundant_search_distance_m",
                                                                "repeated_observation_fraction")))
                if st.get("n"):
                    paired_single.append(st)
        if "G" in normal:
            gbase = normal["G"]["per_episode"]
            for group in sorted(normal):
                if group in ("A", "G"):
                    continue
                for key in ("success", "spl", "redundant_search_distance_m",
                            "repeated_observation_fraction"):
                    st = paired_stats(gbase, normal[group]["per_episode"], key, f"{group} vs G",
                                      higher_is_better=(key not in ("redundant_search_distance_m",
                                                                    "repeated_observation_fraction")))
                    if st.get("n"):
                        paired_single.append(st)
    write_csv(ART / "paired_single.csv", [
        {k: v for k, v in r.items() if k not in ("pairs", "scene_cluster_bootstrap_ci95")} |
        {"ci_low": r["scene_cluster_bootstrap_ci95"][0], "ci_high": r["scene_cluster_bootstrap_ci95"][1]}
        for r in paired_single])
    # Multi-instance summaries + frontier metrics from search_v2 logs.
    multi_metrics = []
    multi_episodes = []
    paired_multi = []
    for stage in ("multi_main", "multi_holdout", "multi_main_holdout"):
        caches = load_cache("multi_verified", stage)
        if not caches:
            continue
        base_rows = caches.get("M0", {}).get("per_episode", [])
        for group in sorted(caches):
            data = caches[group]
            run_dirs = [RUNTIME / stage / group]
            if (RUNTIME / stage).exists():
                run_dirs += sorted((RUNTIME / stage).glob(f"{group}_s*"))
            sv2_by_ep = defaultdict(list)
            for rd in run_dirs:
                if (rd / "search_v2.jsonl").exists():
                    for r in load_jsonl(rd / "search_v2.jsonl"):
                        sv2_by_ep[r["episode_id"]].append(r)
            rows = []
            for r in data.get("per_episode", []):
                r = dict(r)
                r["method"] = MULTI_NAMES.get(group, group)
                r["stage"] = stage
                r["group"] = group
                # frontier metrics keyed by episode actual key; fallback none
                sv2_rows = sv2_by_ep.get(r.get("record_key", r["episode_id"]), [])
                if not sv2_rows:
                    suffix = "::" + str(r.get("record_key", r["episode_id"])).split("::")[-1]
                    base = r.get("scene")
                    for k, v in sv2_by_ep.items():
                        if k.endswith(suffix) and Path(k.split("::")[0]).name == base:
                            sv2_rows = v
                            break
                fm = frontier_episode_metrics(sv2_rows) if sv2_rows else {}
                for k, v in fm.items():
                    if k != "evidence_state":
                        r[k] = v
                r["method"] = MULTI_NAMES.get(group, group)
                rows.append(r)
                multi_episodes.append(r)
                frontier_rows.append(dict(
                    experiment="multi", stage=stage, group=group, method=r["method"],
                    episode_id=r["episode_id"], scene=r.get("scene"),
                    **{k: r.get(k) for k in (
                        "frontier_decisions", "frontier_switches", "frontier_holds",
                        "frontier_releases", "release_by_geometry", "release_by_evidence",
                        "release_by_navigation_failure", "frontier_revisit_count",
                        "frontier_revisit_distance", "frontier_reactivation_count",
                        "cyclic_suppression_count", "top_rank_change_count",
                        "actual_choice_change_count", "changes_lost_by_hold",
                        "changes_lost_by_cycle", "evidence_independent_choice_count",
                        "repeated_observation_fraction", "redundant_search_distance_m")}))
            def mean(k):
                vals = metric_values(rows, k)
                return float(np.mean(vals)) if vals else None
            def sumk(k):
                return int(sum(r.get(k, 0) or 0 for r in rows))
            agg = dict(
                stage=stage, group=group, method=MULTI_NAMES.get(group, group), n=len(rows),
                mean_reachable=mean("reachable_instances"),
                mean_unique_discoveries=mean("unique_true_discoveries"),
                instance_recall=mean("instance_recall"),
                report_precision=mean("report_precision"),
                discovery_auc=mean("discovery_auc"),
                discoveries_per_meter=mean("discoveries_per_meter"),
                discoveries_per_100_steps=mean("discoveries_per_100_steps"),
                duplicate_report_rate=mean("duplicate_report_rate"),
                redundant_search_distance_m=mean("redundant_search_distance_m"),
                repeated_observation_fraction=mean("repeated_observation_fraction"),
                localization_error_mean_m=mean("localization_error_mean_m"),
                false_reports_total=sumk("false_reports"),
                unknown_reports_total=sumk("unknown_reports"),
                true_reports_total=sumk("true_reports"),
                reports_total=sumk("reports_total"),
                total_duplicate_events=sumk("duplicate_report_events"),
                mean_discoveries_at_100=mean("discoveries_at_100"),
                mean_discoveries_at_200=mean("discoveries_at_200"),
                mean_discoveries_at_300=mean("discoveries_at_300"),
                mean_discoveries_at_500=mean("discoveries_at_500"),
                mean_time_first=mean("discovery_step_1"),
                mean_time_second=mean("discovery_step_2"),
                mean_time_third=mean("discovery_step_3"),
                n_with_first=sum(r.get("discovery_step_1") is not None for r in rows),
                n_with_second=sum(r.get("discovery_step_2") is not None for r in rows),
                n_with_third=sum(r.get("discovery_step_3") is not None for r in rows),
                mean_steps=mean("steps"), mean_path_length_m=mean("path_length_m"),
                frontier_switches=sumk("frontier_switches"),
                frontier_releases=sumk("frontier_releases"),
                frontier_holds=sumk("frontier_holds"),
            )
            multi_metrics.append(agg)
        if "M0" in caches:
            for group in sorted(caches):
                if group == "M0":
                    continue
                for key in ("unique_true_discoveries", "instance_recall", "report_precision",
                            "discovery_auc", "discoveries_per_meter",
                            "discoveries_per_100_steps", "duplicate_report_rate",
                            "redundant_search_distance_m", "repeated_observation_fraction"):
                    st = paired_stats(base_rows, caches[group]["per_episode"], key,
                                      f"{group} vs M0",
                                      higher_is_better=(key not in ("duplicate_report_rate",
                                                                    "redundant_search_distance_m",
                                                                    "repeated_observation_fraction")))
                    if st.get("n"):
                        paired_multi.append(st)
    write_csv(ART / "multi_metrics.csv", multi_metrics)
    write_csv(ART / "multi_episodes.csv", multi_episodes)
    write_csv(ART / "frontier_metrics.csv", frontier_rows)
    write_csv(ART / "paired_multi.csv", [
        {k: v for k, v in r.items() if k not in ("pairs", "scene_cluster_bootstrap_ci95")} |
        {"ci_low": r["scene_cluster_bootstrap_ci95"][0], "ci_high": r["scene_cluster_bootstrap_ci95"][1]}
        for r in paired_multi])
    # Evidence-quality CSV merge/copy if available.
    eq = RUNTIME / "analysis" / "evidence_quality_raw.csv"
    if eq.exists():
        shutil.copyfile(eq, ART / "evidence_quality.csv")
    elif (ART / "evidence_quality.csv").exists():
        pass
    # Concise manifest copy.
    (ART / "manifest.json").write_text(json.dumps(dict(
        experiment_manifest=manifest,
        single_metrics=single_metrics,
        multi_metrics=multi_metrics,
        paired_single=paired_single,
        paired_multi=paired_multi,
    ), indent=2))
    print(json.dumps(dict(single_rows=len(single_metrics), multi_rows=len(multi_metrics),
                          episodes=len(all_episodes), multi_episodes=len(multi_episodes)), indent=2))


if __name__ == "__main__":
    main()
