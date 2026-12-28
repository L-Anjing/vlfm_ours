"""Algebraic addendum to the existing frozen summary. Publish verified cached videos after scoring."""
from __future__ import annotations

from collections import defaultdict
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.eval.evaluate_offline_semantic_decisions import (
    ACTIVE, CACHE, OUT, QUERIES, STRENGTHS, PrefixRegistry, lines,
    method_scores, pairs, require, write_json,
)
from vlfm.nbv.multitarget import evaluate_multitarget_episode, point_to_aabb_distance_3d
from vlfm.nbv.search_verify_nbv import GoalLifecycleConfig

BASE = ACTIVE / "baselines_and_semantic_ablation_2026-12-26/expected_area_reobs_uniform"
MATCHED = "Regional Gain-Matched"
REGIONAL = "Regional Semantic"
EXTENDED = "Regional + Extrapolation"
GATES = GoalLifecycleConfig()
SLICES = ("All", "Cold Start", "Directional Ambiguity", "Post-Detection")
EXECUTIONS = ("Stateless", "Stateful")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scale_match(decisions):
    """One global mean absolute perturbation match. Inputs deliberately exclude labels."""
    sums = np.zeros((2, len(QUERIES)))
    squares = np.zeros_like(sums)
    views = 0
    for decision in decisions:
        signals = np.asarray(decision["confidence"])[:, None] * np.asarray(decision["relevance"])
        known = np.array([p["known_mass"] for p in decision["probes"]])
        unseen = np.array([p["unknown_mass"] for p in decision["probes"]])
        shifts = np.stack((known @ signals, (known + unseen) @ signals))
        sums += np.abs(shifts).sum(1)
        squares += (shifts**2).sum(1)
        views += len(known)
    require(views and sums[0].sum() > 1e-14, "No known perturbation to scale")
    scale = sums[1].sum()/sums[0].sum()
    stats = {}
    for name, idx, factor in ((REGIONAL, 0, 1.), (MATCHED, 0, scale), (EXTENDED, 1, 1.)):
        stats[name] = dict(mean_absolute=.5 * factor * sums[idx].mean()/views,
                           rms=.5 * factor * np.sqrt(squares[idx].mean()/views),
                           mean_absolute_by_query=dict(zip(QUERIES, .5 * factor * sums[idx]/views)))
    return dict(constant=scale, candidate_viewpoints=views, query_count=len(QUERIES),
                effective_strengths={str(x): x*scale for x in STRENGTHS}, at_default_strength=stats,
                residual=stats[MATCHED]["mean_absolute"]-stats[EXTENDED]["mean_absolute"])


def previous_goals(records):
    """Return the prefix strictly before each step, preserving the last global anchor across local queues."""
    prev = None
    result = []
    for row in records:
        result.append(prev)
        info = row.get("nbv_decision") or {}
        if info.get("chosen_goal_xy") is not None:
            prev = info["chosen_goal_xy"] if info["decision"] == "global_frontier" else None
    return result


def active_probe(decision, previous):
    # On margin switches the previous anchor passed the physical guard; compare with its
    # penalty before resolving the switch. Never use the new post-switch anchor here.
    if previous is None or decision["reason"] not in {
        "hold_hysteresis", "resume_stashed_goal", "hysteresis_margin_switch"
    }:
        return None
    probes = decision["probes"]
    distances = np.linalg.norm(np.array([p["anchor"] for p in probes]) - previous, axis=1)
    # Snapshot probe order is descending Uniform score. Resolve duplicate anchor ties physically.
    idx = int(distances.argmin())
    if distances[idx] > GATES.goal_match_radius_m or probes[idx]["gain"] < GATES.min_hold_gain:
        return None
    return probes[idx]


def penalized(decision, active):
    if active is None:
        return decision
    return dict(decision, probes=[
        dict(p, uniform=p["uniform"] - GATES.delta_switch * (not np.array_equal(p["anchor"], active["anchor"])))
        for p in decision["probes"]])


def slices(decision, registered):
    points = np.array(decision["anchors"])
    left, right = np.triu_indices(len(points), 1)
    separation = np.linalg.norm(points[left]-points[right], axis=1)
    relative = points - decision["xy"]
    norms = np.linalg.norm(relative, axis=1)
    cosine_test = np.einsum("ij,ij->i", relative[left], relative[right])
    ambiguous = (separation <= 2.5) | (cosine_test > np.cos(np.pi/4)*norms[left]*norms[right])
    return np.array([True, np.count_nonzero(np.array(decision["confidence"]) >= .25) == 1,
                     ambiguous.any(), registered >= 1])


def alternatives(decision, alpha, permutations, scale):
    for name, scores, support, bound in method_scores(decision, alpha, permutations):
        yield name, scores, support, bound
        if name == REGIONAL:
            # Apply scale before maximizing over probes of a branch.
            yield next((MATCHED, scaled, coverage, feasible)
                       for title, scaled, coverage, feasible in method_scores(
                           decision, alpha * scale, permutations) if title == REGIONAL)


def blocked(utility, raw, held, raw_ref, held_ref):
    """A blocked flip reverts to the stateful Uniform branch; a redirected flip is separate."""
    delta = utility[raw]-utility[raw_ref]
    reverted = (raw != raw_ref) & (held == held_ref) & (raw != held)
    return reverted & (delta > 1e-12), reverted & (delta < -1e-12)


def flip_outcomes(utility, raw, held, raw_ref, held_ref):
    """Account for raw corrections still reached by Uniform under hysteresis."""
    correct, incorrect = blocked(utility, raw, held, raw_ref, held_ref)
    baseline_catches_up = (raw != raw_ref) & (raw == held_ref) & (held == raw)
    redirected = (raw != raw_ref) & (held != raw) & (held != held_ref)
    delta = utility[raw] - utility[raw_ref]
    return {
        "Correct flips blocked": correct,
        "Incorrect flips blocked": incorrect,
        "Net blocked benefit": correct.astype(float)-incorrect.astype(float),
        "Utility of blocked flips": delta*(correct | incorrect),
        "Correct flips also selected by held Uniform": baseline_catches_up & (delta > 1e-12),
        "Incorrect flips also selected by held Uniform": baseline_catches_up & (delta < -1e-12),
        "Correct flips redirected": redirected & (delta > 1e-12),
        "Incorrect flips redirected": redirected & (delta < -1e-12),
    }


def evaluate(decision, previous, permutations, scale, alpha):
    """Return one vector per method/query/state, averaging 100 shuffle replicates last."""
    utility, density = np.array(decision["utility"]), np.array(decision["density"])
    confidence = np.asarray(decision["confidence"])
    regimes = np.asarray(decision["regimes"])
    active = active_probe(decision, previous)
    original = list(alternatives(decision, alpha, permutations, scale))
    held = (list(alternatives(penalized(decision, active), alpha, permutations, scale))
            if active is not None else original)
    raw_ref, held_ref = [int(np.argmax(scores[0][1][0])) for scores in (original, held)]
    require(raw_ref == 0, "Uniform snapshot is not in descending score order")
    names, vectors = [], []
    for (name, raw, support, feasible), (_, state, _, _) in zip(original, held):
        names.append(name)
        winners = [values.argmax(axis=-1).reshape(-1, len(QUERIES)) for values in (raw, state)]
        outcome = flip_outcomes(utility, *winners, raw_ref, held_ref)
        estimates = []
        for values, selected, ref in zip((raw, state), winners, (raw_ref, held_ref)):
            delta = utility[selected] - utility[ref]
            better, worse = (delta > 1e-12).astype(float), (delta < -1e-12).astype(float)
            utility_pairs = pairs(utility, regimes, values)
            density_pairs = pairs(density, regimes, values)
            dist = np.array([next(p["distance"] for p in decision["probes"] if p["branch"] == i)
                             for i in range(len(utility))])
            far = (dist > dist[ref]) & (utility > 0)
            near = (dist < dist[ref]) & (utility == 0)
            metrics = {
                "Utility PairAcc": utility_pairs.get("All", np.nan),
                "Density PairAcc": density_pairs.get("All", np.nan),
                "Pure Context PairAcc": utility_pairs.get("Pure Context", np.nan),
                "Top choice changed": selected != ref,
                "Effective corrections": better,
                "Damaging flips": worse,
                "Net correction": better-worse,
                "Branch utility gain": delta,
                "Skip low value near branch": far[selected] if utility[ref] == 0 and far.any() else np.nan,
                "Reverse error": near[selected] if utility[ref] > 0 and near.any() else np.nan,
                "Pre-selection evidence": np.any(confidence >= .25),
                "Uniform choice evidence": confidence[ref] >= .25,
                "Post-selection evidence": confidence[selected] >= .25,
                **outcome,
                "Decision changed by hysteresis": winners[0] != winners[1],
                "Hysteresis utility change": utility[winners[1]]-utility[winners[0]],
                "Support coverage": support if support is not None else np.nan,
                "Stateless flip feasibility": feasible if feasible is not None else np.nan,
            }
            # For shuffles these evidence fields always describe real support at the selected anchor.
            estimates.append(np.stack([np.broadcast_to(value, selected.shape).mean(0)
                                       for value in metrics.values()], axis=-1))
        vectors.append(np.stack(estimates))
    return names, list(metrics), np.stack(vectors), active, held_ref


def overlap(row, records, endpoint, targets):
    """Use the original miss classification; compare only against earlier, prefix-matched TPs."""
    gt = [dict(obj, center_3d=obj["center_episodic"]) for obj in targets]
    final = evaluate_multitarget_episode(endpoint["registered_instances"], gt)
    matched = {match["gt_idx"] for match in final["matches"]}
    require(len(matched) == row["frozen_tp"], "endpoint mismatch")
    missed = sorted(set(range(len(gt))) - matched)
    if not missed:
        return []
    prefix = PrefixRegistry(targets)
    nearby = {idx: [] for idx in missed}
    prior = []
    for rec in records:
        clouds = [event["cloud_centroid"] for event in rec["sam_cloud_events"]
                  if event["accepted"] and event["cloud_centroid"] is not None]
        if not clouds:
            continue
        for index in missed:
            center, size = np.array(gt[index]["center_3d"]), gt[index]["aabb_sizes_3d"]
            close = [cloud for cloud in clouds if point_to_aabb_distance_3d(cloud, center, size) <= 1.]
            if close:
                distances = [float(np.linalg.norm(center-pos)) for pos in prior]
                nearby[index].append(dict(step=rec["step"],
                    center=any(d <= 1. for d in distances),
                    box=any(point_to_aabb_distance_3d(pos, center, size) <= 1. for pos in prior),
                    cloud=any(np.linalg.norm(pos-cloud) <= 1. for pos in prior for cloud in close),
                    nearest=min(distances, default=None)))
        prefix.update(rec, np.array(rec["pose_xy"]))
        matches = evaluate_multitarget_episode([obj.to_dict() for obj in prefix.registry.instances], gt)["matches"]
        prior = [prefix.registry.instances[item["reg_idx"]].centroid_3d.copy() for item in matches]
    result = []
    xy = np.array([rec["pose_xy"] for rec in records])
    for idx, events in nearby.items():
        center, size = np.array(gt[idx]["center_3d"]), np.array(gt[idx]["aabb_sizes_3d"])
        if not events or np.linalg.norm(xy-center[:2], axis=1).min() > 5/np.cos(np.deg2rad(39.5))+np.linalg.norm(size[:2]/2):
            continue
        result.append(dict(episode=row["episode"], object_id=gt[idx]["object_id"],
                           first_cloud_step=events[0]["step"], first_center=events[0]["center"],
                           first_box=events[0]["box"], first_cloud=events[0]["cloud"],
                           any_center=any(ev["center"] for ev in events),
                           any_box=any(ev["box"] for ev in events), any_cloud=any(ev["cloud"] for ev in events),
                           nearest_prior_metres=min((ev["nearest"] for ev in events if ev["nearest"] is not None),
                                                    default=None)))
    return result


def stats(sample, totals, metric):
    valid = np.isfinite(sample)
    if not valid.any():
        return None
    values = sample[valid]
    # Shared deterministic episode resamples for each common support, never resample frames.
    if len(values) not in BOOTSTRAPS:
        BOOTSTRAPS[len(values)] = np.random.default_rng(100).integers(len(values), size=(5000, len(values)))
    lower, upper = np.quantile(values[BOOTSTRAPS[len(values)]].mean(axis=1), [.025, .975])
    result = dict(mean=values.mean(), lower=lower, upper=upper, episodes=len(values), decisions=int(totals.sum()))
    if metric in ("Effective corrections", "Damaging flips", "Net blocked benefit") or " flips " in metric:
        result["count"] = round(float(values @ totals[valid]), 6)
    return result


BOOTSTRAPS = {}


def summarize(samples, names, fields, original, query, split):
    # Each sample contains a decision matrix, membership masks, and recording checks.
    output = {}
    support = np.concatenate([x[2] for x in samples])
    output["execution_audit"] = dict(zip(
        ("eligible_prior", "stateless_agrees_with_log", "stateful_agrees_with_log",
         "pre_selection_any", "pre_selection_incumbent", "post_selection_logged", "followup_observable",
         "post_selection_followup"), support.sum(0).astype(int).tolist()))
    output["execution_audit"]["decisions"] = len(support)
    for ordinal, label in enumerate(SLICES):
        sums, counts = [], []
        for data, mask, _ in samples:
            chosen = data[mask[:, ordinal]]
            sums.append(np.nansum(chosen, axis=0))
            counts.append(np.isfinite(chosen).sum(axis=0))
        counts = np.array(counts)
        means = np.divide(sums, counts, where=counts > 0, out=np.full_like(sums, np.nan))
        result = output[label] = dict(decisions=int(counts[:, 0, 0, 0, fields.index("Net correction")].sum()))
        for state, execution in enumerate(EXECUTIONS):
            by_query = result[execution] = {}
            for prompt, title in enumerate(QUERIES):
                methods = by_query[title] = {}
                for method, name in enumerate(names):
                    row = methods[name] = {}
                    for column, metric in enumerate(fields):
                        if ordinal and metric not in ("Utility PairAcc", "Density PairAcc", "Net correction",
                                                      "Branch utility gain"):
                            continue
                        if state == 0 and (" flips " in metric or metric in (
                                "Net blocked benefit", "Decision changed by hysteresis",
                                "Hysteresis utility change", "Utility of blocked flips")):
                            continue
                        if state and metric == "Stateless flip feasibility":
                            continue
                        sample = means[:, method, state, prompt, column]
                        total = counts[:, method, state, prompt, column]
                        row[metric] = stats(sample, total, metric)
                        if metric == "Branch utility gain" and name == EXTENDED:
                            diff = sample - means[:, names.index(MATCHED), state, prompt, column]
                            row["Paired utility difference from Regional Gain-Matched"] = stats(diff, total, metric)
                    if not ordinal and not state and name != MATCHED:
                        frozen = original[split]["spatial"][title]["0.5"][name]
                        for key in ("Net correction", "Branch utility gain", "Top choice changed"):
                            require(abs(row[key]["mean"]-frozen[key]["mean"]) < 1e-10, f"stateless mismatch {key}")
        print(split, label, result["decisions"], query)
        for method in (REGIONAL, MATCHED, EXTENDED):
            print(method, [[round(result[state][query][method][key]["mean"], 6)
                            if result[state][query][method][key] else None
                            for key in ("Utility PairAcc", "Net correction", "Branch utility gain")]
                           for state in EXECUTIONS])
    return output


def evaluate_episode(decisions, records, episode, scale):
    previous = previous_goals(records)
    random = np.random.default_rng(100 + episode)
    audit, results, masks = [], [], []
    strength_rows = defaultdict(list)
    for pos, decision in enumerate(decisions):
        t = decision["step"]
        confidence = np.array(decision["confidence"])
        permutations = np.array([random.permutation(len(confidence)) for _ in range(100)])
        names, fields, values, active, held_ref = evaluate(decision, previous[t], permutations, scale, .50)
        masks.append(slices(decision, records[t]["mt_n_registered"]))
        results.append(values)
        # Use the nearest raw probe to match the recorded post-selection anchor even when
        # the 1.5 m branch clustering placed a different representative at its centre.
        logged = min(decision["probes"], key=lambda p: np.linalg.norm(
            np.subtract(p["anchor"], decision["actual_anchor"])))
        require(np.linalg.norm(np.subtract(logged["anchor"], decision["actual_anchor"])) <=
                GATES.goal_match_radius_m, "unmatched recorded choice")
        picked = logged["branch"]
        followup = None
        # Retrospective only: the next retained observation on a still-held logged anchor.
        if pos+1 < len(decisions):
            nxt = decisions[pos+1]
            if records[t]["nbv_decision"]["goal_id"] == records[nxt["step"]]["nbv_decision"]["goal_id"]:
                gap = np.linalg.norm(np.asarray(nxt["anchors"])-decision["actual_anchor"], axis=1)
                if min(gap) <= GATES.goal_match_radius_m:
                    followup = nxt["confidence"][int(gap.argmin())] >= .25
        audit.append([active is not None, picked == 0, picked == held_ref, np.any(confidence >= .25),
                      active is not None and confidence[active["branch"]] >= .25, confidence[picked] >= .25,
                      followup is not None, bool(followup)])
        # Reuse the existing sweep for both unchanged regional methods. Add the matched control.
        for alpha in STRENGTHS:
            scores, coverage, bound = next((s, c, b) for name, s, c, b in method_scores(
                decision, alpha*scale, permutations) if name == REGIONAL)
            utility = np.asarray(decision["utility"])
            chosen = np.argmax(scores, axis=-1)
            gain = utility[chosen]-utility[0]
            better, worse = (gain > 1e-12).astype(float), (gain < -1e-12).astype(float)
            pair = pairs(utility, np.asarray(decision["regimes"]), scores)
            dist = np.array([next(p["distance"] for p in decision["probes"] if p["branch"] == i)
                             for i in range(len(utility))])
            far = (dist > dist[0]) & (utility > 0)
            near = (dist < dist[0]) & (utility == 0)
            extra = {}
            if utility[0] == 0 and far.any():
                extra["Skip low value near branch"] = far[chosen]
            if utility[0] > 0 and near.any():
                extra["Reverse error"] = near[chosen]
            if "Pure Context" in pair:
                extra["Pure Context PairAcc"] = pair["Pure Context"]
            for key, val in {"Net correction": better-worse, "Effective corrections": better,
                             "Damaging flips": worse, "Branch utility gain": gain,
                             "Top choice changed": chosen != 0, "Support coverage": coverage,
                             "Flip feasibility": bound, **extra}.items():
                strength_rows[str(alpha), key].append(np.broadcast_to(val, (len(QUERIES),)))
    return names, fields, (np.array(results), np.array(masks), np.array(audit)), strength_rows


def update():
    manifest = json.loads((OUT / "manifest.json").read_text())
    require(manifest["status"] == "Complete" and len(manifest["completed"]) == 24, "need complete frozen snapshots")
    summary_path = OUT / "summary.json"
    before = sha(summary_path)
    summary = json.loads(summary_path.read_text())
    targets = json.loads((ACTIVE / "gt_instances_cache.json").read_text())
    endpoints = {ep["ep_idx"]: ep for ep in lines(BASE / "episodes_summary.jsonl")}
    snapshots, hashes = [], {}
    for row in manifest["completed"]:
        index = row["episode"]
        file = CACHE / f"episode_{index:02d}/decisions.json.gz"
        hashes[str(index)] = sha(file)
        with gzip.open(file) as stream:
            saved = json.load(stream)
        require(saved["version"] == manifest["version"] and len(saved["decisions"]) == row["decisions"],
                "stale snapshot")
        snapshots.append((row, saved["decisions"]))
    calibration = scale_match(d for _, decisions in snapshots for d in decisions)
    print("Frozen perturbation calibration", calibration)
    reports, misses = [], []
    for row, decisions in snapshots:
        index = row["episode"]
        path = BASE / f"episodes/ep_{index:03d}/steps.jsonl"
        require(sha(path) == row["trace_hash"], "trace changed")
        records = lines(path)
        names, fields, sample, sweep = evaluate_episode(decisions, records, index, calibration["constant"])
        reports.append((row["targets"], sample, sweep))
        if row["targets"] >= 2:
            key = row["scene"] + "::" + str(endpoints[index]["episode_id"])
            misses.extend(overlap(row, records, endpoints[index], targets[key]))
    require(len(misses) == 24, "nearby-cloud cohort changed")
    counts = {field: sum(item[field] for item in misses) for field in
              ("first_center", "first_box", "first_cloud", "any_center", "any_box", "any_cloud")}
    print("Prior TP overlap", counts)
    addendum = dict(calibration=calibration, frozen_snapshot_sha256=hashes, implementation_sha256=sha(Path(__file__)),
                    passive_overlap=dict(misses=len(misses), counts=counts, instances=misses),
                    definitions=[
                        "Single constant over all 24 episodes, all probes and six queries, matching mean absolute perturbation. RMS reported separately. No labels used.",
                        "Primary strength 0.50. Units are fractions unless marked count. PairAcc excludes equal labels and gives prediction ties half credit. Episode macro with paired percentile intervals, 5000 resamples.",
                        "Each snapshot resets to the prior logged anchor. Physical remaining gain >=0.12, nearest probe within 0.85 m, logged hold, resume or eligible margin switch. Other anchors pay 0.15 before maximizing over probes. Single-step score test only. No cooldown rollout.",
                        "Utility changes compare with Uniform under the same execution rule. Blocked = raw semantic flip changing back to stateful Uniform. Positive net blocked benefit counts useful minus harmful flips prevented, i.e. foregone benefit. Raw counts include fractional shuffle expectations.",
                        "Pre = any active branch at scoring; post = selected branch at same time. Both use real regional confidence >=0.25. Followup is retrospective only at the next retained same-goal snapshot within match radius.",
                        "Slices may overlap. Cold Start = exactly one supported branch. Directional Ambiguity = any pair <=2.5 m apart or bearing separation <45 degrees from robot. Post-Detection uses current registered count including false positives.",
                        "Nearby-cloud cohort uses original canonical Hungarian misses and accepted cloud to GT box <=1 m. For each event, only strictly earlier, prefix-matched TP centroids from stored sampled clouds count. Center, box and cloud measure 3D distance <=1 m to missed GT center, its canonical box or nearby accepted cloud respectively. No association error is inferred."
                    ])
    for split, limit in (("MT-17", 2), ("Valid-23", 1)):
        query = summary[split]["descriptive_best_non_handcrafted"]
        inputs = [(sample, sweep) for n, sample, sweep in reports if n >= limit]
        addendum[split] = summarize([sample for sample, _ in inputs], names, fields, summary, query, split)
        for key in sorted(set().union(*(sweep for _, sweep in inputs))):
            alpha, metric = key
            included = [sweep[key] for _, sweep in inputs if key in sweep]
            sizes = np.array([len(items) for items in included])
            means = np.stack([np.mean(items, axis=0) for items in included])
            for column, title in enumerate(QUERIES):
                block = summary[split]["spatial"][title][alpha].setdefault(MATCHED, {})
                block[metric] = stats(means[:, column], sizes, metric)
    summary["Cached decision diagnostics"] = addendum
    require(sha(summary_path) == before, "summary changed during scoring")
    write_json(summary_path, summary)
    print("Updated", summary_path)


if __name__ == "__main__":
    with (CACHE / "study.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        from scripts.eval.publish_semantic_offline import finalize_study
        update()
        finalize_study()
