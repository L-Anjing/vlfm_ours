"""Evaluate N3-B2 against frozen N0/N1c/N3-B (new directory only)."""
from pathlib import Path
import json
import math
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'nav_n3'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import navdata as nd  # noqa: E402
import navdata_b2 as b2  # noqa: E402

# Route all legacy evaluator modules to the new B2 runtime/results roots.
nd.base = b2.B2_BASE
nd.dest = b2.B2_DEST
nd.hist = []
nd.fresh = ['N3_B2']
nd.path = b2.path
nd.data = b2.data

import lifetime  # noqa: E402,F401
import goal_audit  # noqa: E402

OLD = ROOT / 'results/nav_backend_n3'
DEST = b2.B2_DEST
BASE = b2.B2_BASE


def norm(a, b):
    return float(np.linalg.norm(np.asarray(a, float)[:2] - np.asarray(b, float)[:2]))


def wrap(h):
    return math.atan2(math.sin(h), math.cos(h))


def audit_all():
    for i in b2.tasks:
        goal_audit.single('N3_B2', i)
    goal_audit.aggregate()


def segments_for(method, segments_csv):
    q = pd.read_csv(segments_csv)
    return q[q.method == method]


def episode_row(i):
    p = b2.path('N3_B2', i)
    ep = json.loads((p / 'episode.json').read_text())
    tr = [json.loads(x) for x in (p / 'telemetry.jsonl').open()]
    ver_path = p / 'verification.json'
    ver = json.loads(ver_path.read_text()) if ver_path.exists() else {}
    first = ver.get('first_verified_step')
    auc = float((500 - int(first)) / 500) if first is not None else 0.0
    auc = max(0.0, min(1.0, auc))
    seq = [int(a) for a in ep['actions']]
    L = len(seq)
    disp = np.array([float(r.get('step_displacement_m', 0.0)) for r in tr])
    stop = int(L > 0 and seq[-1] == 0)
    false_stop = int(stop and not ep['success'])
    normal_stops = sum(
        1 for r in tr
        if r.get('mode') == 'navigate' and int(r['action']) == 0
        and (r.get('nav') or {}).get('raw_goal_xy') is not None
        and norm(r['pose'], r['nav']['raw_goal_xy']) < b2.pc.pointnav_stop_radius)
    stuck = sum((r.get('nav') or {}).get('status') == 'target_stuck_stop' for r in tr)
    recovery = sum(
        str((r.get('nav') or {}).get('status', '')).startswith(('geometric_', 'escape_'))
        for r in tr)
    legacy_fb = sum(bool((r.get('nav') or {}).get('legacy_fallback')) for r in tr)
    plans = json.loads((p / 'planner.json').read_text())
    ns = ep.get('nav_summary') or {}
    lrl = sum(seq[k:k + 3] == [2, 3, 2] for k in range(L - 2))
    rlr = sum(seq[k:k + 3] == [3, 2, 3] for k in range(L - 2))
    alt4 = sum(seq[k:k + 4] in ([2, 3, 2, 3], [3, 2, 3, 2]) for k in range(L - 3))
    rows = [dict(
        task=i, scene=ep.get('scene_name'), target=ep.get('target_category'),
        success=float(ep.get('success', 0.0)), spl=float(ep.get('spl', 0.0)),
        discovery_auc=auc, first_verified_step=first,
        verified_hit_count=len(ver.get('hit_steps', [])),
        steps=int(L), path_length_m=float(ep.get('path_length_m', 0.0)),
        collision_count=int(ep.get('collision_count', 0)),
        actual_self_collision=int(sum(
            int(r['action']) == 1 and float(r['step_displacement_m']) < 0.10
            for r in tr)),
        false_stop=false_stop, stop=stop,
        normal_stops=int(normal_stops), abnormal_stops=int(stop - normal_stops),
        stuck_stops=int(stuck), lrl=int(lrl), rlr=int(rlr), alternating4=int(alt4),
        turns=int(sum(a in (2, 3) for a in seq)),
        recovery_steps=int(recovery), legacy_fallback_steps=int(legacy_fb),
        no_progress_steps=int(np.sum(disp < 0.05)),
        explore_steps=int(ep.get('explore_steps', 0)),
        navigate_steps=int(ep.get('navigate_steps', 0)),
        nav_plans=int(plans.get('plans', 0)),
        nav_replans=int(plans.get('replans', 0)),
        explore_fallback_steps=int(plans.get('explore_fallback_steps', 0)),
        collision_blocks=int(plans.get('collision_blocks', 0)),
        target_abandons=int(plans.get('target_abandons', 0)),
        local_horizon_steps=int(plans.get('local_horizon_steps', 0)),
        unfreeze=int(plans.get('unfreeze', 0)),
        seconds=float(ep.get('seconds', 0.0)),
        mean_policy_latency_s=float(ep.get('mean_policy_latency_s', 0.0)),
    )]
    # planner diagnostics from telemetry attempts
    pdiag = []
    for j, x in enumerate(tr):
        for at in (x.get('nav') or {}).get('attempts', []):
            pl = at.get('plan')
            if not isinstance(pl, dict):
                continue
            pdiag.append(dict(
                method='N3_B2', task=i, mode=x.get('mode'), t=j,
                reason=at.get('reason'), kind=at.get('kind'),
                failure=pl.get('failure_reason'),
                expanded=pl.get('expanded_nodes'), generated=pl.get('generated_nodes'),
                pruned=pl.get('pruned'), ms=pl.get('search_time_ms'),
                path_m=pl.get('path_length_m'), turns=pl.get('turn_count'),
                actions=len(pl.get('actions', []))))
    # prediction accuracy, same definitions as the frozen N3 report
    future = []
    for j, x in enumerate(tr):
        z = x.get('nav') or {}
        tail = z.get('future', [])
        for h in (1, 5, 10, 25):
            if not tail or j + h >= len(tr):
                continue
            supported = len(tail) > h
            branch = next((l for l in range(j + 1, j + h)
                           if tr[l].get('mode') != x.get('mode') or
                           (tr[l].get('nav') or {}).get('plan_count') != z.get('plan_count')), None)
            same = supported and z.get('sequence', [])[:h] == seq[j:j + h]
            w = tr[j + h]
            future.append(dict(
                method='N3_B2', task=i, t=j, H=h, supported=supported,
                consistent=same, survived=same and branch is None,
                diverged=branch is not None,
                position=norm(w['pose'], tail[h]) if supported else None,
                heading=(np.rad2deg(abs(wrap(w['heading'] - tail[h][2])))
                         if supported else None),
                deviation=(max(norm(tr[j + k]['pose'], tail[k])
                               for k in range(1, h + 1)) if supported else None)))
    return rows, pdiag, future


def reach_rows(method, seg):
    out = []
    for scope, f in [
        ('all', seg),
        ('uncensored', seg[~seg.censored]),
        ('determinate', seg[seg.completion | seg.nav_failure]),
    ]:
        for k in ['physical', 'approach', 'productive', 'completion',
                  'nav_failure', 'planner_failure', 'controller_failure',
                  'switch', 'censored', 'ambiguous', 'external', 'unknown',
                  'observed_after', 'physical_50', 'physical_75',
                  'approach_50', 'approach_75']:
            flags = f[k].astype(bool)
            out.append(dict(
                method=method, scope=scope, measure=k,
                numerator=int(flags.sum()), denominator=int(len(flags)),
                micro=float(flags.mean()) if len(flags) else float('nan'),
                macro=float(f.groupby('task')[k].mean().mean()) if len(f) else float('nan'),
                macro_n=int(f.task.nunique()), excluded=int(len(seg) - len(f))))
    return out


def main():
    audit_all()
    episodes, pdiag, future = [], [], []
    for i in b2.tasks:
        e, p, f = episode_row(i)
        episodes += e
        pdiag += p
        future += f
    ep = pd.DataFrame(episodes).sort_values('task')
    ep.to_csv(DEST / 'episodes.csv', index=False)
    pd.DataFrame(pdiag).to_csv(DEST / 'planner_diagnostics.csv', index=False)
    fut = pd.DataFrame(future)
    fut.to_csv(BASE / 'pose_errors.csv', index=False)
    scores = []
    for (g, h), b in fut.groupby(['method', 'H']):
        for win, mask in [('issued', b.supported),
                          ('survived', b.survived),
                          ('replanned', b.supported & b.diverged)]:
            v = b[mask]
            scores.append(dict(
                method=g, H=int(h), window=win, n=int(len(v)),
                eligible=int(len(b)), consistent=int(v.consistent.sum()),
                survived=int(v.survived.sum()),
                mean_pos=v.position.mean(), median_pos=v.position.median(),
                p90=v.position.quantile(0.9), heading_deg=v.heading.mean(),
                trajectory_max=v.deviation.mean()))
    pred = pd.DataFrame(scores)
    pred.to_csv(DEST / 'prediction_accuracy.csv', index=False)

    # B2 frontier audit from replay/lifetime segments.
    seg_b2 = pd.read_csv(DEST / 'frontier_segments.csv')
    seg_b2 = seg_b2[seg_b2.method == 'N3_B2']
    reach = pd.DataFrame(reach_rows('N3_B2', seg_b2))
    # old comparison rows for N0 / N1c / N3_full
    old_seg = pd.read_csv(OLD / 'frontier_segments.csv')
    old_reach = []
    for m in ['N0', 'N1c', 'N3_full']:
        old_reach += reach_rows(m, old_seg[old_seg.method == m])
    pd.concat([pd.DataFrame(old_reach), reach], ignore_index=True).to_csv(
        DEST / 'frontier_reach_audit.csv', index=False)

    old_ep = pd.read_csv(OLD / 'episodes.csv')
    old_names = {'N0': 'N0', 'N1c': 'N1c', 'N3_full': 'N3-B'}
    comp = []
    for m, name in old_names.items():
        q = old_ep[old_ep.backend == m]
        s = old_seg[old_seg.method == m]
        comp.append(dict(
            method=name,
            success_n=int(q.success.sum()), sr=float(q.success.mean()),
            spl=float(q.spl.mean()), discovery_auc=float(q.discovery_auc.mean()),
            steps=float(q.steps.mean()), path_length_m=float(q.path_length_m.mean()),
            collisions=float(q.collision_count.mean()),
            false_stop_tasks=int(q.false_stop.sum()),
            lrl=int(q.lrl.sum()), rlr=int(q.rlr.sum()),
            recovery_steps=float(q.recovery_steps.mean()),
            legacy_fallback_steps=int(q.legacy_fallback_steps.sum()),
            frontier_completion=float(s.groupby('task').completion.mean().mean()),
            frontier_productive=float(s.groupby('task').productive.mean().mean()),
            frontier_nav_failure=float(s.groupby('task').nav_failure.mean().mean()),
            mean_plans=float(q.nav_plans.mean()), mean_replans=float(q.nav_replans.mean())))
    s = seg_b2
    comp.append(dict(
        method='N3-B2',
        success_n=int(ep.success.sum()), sr=float(ep.success.mean()),
        spl=float(ep.spl.mean()), discovery_auc=float(ep.discovery_auc.mean()),
        steps=float(ep.steps.mean()), path_length_m=float(ep.path_length_m.mean()),
        collisions=float(ep.collision_count.mean()),
        false_stop_tasks=int(ep.false_stop.sum()),
        lrl=int(ep.lrl.sum()), rlr=int(ep.rlr.sum()),
        recovery_steps=float(ep.recovery_steps.mean()),
        legacy_fallback_steps=int(ep.legacy_fallback_steps.sum()),
        frontier_completion=float(s.groupby('task').completion.mean().mean()) if len(s) else float('nan'),
        frontier_productive=float(s.groupby('task').productive.mean().mean()) if len(s) else float('nan'),
        frontier_nav_failure=float(s.groupby('task').nav_failure.mean().mean()) if len(s) else float('nan'),
        mean_plans=float(ep.nav_plans.mean()), mean_replans=float(ep.nav_replans.mean())))
    pd.DataFrame(comp).to_csv(DEST / 'comparison_metrics.csv', index=False)
    # per-task comparison
    task_rows = []
    for m, name in old_names.items():
        q = old_ep[old_ep.backend == m].set_index('task')
        for i in b2.tasks:
            row = q.loc[i]
            task_rows.append(dict(method=name, task=int(i), success=float(row.success),
                                  spl=float(row.spl), discovery_auc=float(row.discovery_auc),
                                  steps=int(row.steps), collisions=int(row.collision_count),
                                  false_stop=int(row.false_stop)))
    for _, row in ep.iterrows():
        task_rows.append(dict(method='N3-B2', task=int(row.task),
                              success=float(row.success), spl=float(row.spl),
                              discovery_auc=float(row.discovery_auc),
                              steps=int(row.steps), collisions=int(row.collision_count),
                              false_stop=int(row.false_stop)))
    pd.DataFrame(task_rows).to_csv(DEST / 'comparison_tasks.csv', index=False)
    # compact metrics table
    ep.mean(numeric_only=True).to_frame('N3_B2').to_csv(DEST / 'metrics.csv')
    print(pd.DataFrame(comp).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
