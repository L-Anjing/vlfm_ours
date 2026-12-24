"""Offline-only metrics and paired mechanism analysis from existing V2.3 logs."""
import csv
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/search_v2'))
from common_metrics import episode_common_metrics  # noqa: E402
DEST = ROOT / 'results/predictive_v23'
BASE = ROOT / 'runtime/predictive_v23/formal'
CELL_AREA = 1.0 / 400.0
BUDGET = 500


def jrows(path, default=None):
    p = Path(path)
    return [json.loads(x) for x in p.open()] if p.exists() else ([] if default is None else default)


def discovery_metrics(first_map, n):
    steps = sorted(int(v) for v in first_map.values())
    auc = sum(BUDGET - s for s in steps) / (BUDGET * n) if n else None
    return dict(unique=len(steps), recall=(len(steps) / n if n else None),
                auc=auc,
                d100=sum(s < 100 for s in steps),
                d200=sum(s < 200 for s in steps),
                d300=sum(s < 300 for s in steps),
                d500=sum(s < 500 for s in steps))


def multi_row(p, method, task):
    p = Path(p)
    done = json.loads((p / 'done.json').read_text())
    gt = json.loads((p / 'gt.json').read_text())
    n = int(gt['n'])
    first = gt.get('first', {})
    rep = discovery_metrics(first.get('report', {}), n)
    exp = discovery_metrics(first.get('exposure', {}), n)
    statuses = [x.get('status') for x in gt.get('reports', [])]
    true_n = sum(s == 'true' for s in statuses)
    false_n = sum(s == 'false' for s in statuses)
    cm = episode_common_metrics(jrows(p / 'common_observation.jsonl'),
                                list(first.get('report', {}).values()))
    acts = list(done.get('actions', []))
    col = sum(bool(x) for x in done.get('collision', []))
    path_len = float(sum(gt.get('path', [])))
    if path_len == 0 and len(acts):
        # common path length fallback (logged increments)
        path_len = float(cm['common_path_length_m'])
    sv = jrows(p / 'search_v2.jsonl')
    counts = {}
    for r in reversed(sv):
        d0 = r.get('decision')
        if isinstance(d0, dict) and d0.get('counts'):
            counts = d0.get('counts', {})
            break
    return dict(
        mode='multi', method=method, task=int(task), split='main' if int(task) < 24 else 'holdout',
        fixture_index=int(task), reachable_instances=n,
        unique_discoveries=rep['unique'], recall=rep['recall'],
        precision=(true_n / (true_n + false_n)) if (true_n + false_n) else None,
        discovery_auc=rep['auc'],
        effective_observation_auc=exp['auc'],
        effective_exposure_count=exp['unique'],
        discoveries_at_100=rep['d100'], discoveries_at_200=rep['d200'],
        discoveries_at_300=rep['d300'], discoveries_at_400=sum(s < 400 for s in map(int, first.get('report', {}).values())),
        discoveries_at_500=rep['d500'],
        collisions=col, executed_actions=len(acts), path_length_m=path_len,
        repeated_search_distance_m=cm['redundant_search_distance_m'],
        repeated_observation_fraction=cm['repeated_observation_fraction'],
        new_visual_area_m2=int(cm['new_footprint_cells']) * CELL_AREA,
        new_footprint_cells=int(cm['new_footprint_cells']),
        frontier_completion=None,
        frontier_decisions=int(counts.get('frontier_decisions', 0)),
        frontier_switches=int(counts.get('frontier_switches', 0)),
        frontier_holds=int(counts.get('frontier_holds', 0)),
        pointnav_resets=int(counts.get('pointnav_reset_count', 0)),
        verified_pose_error=float(gt.get('max_pose_error', 0.0)),
        collision_diff=int(gt.get('collision_diff', 0)),
        success=None, spl=None,
    )


def m0_rows():
    rows = {}
    for vf in sorted(glob.glob(str(ROOT / 'runtime/search_v2/multi_verified/multi_main/M0_*.json'))):
        d = json.loads(Path(vf).read_text())
        for ep in d.get('per_episode', []):
            gid = int(ep['fixture_index'])
            if gid >= 18:
                continue
            row = dict(
                mode='multi', method='M0', task=gid, split=ep['split'],
                fixture_index=gid, reachable_instances=ep['reachable_instances'],
                unique_discoveries=ep['unique_true_discoveries'],
                recall=ep['instance_recall'], precision=ep['report_precision'],
                discovery_auc=ep['discovery_auc'],
                effective_observation_auc=None,
                effective_exposure_count=None,
                discoveries_at_100=ep['discoveries_at_100'],
                discoveries_at_200=ep['discoveries_at_200'],
                discoveries_at_300=ep['discoveries_at_300'],
                discoveries_at_400=ep.get('discoveries_at_400'),
                discoveries_at_500=ep['discoveries_at_500'],
                collisions=None, executed_actions=ep['steps'],
                path_length_m=ep['path_length_m'],
                repeated_search_distance_m=ep['redundant_search_distance_m'],
                repeated_observation_fraction=ep['repeated_observation_fraction'],
                new_visual_area_m2=int(ep['common_new_footprint_cells']) * CELL_AREA,
                new_footprint_cells=int(ep['common_new_footprint_cells']),
                frontier_completion=None,
                frontier_decisions=None, frontier_switches=None, frontier_holds=None,
                pointnav_resets=None, verified_pose_error=None, collision_diff=None,
                success=ep.get('success'), spl=ep.get('spl'))
            # reconstruct collisions from logged trajectory/action if available
            shard = None
            for i in range(12):
                cand = ROOT / 'runtime/search_v2/multi_main' / f'M0_s{i}'
                sp = cand / 'shard_spec.json'
                if sp.exists() and json.loads(sp.read_text()).get('task_indices') == [gid]:
                    shard = cand
                    break
            if shard is not None:
                eps = jrows(shard / 'episodes.jsonl')
                sv = jrows(shard / 'search_v2.jsonl')
                if eps:
                    acts = eps[0].get('actions', [])
                    row['executed_actions'] = len(acts)
                    poses = [r.get('pose') for r in sv if r.get('pose') is not None]
                    if len(poses) >= 2:
                        xy = np.asarray([[q[0], q[1]] for q in poses], float)
                        delta = np.linalg.norm(np.diff(xy, axis=0), axis=1)
                        aa = list(acts)[:len(delta)]
                        row['collisions'] = int(sum(1 for a, dd in zip(aa, delta)
                                                    if a == 1 and dd < 0.249))
                    counts = {}
                    for r0 in reversed(sv):
                        d0 = r0.get('decision')
                        if isinstance(d0, dict) and d0.get('counts'):
                            counts = d0.get('counts', {})
                            break
                    row['frontier_decisions'] = counts.get('frontier_decisions')
                    row['frontier_switches'] = counts.get('frontier_switches')
                    row['frontier_holds'] = counts.get('frontier_holds')
                    row['pointnav_resets'] = counts.get('pointnav_reset_count')
            rows[gid] = row
    return rows


def load_multi_rows():
    state = json.loads((DEST / 'progress.json').read_text())
    rows = []
    for key, v in state.items():
        if not isinstance(v, dict) or v.get('status') != 'completed':
            continue
        mode, g, i = key.split('_')
        if mode != 'multi':
            continue
        p = Path(v['path'])
        if (p / 'gt.json').exists() and (p / 'done.json').exists():
            rows.append(multi_row(p, g, int(i)))
    return rows


def summarize(rows, tasks=None):
    df = pd.DataFrame(rows)
    if tasks is not None:
        df = df[df.task.isin(tasks)]
    out = []
    for g in ['M0', 'C', 'E', 'F', 'G', 'H']:
        b = df[df.method == g]
        if not len(b):
            continue
        r = dict(method=g, tasks=len(b), task_set=' '.join('%02d' % x for x in sorted(b.task)))
        for k in ['reachable_instances', 'unique_discoveries', 'recall', 'precision',
                  'discovery_auc', 'effective_observation_auc',
                  'discoveries_at_100', 'discoveries_at_200', 'discoveries_at_300',
                  'discoveries_at_500', 'collisions', 'executed_actions',
                  'repeated_search_distance_m', 'repeated_observation_fraction',
                  'new_visual_area_m2', 'frontier_completion', 'frontier_decisions',
                  'frontier_switches', 'frontier_holds']:
            vals = [float(x) for x in b[k].tolist() if x is not None and not (isinstance(x, float) and math.isnan(x))]
            r[k] = float(np.mean(vals)) if vals else None
        out.append(r)
    return pd.DataFrame(out)


def current_tables():
    rows = load_multi_rows()
    m0 = m0_rows()
    rows += list(m0.values())
    pd.DataFrame(rows).sort_values(['method', 'task']).to_csv(DEST / 'multi_per_task.csv', index=False)
    shared = sorted(set.intersection(*[set(int(r['task']) for r in rows if r['method'] == g)
                                       for g in ['C', 'E', 'F', 'G', 'H']]) & {int(x) for x in m0})
    cur = summarize(rows, shared)
    cur.to_csv(DEST / 'multi_main_12_comparison.csv', index=False)
    all_tasks = sorted(set.intersection(*[set(int(r['task']) for r in rows if r['method'] == g)
                                          for g in ['C', 'E', 'F', 'G', 'H']]))
    full = summarize(rows, all_tasks)
    full.to_csv(DEST / 'multi_full_comparison.csv', index=False)
    return cur, full, shared, all_tasks


if __name__ == '__main__':
    cur, full, shared, all_tasks = current_tables()
    print('shared tasks', shared)
    print(cur.round(3).to_string(index=False))
    print('\nfull completed tasks', all_tasks)
