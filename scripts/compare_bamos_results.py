#!/usr/bin/env python3
"""Strict paired comparison; missing/incompatible episodes are never imputed."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def validate_runs(directories):
    """Refuse partial or confounded comparisons before writing any results."""
    import yaml
    shared = []
    for mode, directory in directories.items():
        root = Path(directory)
        completed = root / 'COMPLETED.json'
        if not completed.exists() or json.loads(completed.read_text()).get('status') != 'completed':
            raise ValueError(f'incomplete run: {root}')
        metadata = json.loads((root / 'run_metadata.json').read_text())
        config = yaml.safe_load((root / 'hydra/.hydra/config.yaml').read_text())
        bamos = dict(metadata['bamos'])
        if bamos['mode'] != mode:
            raise ValueError(f'wrong mode for {root}: expected {mode}')
        for name in ('enabled', 'mode', 'information_gain_enabled'):
            bamos.pop(name)
        # These paths must differ because every run owns its writable outputs.
        for name in ('tensorboard_dir', 'video_dir', 'checkpoint_folder', 'log_file'):
            config['habitat_baselines'].pop(name, None)
        records, _, _ = load(root)
        expected = config['habitat_baselines']['test_episode_count']
        if expected > 0 and len(records) != expected:
            raise ValueError(f'episode count mismatch: {root}')
        if any(e['mode'] != mode or e['seed'] != bamos['random_seed'] for e in records.values()):
            raise ValueError(f'episode mode/seed mismatch: {root}')
        shared.append((config, bamos, {k: metadata[k] for k in (
            'python', 'torch', 'cuda_build', 'policy', 'pointnav_weights', 'model_ports')}))
    if any(item != shared[0] for item in shared[1:]):
        raise ValueError('simulator/dataset/policy/detector/search configurations differ')


def load(directory):
    p = Path(directory)
    episodes = [json.loads(l) for l in (p / 'episodes.jsonl').open()]
    records = {(e['scene_id'], str(e['episode_id']), e['seed']): e for e in episodes}
    if len(records) != len(episodes): raise ValueError(f'duplicate episodes: {p}')
    events = [json.loads(l) for l in (p / 'observations.jsonl').open()] if (p / 'observations.jsonl').exists() else []
    rankings = [json.loads(l) for l in (p / 'rankings.jsonl').open()] if (p / 'rankings.jsonl').exists() else []
    return records, events, rankings


def summarize(directory):
    records, events, rankings = load(directory)
    episodes = list(records.values())
    if not episodes: raise ValueError('no complete episodes')
    telemetry = [e.get('evaluation_observation_counts') for e in episodes]
    telemetry_complete = all(x is not None for x in telemetry)
    igs = [c['information_gain'] for r in rankings for c in r['candidates']]

    def mean(key):
        return statistics.mean(e[key] for e in episodes)

    return {
        'episodes':
        len(episodes),
        'success_rate':
        mean('success'),
        'spl':
        mean('spl'),
        'distance_traveled_m':
        mean('path_length'),
        'episode_steps':
        mean('episode_steps'),
        'first_target_detection_step_mean':
        statistics.mean(x for e in episodes if (x := e['first_target_detection_step']) is not None) if any(
            e['first_target_detection_step'] is not None for e in episodes) else None,
        'first_true_detection_step':
        None,
        'valid_observation_count':
        sum(x['valid'] for x in telemetry) if telemetry_complete else sum(e['status'] != 'INVALID_OBSERVATION'
                                                                          for e in events) if events else None,
        'invalid_observation_count':
        sum(x['invalid'] for x in telemetry) if telemetry_complete else sum(e['status'] == 'INVALID_OBSERVATION'
                                                                            for e in events) if events else None,
        'repeated_observation_count':
        sum(x['repeated']
            for x in telemetry) if telemetry_complete else sum(e['acceptance_reason'] in ('correlated_pose',
                                                                                          'duplicate_frame')
                                                               for e in events) if events else None,
        'frontier_decisions':
        len(rankings),
        'joint_top_rank_changes':
        sum(r['original_top_frontier'] != r['joint_top_frontier'] for r in rankings),
        'joint_postprocessing_selection_changes':
        sum(r['original_selected_frontier'] != r['joint_selected_frontier'] for r in rankings),
        'actual_selection_changes':
        sum(r['selection_changed_from_original'] for r in rankings),
        'mean_information_gain_nats':
        statistics.mean(igs) if igs else None,
        'nonzero_ig_candidates':
        sum(g > 1e-12 for g in igs),
        'mean_ranking_latency_s':
        statistics.mean(r['latency_s'] for r in rankings) if rankings else None,
        'mean_detection_decision_latency_s':
        mean('mean_action_latency_s'),
        'mean_full_policy_latency_s':
        mean('mean_full_policy_latency_s') if all('mean_full_policy_latency_s' in e for e in episodes) else None,
        'gpu_memory_peak_mib':
        max(e['gpu_memory_peak_mib'] for e in episodes),
        'fallback_counts': {
            reason: sum(r['fallback_reason'] == reason for r in rankings)
            for reason in sorted({r['fallback_reason']
                                  for r in rankings})
        }
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ('baseline', 'shadow', 'active'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    directories = {k: getattr(args, k) for k in ('baseline', 'shadow', 'active')}
    validate_runs(directories)
    data = {k: load(v)[0] for k, v in directories.items()}
    keys = set(data['baseline'])
    if not all(set(v) == keys for v in data.values()):
        raise ValueError('episode/scene/seed sets differ; paired comparison refused')
    summary = {k: summarize(v) for k, v in directories.items()}
    paired = []
    for key in sorted(keys):
        b, s, a = (data[k][key] for k in ('baseline', 'shadow', 'active'))
        paired.append({
            'scene_id': key[0],
            'episode_id': key[1],
            'seed': key[2],
            'shadow_actions_identical': b['actions'] == s['actions'],
            'active_actions_changed': b['actions'] != a['actions'],
            'baseline_success': b['success'],
            'shadow_success': s['success'],
            'active_success': a['success'],
            'baseline_spl': b['spl'],
            'shadow_spl': s['spl'],
            'active_spl': a['spl'],
            'baseline_steps': b['episode_steps'],
            'shadow_steps': s['episode_steps'],
            'active_steps': a['episode_steps']
        })
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'inputs.json').write_text(json.dumps({k:str(Path(v).resolve()) for k,v in directories.items()},indent=2))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out / 'paired.json').write_text(json.dumps(paired, indent=2))
    with (out / 'paired.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=paired[0])
        w.writeheader()
        w.writerows(paired)
    print(json.dumps(summary, indent=2))
    print('shadow identical:', all(p['shadow_actions_identical'] for p in paired))
    print('active changed episodes:', sum(p['active_actions_changed'] for p in paired))


if __name__ == '__main__': main()
