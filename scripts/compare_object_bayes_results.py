#!/usr/bin/env python3
"""Pair strict ObjectNav runs; truth-dependent metrics remain unavailable."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import yaml
from compare_bamos_results import load,summarize


def compare(dirs,out):
    data={};summaries={};configs=[]
    modes={'baseline':'baseline','shadow':'bayes_shadow','active':'bayes_active'}
    for name,directory in dirs.items():
        root=Path(directory)
        if json.loads((root/'COMPLETED.json').read_text()).get('status')!='completed':raise ValueError('incomplete run')
        metadata=json.loads((root/'run_metadata.json').read_text())
        if metadata['object_bayes']['mode']!=modes[name]:raise ValueError('wrong object mode')
        if metadata['bamos']['enabled'] or metadata['bamos']['mode']!='baseline':raise ValueError('old BAMOS enabled')
        config=yaml.safe_load((root/'hydra/.hydra/config.yaml').read_text())
        for key in ('tensorboard_dir','video_dir','checkpoint_folder','log_file'):config['habitat_baselines'].pop(key,None)
        object_config=dict(metadata['object_bayes']);object_config.pop('mode');object_config.setdefault('geometry_only',False)
        configs.append((config,object_config,metadata['bamos'],metadata['model_ports'],metadata.get('error_condition'),metadata.get('false_positive_window',[12,17])))
        records,_,_=load(root)
        if len(records)!=config['habitat_baselines']['test_episode_count']:raise ValueError('incomplete episode count')
        data[name]=records
        s=summarize(root)
        decisions=[json.loads(l) for l in (root/'object_goals.jsonl').open()] if (root/'object_goals.jsonl').exists() else []
        events=[json.loads(l) for l in (root/'object_observations.jsonl').open()] if (root/'object_observations.jsonl').exists() else []
        counts=Counter(r['decision'] for r in decisions)
        updates=Counter(e['observation_type'] for e in events if e['updated'])
        s.update(object_mode=modes[name],goal_acceptance_count=counts['accepted'] if decisions else None,goal_retention_count=counts['retained'] if decisions else None,
            goal_revocation_count=sum(d.get('goal_revoked',d['goal_before'] is not None and any(h['id']==d['goal_before'] and h['status']!='accepted' for h in d['hypotheses'])) for d in decisions) if decisions else None,goal_switching_count=counts['switched'] if decisions else None,
            positive_observation_count=updates['POSITIVE'],negative_observation_count=updates['NEGATIVE'],
            skipped_observation_count=sum(not e['updated'] for e in events),
            mean_belief_update_latency_s=statistics.mean(r['belief_update_latency_s'] for r in decisions) if decisions else None,
            probabilistic_goal_differences=sum(r['original_goal']!=r['probabilistic_goal'] for r in decisions),
            actual_goal_differences=sum(r['original_goal']!=r['actual_goal'] for r in decisions),
            episode_time_s=statistics.mean(e['episode_time_s'] for e in records.values()) if all('episode_time_s' in e for e in records.values()) else None,
            truth_dependent_metrics={k:'NOT AVAILABLE' for k in ('first_true_detection_step','true_target_acceptance_rate',
             'false_target_acceptance_rate','false_goal_navigation_count','false_goal_rejection_rate','true_goal_rejection_rate',
             'false_stop_rate','time_navigating_false_goals','brier_score')})
        s['actual_goal_availability_counts'] = {k:sum(e.get('goal_availability_counts',{}).get(k,0) for e in records.values()) for k in ('accepted','revoked','retained')} if all(e.get('goal_availability_counts') is not None for e in records.values()) else None
        s['hypothesis_acceptance_count'] = sum(e['status_before']!='accepted' and e['status']=='accepted' for e in events)
        s['hypothesis_rejection_count'] = sum(e['status_before']=='accepted' and e['status']=='rejected' for e in events)
        s['actual_goal_presence_changes'] = sum((d['original_goal'] is None)!=(d['actual_goal'] is None) for d in decisions)
        shifts = [sum((x-y)**2 for x,y in zip(d['original_goal'],d['actual_goal']))**.5 for d in decisions
                  if d['original_goal'] is not None and d['actual_goal'] is not None]
        s['actual_goal_shift_over_0_1m'] = sum(x>.1 for x in shifts)
        s['max_goal_shift_m'] = max(shifts,default=0.)
        summaries[name]=s
    if any(c!=configs[0] for c in configs[1:]):raise ValueError('configuration mismatch')
    if any(set(v)!=set(data['baseline']) for v in data.values()):raise ValueError('episode mismatch')
    paired=[]
    for key in data['baseline']:
        b=data['baseline'][key]
        row=dict(scene=key[0],episode=key[1],seed=key[2])
        for name,records in data.items():
            e=records[key]
            row[name+'_success']=e['success'];row[name+'_spl']=e['spl']
            row[name+'_actions_identical']=b['actions']==e['actions']
        paired.append(row)
    base_latency=summaries['baseline']['mean_full_policy_latency_s']
    for s in summaries.values():
        latency=s['mean_full_policy_latency_s']
        s['additional_policy_latency_s']=latency-base_latency if latency is not None and base_latency is not None else None
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/'inputs.json').write_text(json.dumps({k:str(Path(v).resolve()) for k,v in dirs.items()},indent=2))
    (out/'summary.json').write_text(json.dumps(summaries,indent=2))
    (out/'paired.json').write_text(json.dumps(paired,indent=2))
    print(json.dumps({name:{k:s[k] for k in ('episodes','success_rate','spl','actual_goal_differences','goal_revocation_count')} for name,s in summaries.items()},indent=2))
    return paired

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',required=True);p.add_argument('--shadow');p.add_argument('--active');p.add_argument('--output',required=True)
    a=p.parse_args();compare({k:getattr(a,k) for k in ('baseline','shadow','active') if getattr(a,k)},a.output)
