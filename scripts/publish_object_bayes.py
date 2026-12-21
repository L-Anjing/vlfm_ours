"""Build one small performance table and a plot only after all paired runs finish."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--label', required=True)
label = parser.parse_args().label
results = root/'results'
base = results/'bayesian_object_map'
suite = base/'comparison'/label
suite.resolve().relative_to((base/'comparison').resolve())

def read(file):
    return json.loads(file.read_text())

if read(suite/'COMPLETED.json')['status'] != 'completed':
    raise SystemExit('Suite incomplete')
truth = read(suite/'final/semantic_summary.json')['metrics']
groups = ['regression','normal','false_positive','false_negative','mixed_error']
metrics = ['episodes','success_rate','spl','episode_steps','distance_traveled_m','episode_time_s',
           'first_target_detection_step_mean','goal_retention_count','goal_revocation_count',
           'goal_switching_count','positive_observation_count','negative_observation_count',
           'skipped_observation_count','mean_belief_update_latency_s','additional_policy_latency_s']
fields = ['true_goal_rejection_rate','false_goal_rejection_rate','false_stop_rate',
          'accepted_goal_label_coverage','brier_final_hypothesis']
rows=[]
for group in groups:
    d=suite/group
    pairs=read(d/'paired.json')
    if len(pairs)!=(5 if group=='regression' else 24) or not all(p['shadow_actions_identical'] for p in pairs):
        raise ValueError(group)
    summary=read(d/'summary.json')
    for mode in ('baseline','shadow','active'):
        m=summary[mode]
        t=truth.get(group+'/'+mode,{})
        row={'condition':group,'mode':mode,**{k:m[k] for k in metrics}}
        row['changed_action_sequences']=sum(not p[mode+'_actions_identical'] for p in pairs)
        row['wins']=sum(p[mode+'_success']>p['baseline_success'] for p in pairs)
        row['losses']=sum(p[mode+'_success']<p['baseline_success'] for p in pairs)
        row.update({k:t.get(k) for k in fields})
        run=Path(read(d/'inputs.json')[mode])
        episodes=list(map(json.loads,(run/'episodes.jsonl').open()))
        stopped=[e for e in episodes if e['actions'][-1]==0]
        row['stop_count']=len(stopped)
        row['false_stop_count']=sum(not e['success'] for e in stopped)
        row['false_stop_rate']=row['false_stop_count']/len(stopped) if stopped else None
        for event in ('accepted','retained','revoked'):
            row['actual_goal_'+event+'_frames']=(m['actual_goal_availability_counts'] or {}).get(event)
        path=base/'comparison/semantic_verification'
        if mode!='baseline':path=path/label
        path=path/(group+'_'+mode)/'metrics.json'
        verified=read(path)['first_true_detections'] if path.exists() else []
        first=[e['first_true_detection_step'] for e in verified if e['status']=='VERIFIED']
        row['first_correct_step_mean']=float(np.mean(first)) if first else None
        row['first_correct_verified_episodes']=len(first) if verified else None
        row['no_verified_detection_episodes']=sum(e['status']=='NOT DETECTED' for e in verified) if verified else None
        row['first_correct_unknown_episodes']=len(episodes)-sum(e['status']!='NOT AVAILABLE' for e in verified)
        for k,src in [('goal_acceptance','goal_acceptance_labels'),('navigation_frames','navigation_frame_labels')]:
            for cls in ('FALSE','UNKNOWN','TRUE'):
                row[k+'_'+cls.lower()]=t[src].get(cls,0) if src in t else None
        row['verified_false_navigation_segments']=t.get('verified_false_navigation_segments')
        row['false_navigation_total']=t.get('false_goal_navigation_count')
        row['actual_goal_presence_diff_frames']=m['actual_goal_presence_changes']
        row['actual_goal_shift_gt_10cm_frames']=m['actual_goal_shift_over_0_1m']
        for key in ('multi_accepted_frames','goal_divergence_segments','direct_negative_revocations'):
            row[key]=None
        if mode!='baseline':
            decisions=list(map(json.loads,(run/'object_goals.jsonl').open()))
            evidence={(e['episode_id'],e['frame_id'],e['hypothesis_id']) for e in
                      map(json.loads,(run/'object_observations.jsonl').open())
                      if e['updated'] and e['observation_type']=='NEGATIVE' and
                      e['status_before']=='accepted' and e['status']=='rejected'}
            row['multi_accepted_frames']=sum(sum(h['status']=='accepted' for h in e['hypotheses'])>1 for e in decisions)
            row['direct_negative_revocations']=sum(e['goal_revoked'] and
                (e['episode_id'],e['frame_id'],e['goal_before']) in evidence for e in decisions)
            previous=None
            segments=0
            for e in decisions:
                a,b=e['original_goal'],e['actual_goal']
                differs=(a is None)!=(b is None) or (a is not None and b is not None and
                         np.linalg.norm(np.array(a)-np.array(b))>.1)
                if differs and previous!=(e['episode_id'],e['frame_id']-1):segments+=1
                previous=(e['episode_id'],e['frame_id']) if differs else None
            row['goal_divergence_segments']=segments
        rows.append(row)
ablation=base/'ablation'/f'{label}_normal_comparison.json'
if any(r['condition']=='normal' and r['wins']>r['losses'] for r in rows):
    a=read(ablation)
    if len(a['paired'])!=24:raise ValueError('Incomplete ablation')
    rows.append(dict(condition='normal',mode='positive_only',episodes=24,
                     success_rate=a['positive_only_success_rate'],spl=a['positive_only_spl']))
folder=results/label
folder.mkdir(exist_ok=False)
with (folder/'metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    for row in rows:
        w.writerow({k:v if v is not None else 'NOT AVAILABLE' for k,v in ((key,row.get(key)) for key in rows[0])})
fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for ax,key,title,limit in zip(axes,['success_rate','spl'],['Success rate','SPL'],[1,.5]):
    for i,mode in enumerate(['baseline','active']):
        values=[r[key] for r in rows if r['mode']==mode and r['condition']!='regression']
        bars=ax.bar(np.arange(4)+(i-.5)*.37,values,.35,color=['#506782','#008575'][i],label=mode.title())
        for bar,v in zip(bars,values):
            ax.text(bar.get_x()+bar.get_width()/2,v+.012*limit,f'{v:.3f}',ha='center',fontsize=8)
    ax.set_xticks(range(4));ax.set_xticklabels(['Normal','Transient FP','Extra FN','Mixed'])
    ax.set_ylim(0,limit);ax.set_title(title);ax.legend(frameon=False,ncol=2)
fig.suptitle('HM3D  |  24 paired tasks per condition  |  Shadow matches baseline actions')
fig.savefig(folder/'performance.png',dpi=160)
(folder/'verified_cases.png').write_bytes((suite/'final/verified_cases.png').read_bytes())
