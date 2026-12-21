#!/usr/bin/env python3
"""Conservative evaluation-only metrics from independently verified semantic labels.

Partial label coverage is explicit; UNKNOWN never becomes a false detection.
"""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--verified',required=True);p.add_argument('--output',required=True);a=p.parse_args()
run=Path(a.run);truth=Path(a.verified);out=Path(a.output)
if out.exists():raise SystemExit('Preserve existing truth analysis')
verified=[json.loads(l) for l in (truth/'verified_detections.jsonl').open()]
by_episode=defaultdict(list);hyp_evidence=defaultdict(list)
for report in verified:
 by_episode[report['episode_id']].append(report)
 for d in report['detections']:
  points=d['verified_cloud_points'];n=d.get('cloud_sample_count',0)
  fraction=sum(q['is_target'] for q in points)/len(points) if points else .5
  label='TRUE' if n and len(points)>=.8*n and fraction>=.8 else 'FALSE' if n and len(points)>=.8*n and fraction<=.05 else 'UNKNOWN'
  if d['hypothesis_id'] is not None:hyp_evidence[(report['episode_id'],d['hypothesis_id'])].append(label)
hyp_truth={}
for key,labels in hyp_evidence.items():
 known=set(labels)-{'UNKNOWN'};hyp_truth[key]=next(iter(known)) if len(known)==1 else 'UNKNOWN'
events=[json.loads(l) for l in (run/'object_observations.jsonl').open()] if (run/'object_observations.jsonl').exists() else []
histories=defaultdict(list)
for e in events:histories[(e['episode_id'],e['hypothesis_id'])].append(e)
navs=defaultdict(list)
if (run/'navigation_eval.jsonl').exists():
 for line in (run/'navigation_eval.jsonl').open():
  n=json.loads(line);navs[n['episode_id']].append(n)
episodes=[json.loads(l) for l in (run/'episodes.jsonl').open()]
first=[];nav_counts=Counter();policy_time=0.;accepted=Counter()
for e in episodes:
 suffix='::'+str(e['episode_id'])
 key=next((k for k in set(by_episode)|set(navs) if k.endswith(suffix) and Path(k.rsplit('::',1)[0]).name==Path(e['scene_id']).name),None)
 reports=sorted(by_episode.get(key,[]),key=lambda r:r['frame_id'])
 true_frame=next((r['frame_id'] for r in reports if any(d['detector_label']=='TRUE' for d in r['detections'])),None)
 unknown_before=any(d['detector_label']=='UNKNOWN' for r in reports if true_frame is None or r['frame_id']<true_frame for d in r['detections'])
 first.append(dict(scene=e['scene_id'],episode=e['episode_id'],first_reported=e['first_target_detection_step'],
   first_verified_true_detection=true_frame,first_true_detection_step=true_frame if not unknown_before else None,
   status='NOT AVAILABLE' if unknown_before else 'VERIFIED' if true_frame is not None else 'NOT DETECTED'))
 points=[];labels=[];ids=[];array=None;array_labels=None
 report_index=0;last_goal=None;last_false_goal=None;previous_availability=False
 for n in sorted(navs.get(key,[]),key=lambda n:n['frame_id']):
  changed=False
  while report_index<len(reports) and reports[report_index]['frame_id']<=n['frame_id']:
   for d in reports[report_index]['detections']:
    for q in d['verified_cloud_points']:
     points.append(q['xyz']);labels.append(q['is_target']);ids.append(q['instance_id']);changed=True
   report_index+=1
  if changed:array=np.asarray(points);array_labels=np.asarray(labels)
  label='UNKNOWN';xyz=n['goal_xyz'];goal=n['actual_goal']
  if xyz is not None and array is not None:
   distance=np.linalg.norm(array-np.asarray(xyz),axis=1);close=distance<=.1
   if close.any():
    values=set(array_labels[close].tolist())
    if len(values)==1:label='TRUE' if True in values else 'FALSE'
  availability=goal is not None
  new_goal=availability and (not previous_availability or last_goal is None or np.linalg.norm(np.asarray(goal)-last_goal)>.5)
  if new_goal:accepted[label]+=1
  previous_availability=availability
  if availability:last_goal=np.asarray(goal)
  if n['mode']=='navigate':
   nav_counts[label]+=1
   if label=='FALSE':
    policy_time+=n['full_policy_latency_s']
    if last_false_goal is None or np.linalg.norm(np.asarray(goal)-last_false_goal)>.5:nav_counts['verified_false_segments']+=1
    last_false_goal=np.asarray(goal)
   elif label=='TRUE':last_false_goal=None
  else:last_false_goal=None
accepted_h=Counter();rejected_h=Counter();brier=[];hyp_rows=[]
for key,rows in histories.items():
 label=hyp_truth.get(key,'UNKNOWN');was_accepted=any(r['status']=='accepted' for r in rows)
 was_rejected=any(r['status_before']=='accepted' and r['status']=='rejected' for r in rows)
 accepted_h[label]+=int(was_accepted);rejected_h[label]+=int(was_rejected)
 last=rows[-1]['belief_after']
 if label!='UNKNOWN':brier.append((last-float(label=='TRUE'))**2)
 hyp_rows.append(dict(episode_id=key[0],hypothesis_id=key[1],label=label,final_probability=last,
                      accepted=was_accepted,rejected=was_rejected))
stop=[e for e in episodes if e['actions'] and e['actions'][-1]==0]
false_stops=sum(not e['success'] for e in stop)
known_accepted=accepted['TRUE']+accepted['FALSE']
report=dict(first_true_detections=first,goal_acceptance_labels=dict(accepted),navigation_frame_labels=dict(nav_counts),
 first_true_detection_availability=sum(r['status']!='NOT AVAILABLE' for r in first)/max(1,len(first)),
 true_target_acceptance_rate=accepted['TRUE']/known_accepted if known_accepted and not accepted['UNKNOWN'] else 'NOT AVAILABLE',
 false_target_acceptance_rate=accepted['FALSE']/known_accepted if known_accepted and not accepted['UNKNOWN'] else 'NOT AVAILABLE',
 verified_goal_acceptance_true_fraction=accepted['TRUE']/known_accepted if known_accepted else None,
 accepted_goal_label_coverage=known_accepted/max(1,sum(accepted.values())),
 false_goal_navigation_count=nav_counts['verified_false_segments'] if not nav_counts['UNKNOWN'] else 'NOT AVAILABLE',
 verified_false_navigation_segments=nav_counts['verified_false_segments'],
 verified_false_navigation_policy_time_s=policy_time,time_spent_navigating_false_goals='NOT AVAILABLE: wall-clock intervals were not recorded',
 hypothesis_acceptance_labels=dict(accepted_h),hypothesis_rejection_labels=dict(rejected_h),
 true_goal_rejection_rate=rejected_h['TRUE']/accepted_h['TRUE'] if accepted_h['TRUE'] else None,
 false_goal_rejection_rate=rejected_h['FALSE']/accepted_h['FALSE'] if accepted_h['FALSE'] else None,
 false_stop_rate=false_stops/len(stop) if stop else None,unsuccessful_stops=false_stops,total_stops=len(stop),
 brier_final_hypothesis=float(np.mean(brier)) if brier else 'NOT AVAILABLE',brier_sample_count=len(brier),
 hypotheses=hyp_rows,
 definitions={'goal_acceptance_rates':'purity among goal availability onsets or shifts >0.5m; full rates withheld for UNKNOWN onsets',
 'navigation_labels':'current/past RGB-verified, depth-consistent semantic cloud samples within 0.1m of selected 3D goal; mixed neighborhoods UNKNOWN',
 'false_stop':'delivered STOP action and Habitat success=0; includes frontier stops, does not imply detector false positive',
 'hypothesis_truth':'all known associated cloud labels agree; each proposal needs >=80% depth-consistent samples and >=80% target, or <=5% target',
 'rejection_rates':'unique previously accepted hypotheses that become rejected, among each known truth class; report UNKNOWN coverage separately',
 'brier':'one final Bernoulli probability per known-label hypothesis; not a calibration claim; repeated physical instances may occur across episodes'})
out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2))
print({k:report[k] for k in ('accepted_goal_label_coverage','false_goal_navigation_count','false_stop_rate','brier_sample_count')})
