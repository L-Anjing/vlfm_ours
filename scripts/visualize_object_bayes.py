#!/usr/bin/env python3
"""Real observed belief histories and geometry; truth labels never inferred."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--output',required=True);a=p.parse_args()
run=Path(a.run);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
events=[json.loads(l) for l in (run/'object_observations.jsonl').open()]
goals=[json.loads(l) for l in (run/'object_goals.jsonl').open()]
by=defaultdict(list)
for e in events:by[(e['episode_id'],e['hypothesis_id'])].append(e)
# Select by observed event patterns, NEVER assign unverified true/false labels.
cases={
 'repeated_positive':next((r for r in by.values() if sum(e['updated'] and e['observation_type']=='POSITIVE' for e in r)>=3),None),
 'negative_rejection':next((r for r in by.values() if any(e['updated'] and e['observation_type']=='NEGATIVE' and e['status']=='rejected' for e in r)),None),
 'occlusion_or_miss_retained':next((r for r in by.values() if any(e['status_before']=='accepted' and e['status']=='accepted' and e['observation_type'] in ('NEGATIVE','UNOBSERVABLE') for e in r)),None)}
manifest={}
for name,rows in cases.items():
 if rows is None:manifest[name]={'status':'NOT OBSERVED','truth_label':'NOT AVAILABLE'};continue
 episode=rows[0]['episode_id'];hid=rows[0]['hypothesis_id']
 fig,axes=plt.subplots(1,3,figsize=(16,4),constrained_layout=True)
 axes[0].plot([e['frame_id'] for e in rows],[e['belief_after'] for e in rows])
 for kind,color in [('POSITIVE','green'),('NEGATIVE','red'),('UNOBSERVABLE','gray'),('INVALID','orange')]:
  rr=[e for e in rows if e['observation_type']==kind]
  axes[0].scatter([e['frame_id'] for e in rr],[e['belief_after'] for e in rr],s=10,label=kind,color=color)
 axes[0].axhline(.7,ls='--',color='green');axes[0].axhline(.2,ls='--',color='red');axes[0].set(ylim=(0,1),xlabel='frame',ylabel='Existence belief',title=f'Real hypothesis #{hid}; truth unverified');axes[0].legend(fontsize=6)
 axes[1].plot([e['frame_id'] for e in rows],[e['visibility'] for e in rows],label='visibility')
 axes[1].plot([e['frame_id'] for e in rows],[e['PD'] for e in rows],label='PD');axes[1].legend();axes[1].set(xlabel='frame',title='Current 3D visibility')
 trajectory=np.array([e['camera_pose'] for e in rows])[:,:2,3]
 axes[2].plot(trajectory[:,0],trajectory[:,1],label='observed camera trajectory')
 points=np.array([e['target_position'] for e in rows]);axes[2].scatter(points[:,0],points[:,1],c=[e['belief_after'] for e in rows],vmin=0,vmax=1)
 gg=[g for g in goals if g['episode_id']==episode]
 for key,color in [('original_goal','black'),('probabilistic_goal','green')]:
  xy=np.array([g[key] for g in gg if g[key] is not None])
  if len(xy):axes[2].scatter(xy[:,0],xy[:,1],s=5,c=color,label=key)
 axes[2].axis('equal');axes[2].legend(fontsize=6);axes[2].set(xlabel='episodic x m',ylabel='episodic y m',title=episode.split('::')[-1])
 fig.savefig(out/f'{name}.png',dpi=150);plt.close(fig)
 (out/f'{name}.json').write_text(json.dumps(rows,indent=2))
 manifest[name]={'status':'OBSERVED','episode':episode,'hypothesis_id':hid,'truth_label':'NOT AVAILABLE'}
snapshots=sorted((run/'object_snapshots').glob('*.npz'))
if snapshots:
 z=np.load(snapshots[len(snapshots)//2]);fig=plt.figure(figsize=(12,5));ax=fig.add_subplot(121);ax.imshow(z['rgb']);ax.set_title('Actual RGB');ax.axis('off')
 ax=fig.add_subplot(122,projection='3d')
 for name in z.files:
  if name.startswith('cloud_'):
   c=z[name][::10];ax.scatter(c[:,0],c[:,1],c[:,2],s=2,label=name)
 ax.legend();ax.set(xlabel='x m',ylabel='y m',zlabel='z m',title='Measured hypothesis point clouds')
 fig.savefig(out/'rgb_point_clouds.png',dpi=150);plt.close(fig)
(out/'cases.json').write_text(json.dumps(manifest,indent=2))
print(manifest)
