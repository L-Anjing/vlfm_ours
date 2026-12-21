#!/usr/bin/env python3
"""MP4 from actual JSON records only. No invented RGB, poses or truth labels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--output',required=True);p.add_argument('--episode');a=p.parse_args()
root=Path(a.run);events=[json.loads(l) for l in (root/'object_observations.jsonl').open()]
goals=[json.loads(l) for l in (root/'object_goals.jsonl').open()]
by=defaultdict(list)
for e in events:by[e['episode_id']].append(e)
key=next((k for k in by if k.endswith('::'+a.episode)),None) if a.episode else max(by,key=lambda k:len({e['frame_id'] for e in by[k]}))
if key is None:raise SystemExit('Episode has no recorded object observations')
rows=by[key];poses=np.array([e['camera_pose'] for e in rows])[:,:2,3]
positions=np.array([e['target_position'] for e in rows])[:,:2]
xy=np.r_[poses,positions];lo=xy.min(0)-1;hi=xy.max(0)+1
span=max(float(np.max(hi-lo)),1.)
def pixel(v):
 return tuple(np.rint(60+(np.asarray(v)-lo)/span*560).astype(int)*[1,-1]+[0,650])
first=min(e['frame_id'] for e in rows);last=max(e['frame_id'] for e in rows)
lookup={g['frame_id']:g for g in goals if g['episode_id']==key}
output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),10,(1280,720))
if not writer.isOpened():raise RuntimeError('MP4 codec unavailable')
for f in range(first,last+1):
 image=np.full((720,1280,3),22,np.uint8)
 current=[e for e in rows if e['frame_id']<=f]
 cv2.putText(image,f'Actual telemetry replay | frame {f} | episode {key.split("::")[-1]}',(20,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1)
 cv2.putText(image,'No RGB was recorded for this run. Instance truth unavailable.',(20,55),cv2.FONT_HERSHEY_SIMPLEX,.5,(200,200,200),1)
 if current:
  path=np.array([pixel(np.array(e['camera_pose'])[:2,3]) for e in current],np.int32)
  cv2.polylines(image,[path],False,(0,220,0),2);cv2.circle(image,tuple(path[-1]),6,(255,255,255),-1)
  latest={e['hypothesis_id']:e for e in current}
  for i,(hid,e) in enumerate(latest.items()):
   color=(0,255,0) if e['status']=='accepted' else (0,0,255) if e['status']=='rejected' else (0,255,255)
   point=pixel(e['target_position'][:2]);cv2.circle(image,point,8,color,-1)
   cv2.putText(image,f'#{hid} p={e["belief_after"]:.3f}',point,cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
   text=f'#{hid} {e["status"]} {e["observation_type"]} PD={e["PD"]:.2f} PF={e["PF"]:.2f}'
   cv2.putText(image,text,(700,100+i*25),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
   history=[r for r in current if r['hypothesis_id']==hid]
   pts=np.array([[700+(r['frame_id']-first)/max(1,last-first)*540,650-r['belief_after']*230] for r in history],np.int32)
   cv2.polylines(image,[pts],False,color,2)
 for name,color in [('original_goal',(255,150,0)),('probabilistic_goal',(0,255,255))]:
  goal=lookup.get(f,{}).get(name)
  if goal is not None:cv2.drawMarker(image,pixel(goal),color,cv2.MARKER_CROSS,20,2)
 cv2.putText(image,'Measured camera trajectory + hypothesis positions (m)',(20,690),cv2.FONT_HERSHEY_SIMPLEX,.5,(200,200,200),1)
 cv2.putText(image,'Existence belief over recorded frames',(700,690),cv2.FONT_HERSHEY_SIMPLEX,.5,(200,200,200),1)
 writer.write(image)
writer.release()
output.with_suffix('.json').write_text(json.dumps({'source_run':str(root.resolve()),'episode':key,'first_frame':first,'last_frame':last,'fps':10,'rgb_included':False,'synthetic':False},indent=2))
print(output)
