#!/usr/bin/env python3
"""User-requested retention, restricted to COMPLETED runs of this experiment.

Keep all compact scientific evidence; retain at most two MP4 and three geometry
snapshots per active condition, one snapshot for shadow. Never touch history or
failed/in-progress runs. Emit the exact removed-file manifest.
"""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'results/bayesian_object_map'
p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args()
removed=[];kept=[]
for group in ('regression','normal','false_positive','false_negative','mixed_error','ablation'):
 for run in sorted((ROOT/group).glob('*')):
  if not run.is_dir() or not (run/'COMPLETED.json').exists():continue
  events=run/'object_goals.jsonl'
  decisions=[json.loads(l) for l in events.open()] if events.exists() else []
  candidates=[]
  for d in decisions:
   if d['decision'] in ('revoked','switched'):candidates.append(d['episode_id'].split('::')[-1])
  episodes=[json.loads(l) for l in (run/'episodes.jsonl').open()]
  # Event patterns are for representative illustrations, NOT evaluation selection.
  successful=[str(e['episode_id']) for e in episodes if e['success']]
  preferred=candidates[:1]+[i for i in successful if i not in candidates[:1]][:1]
  chosen=list(dict.fromkeys(preferred+candidates+successful+[str(e['episode_id']) for e in episodes]))[:1 if group in ('false_negative','mixed_error','ablation') else 2]
  # Preserve paired success reversals and one normal rejection for this frozen cohort.
  if run.name=='object_v1_active':
   chosen={'normal':['0','1'],'false_positive':['14','16'],'false_negative':['1'],'mixed_error':['15']}.get(group,chosen)
  videos=sorted((run/'video').glob('*.mp4'))
  retain={f'episode_{i}.mp4' for i in chosen}
  for file in videos:
   if file.name in retain:kept.append(str(file.relative_to(ROOT)));continue
   removed.append({'path':str(file.relative_to(ROOT)),'bytes':file.stat().st_size})
   if a.apply:file.unlink()
  snapshots=sorted((run/'object_snapshots').glob('*.npz'))
  n=3 if videos else 1
  ids=set(int((len(snapshots)-1)*i/max(1,n-1)) for i in range(min(n,len(snapshots))))
  for i,file in enumerate(snapshots):
   if i in ids:kept.append(str(file.relative_to(ROOT)));continue
   removed.append({'path':str(file.relative_to(ROOT)),'bytes':file.stat().st_size})
   if a.apply:file.unlink()
  # Console output duplicates the suite's launch log. Preserve one compressed
  # copy, including original warnings, for post-hoc diagnostics.
  console=run/'console.log'
  if console.exists() and a.apply:
   import gzip
   with console.open('rb') as src,gzip.open(run/'console.log.gz','wb') as dst:dst.write(src.read())
   console.unlink()
previous=json.loads((ROOT/'comparison/retention.json').read_text()) if (ROOT/'comparison/retention.json').exists() else {}
removed=previous.get('removed',[])+removed
report={'applied':a.apply,'kept_visual_artifacts':kept,'removed':removed,
        'removed_bytes':sum(r['bytes'] for r in removed),
        'preserved':'episodes/actions, metadata, Hydra config, all observations/goals, comparisons, failed and historical runs'}
if a.apply:(ROOT/'comparison/retention.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('removed','kept_visual_artifacts')},indent=2))
