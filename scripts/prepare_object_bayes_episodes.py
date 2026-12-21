#!/usr/bin/env python3
"""Freeze a deterministic multi-scene set before comparing any Bayes results."""
import gzip
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
out=root/'results/bayesian_object_map/source_analysis/expanded_fixture'
if out.exists():raise SystemExit('Refuse to replace frozen evaluation set')
base=root/'data/datasets/objectnav/hm3d/v1/val/content'
result=None;manifest=[];episodes=[];goals={};scene_count=0
for p in sorted(base.glob('*.json.gz')):
 data=json.loads(gzip.decompress(p.read_bytes()))
 selected=[];categories=set()
 for i,e in enumerate(data['episodes']):
  if '4ok3usBNeis' in e['scene_id']:continue
  if not (root/'data/scene_datasets'/e['scene_id']).exists():continue
  if e['object_category'] in categories:continue
  selected.append((i,e));categories.add(e['object_category'])
  if len(selected)==4:break
 if len(selected)<4:continue
 if result is None:result={k:v for k,v in data.items() if k not in ('episodes','goals_by_category')}
 for i,e in selected:
  e['episode_id']=str(len(episodes))
  manifest.append(dict(fixture_index=len(episodes),source_shard=str(p.relative_to(root)),
      source_index=i,scene=e['scene_id'],target=e['object_category'],seed=100))
  episodes.append(e)
 goals.update(data['goals_by_category']);scene_count+=1
 if scene_count==6:break
if len(episodes)!=24:raise SystemExit(f'Only found {len(episodes)} episodes; no output written')
result.update(episodes=episodes,goals_by_category=goals,content_scenes_path='{data_path}/no_external_content/{scene}.json.gz')
out.mkdir(parents=True)
blob=gzip.compress(json.dumps(result).encode(),mtime=0)
(out/'hm3d_24.json.gz').write_bytes(blob)
(out/'manifest.json').write_text(json.dumps({'selection':'first 4 distinct-category episodes in each of first 6 sorted available shards; regression scene excluded; no outcome filtering',
 'sha256':hashlib.sha256(blob).hexdigest(),'episodes':manifest},indent=2))
print('frozen',len(episodes),'episodes',scene_count,'scenes',out)
