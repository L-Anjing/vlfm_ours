#!/usr/bin/env python3
"""Single predeclared Positive-only ablation, no parameter search."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import yaml

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/bayesian_object_map'
p=argparse.ArgumentParser();p.add_argument('--condition',default='normal',choices=['normal','false_positive','false_negative','mixed_error']);p.add_argument('--label',default='object_v2');a=p.parse_args()
full=BASE/a.condition/f'{a.label}_active';out=BASE/'ablation'/f'{a.label}_{a.condition}_positive_only'
if not (full/'COMPLETED.json').exists():raise SystemExit('Full condition incomplete')
if out.exists():raise SystemExit('Preserve existing ablation; no overwrite')
meta=json.loads((full/'run_metadata.json').read_text())
if meta.get('object_map_revision')!='known_near_v2':
 raise SystemExit('Full run uses a different geometry revision; refusing a confounded ablation')
env={**os.environ,'BAMOS_OUTPUT':str(out),'OBJECT_BAYES_CONFIG':str(ROOT/'config/object_bayes/positive_only.json'),
 'OBJECT_ERROR_CONDITION':a.condition,'BAMOS_SEED':'100','BAMOS_MISS_RATE':str(meta['bamos']['miss_injection_rate'])}
(BASE/'ablation').mkdir(exist_ok=True)
with (BASE/'ablation'/f'{a.label}_{a.condition}_positive_only_launch.log').open('w') as log:
 result=subprocess.run([str(ROOT/'scripts/run_object_bayes_active.sh'),
    f'habitat.dataset.data_path={BASE}/source_analysis/expanded_fixture/hm3d_24.json.gz',
    'habitat_baselines.test_episode_count=24'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
if result.returncode:raise SystemExit(result.returncode)
pos_meta=json.loads((out/'run_metadata.json').read_text())
f=dict(meta['object_bayes']);g=dict(pos_meta['object_bayes'])
f.setdefault('geometry_only',False);g.setdefault('geometry_only',False)
assert f.pop('negative_updates') is True and g.pop('negative_updates') is False and f==g
for name in ('bamos','policy','pointnav_weights','model_ports','error_condition'):assert meta[name]==pos_meta[name]
configs=[]
for d in (full,out):
 c=yaml.safe_load((d/'hydra/.hydra/config.yaml').read_text())
 for name in ('tensorboard_dir','video_dir','checkpoint_folder','log_file'):c['habitat_baselines'].pop(name,None)
 configs.append(c)
assert configs[0]==configs[1]
def load(d):return {(e['scene_id'],e['episode_id'],e['seed']):e for e in map(json.loads,(d/'episodes.jsonl').open())}
b=load(full);c=load(out);assert set(b)==set(c) and len(b)==24
rows=[]
for key in b:
 x,y=b[key],c[key]
 rows.append(dict(scene=key[0],episode=key[1],full_success=x['success'],positive_only_success=y['success'],
                  full_spl=x['spl'],positive_only_spl=y['spl'],actions_identical=x['actions']==y['actions']))
report=dict(condition=a.condition,only_configuration_change='negative_updates: true -> false',
 full_success_rate=sum(r['full_success'] for r in rows)/24,positive_only_success_rate=sum(r['positive_only_success'] for r in rows)/24,
 full_spl=sum(r['full_spl'] for r in rows)/24,positive_only_spl=sum(r['positive_only_spl'] for r in rows)/24,
 paired=rows)
(BASE/'ablation'/f'{a.label}_{a.condition}_comparison.json').write_text(json.dumps(report,indent=2))
print({k:v for k,v in report.items() if k!='paired'})
