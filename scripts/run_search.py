"""Serial V1.2/V1.3 experiments. Reuse complete runs only, never replace partial output."""
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vlfm.search.evidence import Settings
OUT=ROOT/'runtime/search'
FIX=ROOT/'results/fixtures/hm3d_24.json.gz'
HOLD=ROOT/'results/search/hm3d_holdout.json.gz'
ART=ROOT/'results/search'
GROUPS={'A':Settings(),'S':Settings(mode='shadow'),
        'B':Settings('active','binary','suppress'),'C':Settings('active','maximum','suppress'),
        'D':Settings('active','accumulated','suppress'),'E':Settings('active','maximum','gain'),
        'F':Settings('active','accumulated','gain')}


def freeze():
    digest=hashlib.sha256(FIX.read_bytes()).hexdigest()
    assert digest==json.loads((FIX.parent/'hm3d_24_manifest.json').read_text())['sha256']
    used={e['scene_id'] for e in json.load(gzip.open(FIX))['episodes']}
    if not HOLD.exists():
        episodes=[];goals={}
        for p in sorted((ROOT/'data/datasets/objectnav/hm3d/v1/val/content').glob('*.json.gz')):
            d=json.load(gzip.open(p));e=d['episodes'][0]
            if e['scene_id'] in used or '4ok3usBNeis' in e['scene_id']:continue
            if not (ROOT/'data/scene_datasets'/e['scene_id']).exists():continue
            e['episode_id']=str(len(episodes));episodes.append(e);goals.update(d['goals_by_category'])
            if len(episodes)==3:break
        assert len(episodes)==3
        d.update(episodes=episodes,goals_by_category=goals,content_scenes_path='{data_path}/no_external_content/{scene}.json.gz')
        HOLD.write_bytes(gzip.compress(json.dumps(d).encode(),mtime=0))
    hold=json.load(gzip.open(HOLD))['episodes']
    assert len(hold)==3 and not any(e['scene_id'] in used for e in hold)
    spec=dict(seed=100,settings={k:asdict(v) for k,v in GROUPS.items()},normal_sha256=digest,
              holdout_sha256=hashlib.sha256(HOLD.read_bytes()).hexdigest(),
              holdout=[(e['scene_id'],e['object_category']) for e in hold],
              stress_rule='at least 6/24 action sequences changed AND a postprocessed selection change',
              miss=[.2,.4],backend='original VLFM',IG=False)
    f=ART/'manifest.json'
    if not f.exists():f.write_text(json.dumps(spec,indent=2))
    assert json.loads(f.read_text())==json.loads(json.dumps(spec))


def records(d):
    assert json.loads((d/'COMPLETED.json').read_text())['status']=='completed'
    return list(map(json.loads,(d/'episodes.jsonl').open()))


def frames(d):
    with (d/'search.jsonl').open() as f:
        for line in f:yield json.loads(line)


def trial(stage,group,count,miss=0.,capture=False):
    fixture=HOLD if stage=='holdout' else FIX
    d=OUT/stage/group
    spec=dict(settings=asdict(GROUPS[group]),count=count,miss=float(miss),sha256=hashlib.sha256(fixture.read_bytes()).hexdigest())
    if not (d/'COMPLETED.json').exists():
        d.mkdir(parents=True,exist_ok=False)
        (d/'search_config.json').write_text(json.dumps(spec))
        env={**os.environ,'BAMOS_OUTPUT':str(d),'BAMOS_SEED':'100','BAMOS_MISS_RATE':str(miss),
             'OBJECT_BAYES_CONFIG':str(ROOT/'config/object_bayes/baseline.json'),
             'OBJECT_ERROR_CONDITION':'normal','SEARCH_SETTINGS':json.dumps(spec['settings']),
             'SEARCH_CAPTURE':str(int(capture)),'PYTHONDONTWRITEBYTECODE':'1'}
        env.pop('OBJECT_VIDEO_EPISODES',None)
        print('START',stage,group,flush=True)
        subprocess.run([ROOT/'scripts/run_object_bayes_baseline.sh',f'habitat.dataset.data_path={fixture}',
                        f'habitat_baselines.test_episode_count={count}'],cwd=ROOT,env=env,stdout=subprocess.DEVNULL,check=True)
    assert json.loads((d/'search_config.json').read_text())==spec
    eps=records(d)
    assert len(eps)==count and all(e['seed']==100 for e in eps)
    meta=json.loads((d/'run_metadata.json').read_text())
    assert not meta['bamos']['enabled'] and meta['object_bayes']['mode']=='baseline'
    assert meta['bamos']['miss_injection_rate']==miss
    config=yaml.safe_load((d/'hydra/.hydra/config.yaml').read_text())
    assert config['habitat_baselines']['rl']['policy']['name']=='HabitatITMPolicyV2'
    assert sum(1 for _ in frames(d))==sum(len(e['actions']) for e in eps)
    print('DONE',stage,group,len(eps),flush=True)
    return eps


def gate(stage,count):
    original=trial(stage,'A',count)
    shadow=trial(stage,'S',count)
    assert [(e['scene_id'],e['episode_id'],e['actions']) for e in original]==[(e['scene_id'],e['episode_id'],e['actions']) for e in shadow]
    print('PASS',stage,'shadow',flush=True)


def main():
    freeze()
    gate('smoke',2)
    for g in 'BCDEF':trial('smoke',g,2)
    gate('normal',24)
    original=records(OUT/'normal/A')
    strong=[]
    for g in 'BCDEF':
        eps=trial('normal',g,24)
        change=sum(a['actions']!=b['actions'] for a,b in zip(original,eps))
        effect=any(r['rank']['actual']!=r['rank']['original'] for r in frames(OUT/'normal'/g) if 'rank' in r)
        if change>=6 and effect:strong.append(g)
    print('stress groups',strong,flush=True)
    if strong:
        for rate in (.2,.4):
            for g in ['A']+strong:trial('miss'+str(rate),g,24,rate)
    for g in 'ABCDEF':trial('holdout',g,3)
    print('CLOSED LOOP COMPLETE',flush=True)


if __name__=='__main__':main()
