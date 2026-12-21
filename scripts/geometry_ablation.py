"""V1.1. Replay gated events; validate an optional real Geometry-only prefix."""
import argparse
import csv
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import yaml
from vlfm.bamos.object_hypothesis import ObjectBayesConfig, ObjectHypothesis

ROOT=Path(__file__).resolve().parents[1]
FIXTURE=ROOT/'results/fixtures/hm3d_24.json.gz'
PREFIX='results/bayesian_object_map/'
PATHS={'original':'normal/object_v1_baseline','positive':'ablation/object_v2_normal_positive_only',
       'full':'normal/object_v2_active'}
CFG=ObjectBayesConfig(mode='bayes_active',negative_updates=False)
GEO=replace(CFG,geometry_only=True)


def load(read,mode):
    meta=json.loads(read('run_metadata.json'))
    assert json.loads(read('COMPLETED.json'))['status']=='completed'
    assert meta['error_condition']=='normal' and not meta['bamos']['enabled']
    assert not meta['bamos']['miss_injection_rate'] and meta['bamos']['random_seed']==100
    if mode!='original':assert meta['object_map_revision']=='known_near_v2'
    expected={'original':ObjectBayesConfig(),'positive':CFG,'geometry':GEO,
              'full':replace(CFG,negative_updates=True)}
    assert ObjectBayesConfig(**meta['object_bayes'])==expected[mode]
    hydra=yaml.safe_load(read('hydra/.hydra/config.yaml'))
    for k in ('log_file','video_dir','checkpoint_folder','tensorboard_dir'):
        hydra['habitat_baselines'].pop(k,None)
    n=hydra['habitat_baselines'].pop('test_episode_count')
    dataset=hydra['habitat']['dataset'].pop('data_path')
    assert Path(dataset).name==FIXTURE.name
    settings=[hydra]+[meta[k] for k in ('python','torch','policy','pointnav_weights','model_ports','bamos')]
    def lines(name):
        return list(map(json.loads,read(name+'.jsonl').splitlines()))
    episodes=lines('episodes')
    assert len(episodes)==n==(2 if mode=='geometry' else 24)
    goals=defaultdict(list)
    for g in lines('goal_trace_eval'):
        assert g['frame_id']==len(goals[g['episode_id']])
        goals[g['episode_id']].append(g['actual_goal'])
    for i,e in enumerate(episodes):
        assert int(e['episode_id'])==i and e['seed']==100
        k=e['scene_id']+'::'+str(i)
        e['goals']=goals[k]
        assert len(e['goals'])==len(e['actions'])==e['episode_steps']
    return settings,episodes,lines('object_observations') if mode!='original' else [],lines('object_goals') if mode!='original' else []


def replay(events,goals):
    # These records are downstream of cloud construction and association.
    by_frame=defaultdict(list)
    for e in events:by_frame[e['episode_id'],e['frame_id']].append(e)
    states={}
    updates=0
    for g in goals:
        for e in by_frame.pop((g['episode_id'],g['frame_id']),[]):
            key=e['episode_id'],e['hypothesis_id']
            if key not in states:
                states[key]=[ObjectHypothesis(key[1],e['category'],np.empty((0,4)),
                           np.log(CFG.prior/(1-CFG.prior))) for _ in range(2)]
            p,h=states[key]
            assert p.status==h.status==e['status_before']
            assert abs(p.existence_probability-e['belief_before'])<1e-12
            if e['updated']:
                assert e['observation_type']=='POSITIVE' and e['visibility']>=CFG.min_visibility
                assert abs(e['PD']/e['PF']-16)<1e-12
                for obj,config in ((p,CFG),(h,GEO)):
                    obj.apply_evidence(True,e['PD'],e['PF'],config)
                updates+=1
            assert p.status==h.status==e['status']
            assert abs(p.existence_probability-e['belief_after'])<1e-12
        for item in g['hypotheses']:
            assert states[g['episode_id'],item['id']][1].status==item['status']
    assert not by_frame
    assert len(events)==331 and len(goals)==3959 and len(states)==25 and updates==125
    print('Post-gate replay:',len(events),'events,',updates,'positives,',len(states),'instances,',len(goals),'decision frames; status differences 0')


def first_difference(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),
                None if len(a)==len(b) else min(len(a),len(b)))


def compare(runs,output):
    """Compare identical-history prefixes. Never count downstream action drift as intervention."""
    rows=[]
    for i,p in enumerate(runs['positive'][1]):
        row=dict(episode=i,scene=Path(p['scene_id']).name,target=p['target_category'])
        for mode in ('original','positive','full','geometry'):
            measured=mode!='geometry' or i<len(runs.get(mode,(None,[]))[1])
            e=runs[mode][1][i] if measured else p
            row[mode+'_success']=int(e['success'])
            row[mode+'_spl']=e['spl']
            if mode=='geometry':
                row['geometry_source']='Habitat' if measured else 'equivalence_only'
            if mode=='positive':continue
            act=first_difference(e['actions'],p['actions'])
            goal=first_difference(e['goals'],p['goals'])
            presence=first_difference([v is None for v in e['goals']],[v is None for v in p['goals']])
            row[mode+'_first_action_diff']=act
            row[mode+'_first_xy_diff']=goal
            row[mode+'_first_presence_diff']=presence
            # Differences are measured against Positive-only, frames are zero-based.
            if mode=='full' and act is not None:
                causal=[r for r in runs['full'][2] if r['episode_id']==p['scene_id']+'::'+str(i)
                        and r['frame_id']==presence and r['updated'] and r['observation_type']=='NEGATIVE'
                        and r['status_before']=='accepted' and r['status']=='rejected']
                assert len(causal)==1 and presence<=act
                row['full_rejection_before']=causal[0]['belief_before']
                row['full_rejection_after']=causal[0]['belief_after']
            if mode=='original' and goal is not None:
                if presence==goal:
                    row['first_geometry_difference']=('original_only' if p['goals'][goal] is None
                                                      else 'instance_only')
                else:row['first_geometry_difference']='coordinate_only'
        rows.append(row)
    if output:
        columns=list(dict.fromkeys(k for row in rows for k in row))
        with output.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    for mode in ('original','full','geometry'):
        print(mode,'vs positive, episodes differing in actions / exact XY / availability:',
              [sum(row[mode+'_first_'+key+'_diff'] is not None for row in rows)
               for key in ('action','xy','presence')])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path)
    parser.add_argument('--csv',type=Path)
    args=parser.parse_args()
    digest=hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert digest==json.loads(FIXTURE.with_name('hm3d_24_manifest.json').read_text())['sha256']
    with ZipFile(ROOT/'archives/object_v2.zip') as z:
        assert hashlib.sha256(z.read(PREFIX+'source_analysis/expanded_fixture/hm3d_24.json.gz')).hexdigest()==digest
        runs={k:load(lambda f:z.read(PREFIX+path+'/'+f),k) for k,path in PATHS.items()}
    if args.run:
        if args.run.is_file():
            with ZipFile(args.run) as z:
                runs['geometry']=load(z.read,'geometry')
        else:
            runs['geometry']=load(lambda f:(args.run/f).read_bytes(),'geometry')
    for cfg,eps,_,_ in runs.values():
        assert cfg==runs['positive'][0]
        for x,y in zip(eps,runs['positive'][1]):
            assert all(x[k]==y[k] for k in ('scene_id','episode_id','seed','target_category'))
    replay(*runs['positive'][2:])
    if args.run:
        for x,y in zip(runs['geometry'][1],runs['positive'][1]):
            assert all(x[k]==y[k] for k in ('goals','actions','success','spl'))
        for idx,fields in [(2,('episode_id','frame_id','hypothesis_id','association_result','observation_type','updated','status','target_position')),
                           (3,('episode_id','frame_id','goal_after','decision','actual_goal'))]:
            pos=[e for e in runs['positive'][idx] if e['episode_id'].split('::')[-1] in ('0','1')]
            geo=runs['geometry'][idx]
            assert len(pos)==len(geo) and all(all(x[k]==y[k] for k in fields) for x,y in zip(pos,geo))
        print('Habitat Geometry-only: exact action, target, status and association match for episodes 0 and 1')
    print('Geometry rows beyond the measured prefix are logical equivalents, not simulator runs.')
    compare(runs,args.csv)
    for m,(_,eps,_,_) in runs.items():
        print(m,len(eps),sum(e['success'] for e in eps),np.mean([e['spl'] for e in eps]))


if __name__=='__main__':main()
