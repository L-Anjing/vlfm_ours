"""Paired episode effects and exact GT-instance time accounting for matched local selection."""
from pathlib import Path
import csv,json,os
from collections import Counter
import numpy as np
from scripts.audit.reference_rooms import CACHE,BASE,ROOT,DATA,episode
from scripts.audit.analyze_uniform_backbone import _compute_motion_and_view_metrics
from scripts.eval.eval_multitarget_unified import compute_offline_step_metrics
from vlfm.nbv.multitarget import evaluate_multitarget_episode

GROUP=ROOT/'effective_memory_2026-12-28'
RESIDUAL='Uniform Residual Re-obs'
DISABLED='Uniform No Re-obs'
RANDOM='Random Re-obs'
GEOMETRY='Geometry-Only Re-obs'
METHODS={'VLFM':ROOT/'baselines_and_semantic_ablation_2026-12-26/baseline_vlfm',
         DISABLED:ROOT/'uniform_reobs_ablation_2026-12-28/expected_area_uniform_no_reobs',
         RESIDUAL:BASE,RANDOM:GROUP/'random_reobs',GEOMETRY:GROUP/'geometry_only_reobs'}
for seed in (101,102):
    key=f'Random Re-obs seed {seed}'
    METHODS[key]=GROUP/f'random_reobs_seed_{seed}'
BUDGETS=[50,100,150,200,250,300,400,500]
SPLITS={'MT-17':2,'Valid-23':1,'All-24':0}


def cast(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v))


def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.partial')
    if p.suffix=='.json':temp.write_text(json.dumps(data,default=cast,allow_nan=False,ensure_ascii=False,indent=2))
    else:
        with temp.open('w') as f:
            writer=csv.DictWriter(f,list(dict.fromkeys(k for row in data for k in row)))
            writer.writeheader()
            writer.writerows(data)
    temp.replace(p)


def lines(p):return [json.loads(line) for line in p.read_text().splitlines()]
def trace(d,i):return lines(d/f'episodes/ep_{i:03d}/steps.jsonl')
def mean(x):return float(np.mean(x)) if len(x) else None


def paired(delta,indices):
    x=np.array(delta,float)
    rng=np.random.default_rng(100)
    def bounds(arr):return np.quantile(arr,[.025,.975]).tolist()
    scene=np.array([DATA[i]['scene_id'] for i in indices])
    groups=np.unique(scene)
    sums=np.array([x[scene==s].sum() for s in groups])
    sizes=np.array([sum(scene==s) for s in groups])
    idx=rng.integers(len(groups),size=(5000,len(groups)))
    return dict(delta=x.mean(),episodes=len(x),scenes=len(groups),
                episode_ci=bounds(rng.choice(x,(5000,len(x))).mean(1)),
                scene_ci=bounds(sums[idx].sum(1)/sizes[idx].sum(1)),
                higher_equal_lower=[sum(x>1e-10),sum(abs(x)<=1e-10),sum(x< -1e-10)])


def metrics(ts,n):
    ts=np.sort(ts)
    area=(500-np.clip(ts,0,500))/(500*max(n,1))
    return dict(auc=area.sum(),first=area[:1].sum(),additional=area[1:].sum(),
                **{f'recall_{b}':sum(ts<b)/max(n,1) for b in BUDGETS})


def matches(row,i):
    ep,gt=episode(i)
    assert str(row['episode_id'])==str(ep['episode_id']) and Path(row['scene_id']).name==Path(ep['scene_id']).name
    return evaluate_multitarget_episode(row['registered_instances'],[dict(x,center_3d=x['center_episodic']) for x in gt],
                                       1.,500,row['steps'],coord_key='centroid_3d')


def events(records):
    dec=[(r.get('nbv_decision') or {}).get('decision','') for r in records]
    for t,kind in enumerate(dec):
        if kind=='local_reobs_start':
            end=t+1
            while end<len(dec) and dec[end]=='local_reobs_exec':end+=1
            assert end-t<=6
            yield t,end


def collect(label,d):
    episodes=[]
    rows=lines(d/'episodes_summary.jsonl')
    for row in rows:
        i=row['ep_idx']
        rec=trace(d,i)
        assert row['actions']==[r['action'] for r in rec]
        if label!='VLFM':
            c=row['score_components']
            assert (c['alpha_0'],c['alpha_1'],c['lambda_cost'])==(1.,0.,.025)
            assert row['global_nav_backend']=='pointnav' and row['multitarget_no_stop']
        ev=matches(row,i)
        hits={m['gt_object_id']:m['discovery_step'] for m in ev['matches']}
        ts=sorted(hits.values())
        n=ev['n_gt']
        stats=metrics(ts,n)
        assert abs(stats['auc']-ev['mt_auc'])<1e-6
        motion=_compute_motion_and_view_metrics(rec)
        off=compute_offline_step_metrics(rec)
        runs=list(events(rec))
        coverage,quality=None,None
        if label==RESIDUAL and (CACHE/f'maps_{i:02}.npz').exists():
            with np.load(CACHE/f'maps_{i:02}.npz') as source:coverage,quality=source['coverage'],source['integral']
        elif 'quality_m2' in rec[0]:
            coverage=[r['observed_m2'] for r in rec]
            quality=[r['quality_m2'] for r in rec]
        gains=[(coverage[b]-coverage[a],quality[b]-quality[a]) for a,b in runs if b<len(rec) and coverage is not None]
        prefix=None
        first_trigger=None
        if label.startswith(RANDOM) or label==GEOMETRY:
            frozen=trace(BASE,i)
            first=min(next(events(frozen),(500,))[0],next(iter(runs),(500,))[0])
            prefix=all(frozen[k].get(key)==rec[k].get(key) for k in range(first)
                       for key in ('pose_xy','heading','rgb_fp','action','nbv_decision'))
            prefix=prefix and next(events(frozen),(500,))[0]==next(iter(runs),(500,))[0]
            if first<500:
                baseline=frozen[first]['nbv_decision']
                actual=rec[first]['nbv_decision']
                selection=actual.get('matched_selection',{})
                with np.load(CACHE/f'maps_{i:02}.npz') as source:
                    error=max(float(np.max(abs(np.array([r[k] for r in rec[:first+1]])-source[cache_key][:first+1])))
                              for k,cache_key in [('observed_m2','coverage'),('quality_m2','integral')])
                first_trigger=dict(step=first,max_prefix_map_integral_error=error,pre_state_equal=all(rec[first][k]==frozen[first][k] for k in ('rgb_fp','pose_xy','heading')),
                    score_equal=round(selection.get('residual_score',-1),4)==baseline.get('score'),
                    length_equal=len(selection.get('residual_plan',[]))==baseline.get('plan_len'))
        episodes.append(dict(first_trigger=first_trigger,method=label,episode=i,scene=Path(row['scene_id']).name,category=row['target_category'],
           gt=n,tp=len(ts),fp=ev['n_fp'],steps=len(rec),ttfd=ev['ttfd'],**stats,**motion,collisions=off['total_coll_off'],
           forward=sum(off['phase_fwd'].values()),prefix=prefix,gap=np.diff(ts).tolist(),times=hits,
           lengths=[b-a for a,b in runs],planned=[rec[a]['nbv_decision']['plan_len'] for a,b in runs],improvements=gains))
    return episodes


def summarize(rows):
    keys=['auc','first','additional','ttfd','reverse_traversal_m','view_repeat_ratio']+[f'recall_{b}' for b in BUDGETS]
    out={k:mean([r[k] for r in rows]) for k in keys}
    for k in ['tp','fp','gt','steps','reobs_steps','reobs_triggers','collisions','forward']:out[k]=sum(r[k] for r in rows)
    gains=[g for r in rows for g in r['improvements']]
    out.update(episodes=len(rows),precision=out['tp']/max(1,out['tp']+out['fp']),
       f1=2*out['tp']/max(1,out['gt']+out['tp']+out['fp']),collision_rate=100*out['collisions']/out['forward'],
       mean_gap=mean([v for r in rows for v in r['gap']]),observed_triggers=len(gains),
       area_per_trigger=mean([a for a,b in gains]),quality_per_trigger=mean([b for a,b in gains]),
       length_counts=dict(Counter(v for r in rows for v in r['lengths'])),
       planned_counts=dict(Counter(v for r in rows for v in r['planned'])),
       prefix_mismatch=[r['episode'] for r in rows if r['prefix'] is False],
       actions_per_trigger=out['reobs_steps']/out['reobs_triggers'] if out['reobs_triggers'] else None,
       action_share=out['reobs_steps']/out['steps'])
    out['steps_per_episode']=out['steps']/len(rows)
    out['ttfd_discovered']=mean([r['ttfd'] for r in rows if r['tp']])
    out['first_trigger_checks']=[r['first_trigger'] for r in rows if r['first_trigger']]
    for k in (2,3):
        sub=[r for r in rows if r['gt']>=k]
        for b in (250,500):out[f'discovery_{k}_by_{b}']=mean([sum(t<b for t in r['times'].values())>=k for r in sub])
    return out


def compare(rows,control):
    effects=[]
    for r,c in zip(rows,control):
        assert r['episode']==c['episode'] and r['gt']==c['gt']
        x,y=r['times'],c['times']
        denom=500*max(1,r['gt'])
        added=sum(500-x[k] for k in x.keys()-y.keys())/denom
        lost=sum(500-y[k] for k in y.keys()-x.keys())/denom
        shared=sum(y[k]-x[k] for k in x.keys()&y.keys())/denom
        assert abs(r['auc']-c['auc']-added+lost-shared)<1e-9
        effects.append(dict(episode=r['episode'],additional_instances=added,lost_instances=-lost,
                            shared_timing=shared,net_instances=added-lost,recovered=len(x.keys()-y.keys()),
                            lost=len(y.keys()-x.keys()),**{k:r[k]-c[k] for k in r if k in (
                            'auc','first','additional','tp','fp','ttfd','reobs_steps','reobs_triggers',
                            'view_repeat_ratio','reverse_traversal_m','collisions') or k.startswith('recall_')}))
    return dict(episodes=effects,paired={k:paired([e[k] for e in effects],[e['episode'] for e in effects])
                                        for k in effects[0] if k!='episode'})


def journal(summary):
    path=Path('docs/UPDATE.md')
    text=path.read_text()
    for label in (RANDOM,GEOMETRY):
        if label not in summary['methods'] or not list((METHODS[label]/'videos').glob('*BEST*')):continue
        m=summary['methods'][label]
        heading=next(line for line in text.splitlines() if line.startswith('### ') and str(METHODS[label].relative_to(ROOT)) in line)
        note=(f"**结果**　MT-17 AUC {m['auc']:.4f}，首目标 {m['first']:.4f}，后续目标 {m['additional']:.4f}，"
              f"TP {m['tp']}/88，FP {m['fp']}，补观 {m['reobs_triggers']} 次、{m['reobs_steps']} 步。")
        prefix,tail=text.split(heading,1)
        body,sep,rest=tail.partition('\n##')
        if '**结果**' not in body:
            text=prefix+heading+body.rstrip()+'\n\n'+note+'\n'+sep+rest
    for seed in (101,102):
        key=f'Random Re-obs seed {seed}'
        token=f'/{METHODS[key].name}`'
        if key not in summary['methods'] or token in text:continue
        m=summary['methods'][key]
        note=(f" 同一环境下 `{METHODS[key].relative_to(ROOT)}` 的 AUC 为 {m['auc']:.4f}、TP {m['tp']}/88。")
        lines=text.splitlines(True)
        a=next(i for i,v in enumerate(lines) if v.startswith('### ') and '/random_reobs`' in v)
        b=next(i for i in range(a+1,len(lines)) if lines[i].startswith('**结果**'))
        lines[b]=lines[b].rstrip()+note+'\n'
        text=''.join(lines)
    if text!=path.read_text():path.write_text(text)


def main():
    out=GROUP/'paired_analysis'
    data={k:collect(k,d) for k,d in METHODS.items() if (d/'episodes.csv').exists() and
          len(lines(d/'episodes_summary.jsonl'))==24}
    summaries={}
    for split,minimum in SPLITS.items():
        subset={k:[r for r in group if r['gt']>=minimum] for k,group in data.items()}
        comp={k:compare(subset[RESIDUAL],v) for k,v in subset.items() if k not in (RESIDUAL,'VLFM')}
        arms=[k for k in subset if k.startswith(RANDOM)]
        if len(arms)==3:
            # Each episode is one sampling unit even with several random runs.
            assembly={}
            for metric in comp[RANDOM]['paired']:
                indices=[r['episode'] for r in subset[RESIDUAL]]
                delta=np.mean([[r[metric] for r in comp[name]['episodes']] for name in arms],axis=0)
                assembly[metric]=paired(delta,indices)
            comp['Mean of three random policies']=dict(paired=assembly)
        summaries[split]=dict(methods={k:summarize(v) for k,v in subset.items()},residual_minus_control=comp)
    primary=summaries['MT-17']['methods']
    assert round(primary[RESIDUAL]['auc'],4)==.4675 and round(primary[DISABLED]['auc'],4)==.4029
    save(out/'summary.json',summaries)
    save(out/'recall_curves.csv',[dict(split=split,method=label,budget=b,recall=row[f'recall_{b}'])
        for split,table in summaries.items() for label,row in table['methods'].items() for b in BUDGETS])
    save(out/'episodes.csv',[r for group in data.values() for r in group])
    save(out/'manifest.json',dict(inputs={k:str(METHODS[k]) for k in data},budget=500,
        split='All-24 includes zero-target episode 06 with AUC/recall zero. Valid excludes it. MT also excludes six singletons.',
        outcome='Final Hungarian assignment at 1 m. No TP by budget = 500. Recall counts steps < budget.',
        uncertainty='5000 episode and scene cluster resamples; signed counts higher/equal/lower.',
        observation='First post-action observation minus pre-trigger, excluding truncated final actions. Area M>0; integral of max Gaussian quality in square metres.'))
    for k,m in primary.items():print(k,m['auc'],m['first'],m['additional'],m['tp'],m['reobs_triggers'],flush=True)
    journal(summaries['MT-17'])


if __name__=='__main__':
    main()
    from scripts.audit.region_opportunity import main as regions
    regions()
