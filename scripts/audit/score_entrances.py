"""Event scoring with paired within-episode comparisons, no training or score fitting."""
from collections import defaultdict,Counter
import json
import numpy as np
from scripts.audit.effective_memory_results import CACHE,GROUP,save,paired,mean,SPLITS
OUT=GROUP/'entrance_semantics'
METHODS={'Geometry only':'geometry','Direct target':'direct','Concise target':'concise',
         'Explicit context':'explicit','Concise + explicit':'fusion','Places365':'scene',
         'Places365 + objects':'scene_objects','Spatial shuffle':'shuffle','Oracle':'oracle'}
LABELS=['remaining','visible','density','opportunity','utility','covered','quality_gain']
def score_group(x,y,cost):
    """Rows of x are independent permutations. Evaluate rankings only within episodes."""
    scores=np.atleast_2d(x)
    contrast=y[:,None]-y[None,:]
    dif=scores[:,:,None]-scores[:,None,:]
    pred=dif>0
    ties=dif==0
    credit=pred+.5*ties
    want=contrast>0
    rank=mean(credit[:,want].flatten()) if want.any() else None
    idx=y>0
    out=dict(pair_accuracy=rank)
    if idx.any() and not idx.all():
        wins=idx[:,None]&~idx[None,:]
        out['auroc']=mean(credit[:,wins].flatten())
        precision=((~pred)*idx[None,None,:]).sum(2)/(~pred).sum(2)
        out['average_precision']=precision[:,idx].mean()
    # Half-capacity retrospective ranking diagnostic with fractional ties.
    high=(dif<0).sum(2)
    choose=np.clip((np.ceil(len(y)/2)-high)/ties.sum(2),0,1)
    top=np.clip((1-high)/ties.sum(2),0,1)
    out.update(regret=y.max()-(top@y).mean(),precision=(choose@idx).mean()/np.ceil(len(y)/2),
               deferred_mass=((1-choose)@y).mean(),
               cost_utility=((choose@y)/(choose@cost)).mean())
    if idx.any():
        out['recall']=(choose@idx).mean()/idx.sum()
        out['false_defer']=1-out['recall']
    return {k:v for k,v in out.items() if v is not None}


def scores(rows,detail):
    results={}
    groups=defaultdict(list)
    for r in rows:groups[r['episode']].append(r)
    for label in LABELS if detail else ['remaining']:
        per=defaultdict(dict)
        for i,subset in groups.items():
            if len(subset)<2:continue
            y=np.array([e[label] for e in subset])
            costs=np.array([e['cost'] for e in subset])
            signal=np.array([e['fusion'] for e in subset])
            rng=np.random.default_rng(100+i)
            shuffle=np.array([rng.permutation(signal) for _ in range(100)])
            for name,key in METHODS.items():
                x=y if key=='oracle' else shuffle if key=='shuffle' else np.array([e[key] for e in subset])
                if label=='covered' and key=='geometry':x=-x
                per[name][i]=score_group(x,y,costs)
        table={}
        for name,values in per.items():
            keys=set(k for v in values.values() for k in v)
            table[name]={k:mean([v[k] for v in values.values() if k in v]) for k in sorted(keys)}
            table[name].update(episodes=len(values),ranked_episodes=sum('pair_accuracy' in v for v in values.values()),
                               discriminating_episodes=sum('auroc' in v for v in values.values()))
            if detail:
                for key in ('auroc','pair_accuracy','regret'):
                    ids=[i for i,v in values.items() if key in v]
                    if len(ids)>1:
                        table[name][key+'_minus_geometry']=paired([values[i][key]-per['Geometry only'][i][key] for i in ids],ids)
        results[label]=table
    return dict(events=len(rows),outcomes=results)


def main():
    raw=[json.loads((CACHE/f'events_{i:02}.json').read_text()) for i in range(24)]
    all_events=[e for ep in raw for e in ep['events']]
    out={}
    for split,minimum in SPLITS.items():
        local=[r for ep in raw for r in ep['local'] if r['gt']>=minimum]
        mat=np.vstack([np.load(CACHE/f'maps_{i:02}.npz')['binary'].reshape(-1,6) for i,e in enumerate(raw)
                     if e['local'] and e['local'][0]['gt']>=minimum])
        assert len(mat)==len(local)
        good=mat[mat[:,3]==1]
        binary=dict(triggers=len(mat),verified=len(good),changed=sum(good[:,1]==0),surviving=sum(good[:,2]==1),
                    mean_residual_score_loss=mean(good[:,4]),mean_actions=mean(good[:,5]))
        data={'Binary coverage':binary}
        for key in ('near','exit_soon','interior','side_known','implicit','other','all'):
            part=[r for r in local if (not r['implicit'] if key=='other' else key=='all' or r[key])]
            obs=[r['improvement'] for r in part if r['improvement'] is not None]
            data[key]=dict(triggers=len(part),with_far_side=len(obs),far_side_positive=sum(x>1e-6 for x in obs),
                           far_side_quality=mean(obs),additional_25=mean([r['additional'] for r in part]),
                           return_50=mean([r['revisit'] for r in part]))
        for source in ['Reference entrances','Causal proposals']:
            rows=[r for r in all_events if r['gt']>=minimum and r['source']==source]
            eligible=[r for r in rows if r['matched']]
            table=dict(total=len(rows),eligible=len(eligible),unique_episodes=len(set(r['episode'] for r in eligible)),
                       remaining_events=sum(r['remaining']>0 for r in eligible),entered=sum(r['entered'] for r in eligible))
            if split!='All-24':
                table['all']=scores(eligible,True)
                for regime in ('Continued search','Weak evidence','Pure context'):
                    table[regime]=scores([e for e in eligible if e['regime']==regime],False)
                for key in ('registry','revisit'):
                    for value in (True,False):
                        table[f'{key} {value}']=scores([e for e in eligible if bool(e[key])==value],False)
            data[source]=table
        out[split]=data
    latency=np.concatenate([np.load(CACHE/f'places_{i:02}.npz')['latency'] for i in range(24)])
    save(OUT/'manifest.json',dict(places_calls=len(latency),places_frames=12000,places_cpu_ms=np.percentile(latency*1000,[50,95]),
        places_gpu_bytes=0,blip_new_calls=0,blip_cached_latency=None,registry_corrections=sum(x['adjustments'] for x in raw),
        method='Fixed scene priors and co-occurrence cues; Places365 ResNet50 on CPU. Frozen BLIP-2 ITC windows in preceding 6 frames incl current, visibility is depth vs AABB proxy. No fitted rules.',
        event='First 0.5–2.5 m approach, within horizontal FOV. Causal openings are computed on historical raw walls only. Reference includes retrospective crossing choice. Exclude unsupported assignments; matching a seam alone does not verify doorway direction.',
        endpoints='Destination remaining GT, AABB evidence, GT/m², destination TP in next 50, GT per estimated action, >50% of reference floor at Q>.25, floor Q gain within 50 steps. Observational proxies only.',
        scoring='Within episode, then macro-average. Cost = ceil((distance+1)/0.25). Rank first ceil(half), ties fractional. Not a causal deployable threshold. AUROC requires both classes. Deferred mass counts target-event exposures, not unique instances. Shuffle = 100 within-episode permutations offline.',
        peek='Near <=1m. Implicit proxy requires same-side until end and >=.05 quality m² gain in other room within 2m. Follow-up windows can overlap. Binary reranks at original triggers with approximate fixed global reference.'))
    save(OUT/'summary.json',out)
    save(OUT/'episodes.csv',[dict(episode=i,adjustments=e['adjustments'],events=json.dumps(e['events']),local=json.dumps(e['local'])) for i,e in enumerate(raw)])
    for name in ('Reference entrances','Causal proposals'):
        r=out['MT-17'][name]
        print(name,r['total'],r['eligible'],[(m,round(v.get('auroc',0),3)) for m,v in r['all']['outcomes']['remaining'].items()])


if __name__=='__main__':main()
