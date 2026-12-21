"""Analysis uses outcome data only after all online decisions have been written."""
from audit import *
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import rankdata
from collections import Counter,defaultdict
import warnings
warnings.filterwarnings('ignore',message='An input array is constant')
CK=[25,50,100,150,200,300,400,500]
base=['M0','M1','M2','M4']
def save(df,k,detail=False):
    df.to_csv((OUT if detail else ART)/(k+'.csv'),index=False,na_rep='UNKNOWN',float_format='%.7g')
def first(a):
    return min(a) if len(a) else None
def boot(x,y,seed=100):
    a=pd.DataFrame({'scene':x,'v':y}).dropna().groupby('scene').v.mean().to_numpy()
    if len(a)<2:return (None,None)
    return tuple(np.quantile(np.random.default_rng(seed).choice(a,(3000,len(a))).mean(1),[.025,.975]))
def auc(y,x):
    k=pd.DataFrame({'y':y,'x':x}).dropna()
    y=k.y.to_numpy().astype(bool);x=k.x.to_numpy()
    n=y.sum();m=len(y)-n
    return (rankdata(x)[y].sum()-n*(n+1)/2)/(n*m) if n and m else None
def spearman(x,y):
    if len(set(x))<2 or len(set(y))<2:return None
    return spearmanr(x,y,nan_policy='omit')[0]
def meaningful(a,level=1):
    return (a['pix']>=[100,400,1600][level] and a['distance']<=[5,4,3][level]
        and a['angle']<=[38,30,20][level] and a['valid']>=.5)
def gt(g,i):return json.load(gzip.open(OUT/'gt'/f'{g}_{i}.json.gz'))
def historical(d,i):
    return next(a for a in read(OLD/'multi_verified'/d.parent.name/(d.name+'.json'))['per_episode'] if a['fixture_index']==i)
def report_events(data,d,i,e):
    rep=[]
    for f in data['frames']:
        for v in f['dets']:
            if v['report'] is not None:rep.append((f['t'],v['id'],v['label'],v['report']))
    if data['group'] in base:
        return [(v['step'],v['gt_instance_id'],v['outcome'],v['report_id']) for v in historical(d,i)['verified_reports']]
    seen={a[-1] for a in rep}
    for x in rows(d,'instance_reports',e):
        if x['report_id'] not in seen:rep.append((x['step'],None,'unknown',x['report_id']))
    return sorted(rep,key=lambda x:x[0])

def calculate(complete=True):
    cases=[];samples=[];budget=[];curves=[];segments=[];check=[];summ=[];areas=[];stages=[];verified=[]
    for g,i,d,e in [*multi(),*multi(OUT)]:
        if g.startswith('Branch') or g=='Replay':continue
        if not (OUT/'gt'/f'{g}_{i}.json.gz').exists():
            if complete:raise ValueError((g,i))
            continue
        data=gt(g,i);fs=data['frames']
        meta=dict(split=M[i]['split'],method=g,task=i,scene=M[i]['scene_name'])
        reachable=set(M[i]['reachable_target_ids'])
        ev=report_events(data,d,i,e)
        disc={}
        for t,k,label,rid in ev:
            if k in reachable and label=='true':disc.setdefault(k,t)
        n=len(reachable)
        T=e['episode_steps']
        summ.append(dict(**meta,n=n,steps=T,path=e['path_length'],unique=len(disc),recall=len(disc)/n,
            auc=sum(500-t for t in disc.values())/500/n,unknown=sum(a[2]=='unknown' for a in ev),
            false=sum(a[2]=='false' for a in ev),reports=len(ev),**{'at'+str(b):sum(t<b for t in disc.values()) for b in CK},
            **{'got'+str(b):int(len(disc)>=b) for b in range(1,5)}))
        if g not in base:continue
        assert len(fs)==T
        trace=rows(d,'search_v2',e)
        common=rows(d,'common_observation',e)
        again={(x['t'],v['report'],v['id']) for x in fs for v in x['dets'] if v['report'] is not None and v['label']=='true'}
        verified.append(dict(**meta,official=len(ev),confirmed_again=sum((t,rid,k) in again for t,k,l,rid in ev if l=='true'),true=sum(l=='true' for _,_,l,_ in ev)))
        missing=sum(not x['aligned'] for x in fs)
        hits=defaultdict(list);hyps=defaultdict(set)
        for f in fs:
            t=f['t']
            for x in f['dets']:
                if x['id'] is not None and x['instance'] is not None:hyps[x['instance']].add(x['id'])
            for a in f['items']:
                if a['k'] not in reachable:continue
                a.update(t=t,meaningful=meaningful(a),opportunity=meaningful(a) and a['detector'])
                hits[a['k']].append(a)
                if a['pix']>=25 and not a['uncertain'] and a['detector']:
                    samples.append(dict(**meta,**a))
        eps=[]
        for k in sorted(reachable):
            h=hits[k];t0=disc.get(k)
            def step(f):return first([x['t'] for x in h if f(x)])
            v=step(lambda a:a['pix']>=25);m=step(meaningful);o=step(lambda a:a['opportunity'])
            det=step(lambda a:a['det']);geo=step(lambda a:a.get('geo'));assoc=step(lambda a:a.get('assoc'))
            matches=[z for f in fs for z in f['dets'] if z['id']==k]
            merge=any(len(hyps[z['instance']])>1 for z in matches if z['instance'] is not None)
            uncertain=any(a['uncertain'] for a in h)
            assigned={z['instance'] for z in matches if z['instance'] is not None}
            ambiguity=any(z['association']=='ambiguous' for z in matches)
            if t0 is not None:cause='reported'
            elif det is None:cause='A' if v is None else 'B' if o is None else 'C'
            elif geo is None:cause='D'
            elif assoc is None or merge or (len(assigned)>1 and all(sum(z['instance']==j for z in matches)==1 for j in assigned)):cause='E'
            elif det>=T-1:cause='G'
            else:cause='F'
            strict='H' if cause!='reported' and (missing or uncertain or any(t[2]=='unknown' for t in ev)) else cause
            def at(t,name):return next((a.get(name) for a in h if a['t']==t),None)
            a=dict(**meta,id=k,visible=v,meaningful=m,opportunity=o,detected=det,geometry=geo,associated=assoc,
                confirmed=t0,reported=t0,cause=strict,observed_cause=cause,unaligned=missing,ambiguous=ambiguity,
                possible_merge=merge,uncertain=uncertain,distinct_hypotheses=len(assigned),
                loose=step(lambda x:meaningful(x,0)),tight=step(lambda x:meaningful(x,2)),
                any_pixel=step(lambda a:True),large=step(lambda a:a['pix']>=100),
                outside=det is not None and not at(det,'opportunity'),ever_opportunity_hit=any(a['opportunity'] and a['det'] for a in h),
                q_first=at(det,'q'),self_pre=at(det,'self_fraction'),error_first=at(det,'err'),error_report=at(t0,'err'),
                delay=t0-det if t0 is not None and det is not None else None,
                delay_m=trace[t0]['distance_m']-trace[det]['distance_m'] if t0 is not None and det is not None else None)
            for name,t in [('visible',v),('det',det),('report',t0)]:
                for term in ['binary','maximum','acc','count']:a[term+'_'+name]=at(t,term)
            cases.append(a);eps.append(a)
        for ch in data['checkpoints']:
            b=ch['t']
            for j,area in enumerate(ch['areas']):
                areas.append(dict(**meta,step=b,band=j,area=area,revisited=ch.get('revisited',[None]*5)[j]))
            if b not in CK:continue
            support={a['k']:a for a in ch['targets']}
            for a in eps:
                k=a['id'];fut=[x for x in hits[k] if x['t']>=b and x['pix']>=25]
                if a['reported'] is not None and a['reported']<b:continue
                check.append(dict(**meta,step=b,id=k,modeled=k in support,seen=a['visible'] is not None and a['visible']<b,
                    revisit=bool(fut),future_det=a['detected'] is not None and a['detected']>=b,
                    future_report=a['reported'] is not None,previous_det=a['detected'] is not None and a['detected']<b,
                    **support.get(k,{})))
        actions=np.array(e['actions'])
        path=np.array([r['distance_m'] for r in trace]);travel=np.diff(path)
        turns=np.isin(actions,[2,3]);blocked=(actions[:-1]==1)&(travel<.01)
        xy=np.array([r['pose'][:2] for r in trace])
        ng=np.array([r['new_explored_area_m2'] for r in trace])
        ns=np.array([r.get('new',0) for r in fs])
        valid=np.array([r['aligned'] for r in fs])
        counts=Counter(r['mode'] for r in trace)
        dec=[(t,r['decision']) for t,r in enumerate(trace) if r.get('decision')]
        switches=sum(r['chosen']['switched'] for t,r in dec)
        physical=read(OUT/'gt'/f'physical_{g}_{i}.json')
        budget.append(dict(**meta,steps=T,unspent=500-T,initial=counts['initialize'],explore=counts['explore'],
            object_approach=counts['navigate'],confirmation=0,recovery=0,other=T-counts['initialize']-counts['explore']-counts['navigate'],
            path_m=e['path_length'],turns=turns.sum(),degrees=turns.sum()*30,forward=(actions==1).sum(),
            forward_stalled=blocked.sum(),collision=sum(physical['collisions']) if all(physical['aligned']) else None,stop=int(actions[-1]==0),no_frontier_stop=int(actions[-1]==0 and not trace[-1].get('decision')),pointnav_stop=int(actions[-1]==0 and bool(trace[-1].get('decision'))),switches=switches,
            resets=e['pointnav_reset_count_eval'],new_geometry=(ng>0).sum(),new_surface=(ns>0).sum(),
            repeat_only=(valid&(ns==0)).sum(),new_visible_steps=len({a['visible'] for a in eps if a['visible'] is not None}),
            new_detection_steps=len({a['detected'] for a in eps if a['detected'] is not None}),reports=len(ev),invalid=missing,
            stalled_and_no_new=((ng[1:]==0)&(ns[1:]==0)&blocked&valid[1:]).sum(),
            simultaneous=sum(sum(x['det'] for x in f['items'])>=2 for f in fs)))
        def nwin(name,t,stop):return sum(a[name] is not None and t<=a[name]<stop for a in eps)
        for b in CK:
            end=min(T-1,b)
            curves.append(dict(**meta,step=b,geometry=ng[:b].sum(),new_surface=ns[:b].sum()*.0025,
                distance=path[end],turns=turns[:b].sum(),visible=nwin('visible',0,b),detected=nwin('detected',0,b),
                reports=nwin('reported',0,b),unseen=n-nwin('visible',0,b)))
        for b in range(0,81,5):
            if b>e['path_length']:continue
            curves.append(dict(**meta,meters=b,reports=sum(path[j]<=b for j in disc.values())))
        tracks=defaultdict(list)
        for t,a in dec:tracks[a['chosen']['track_id']].append((t,a))
        for track,seq in tracks.items():
            t,a=seq[0];c=a['chosen'];idx=c['index_base'];sel=a['selection']
            goal=np.array(c['xy']);dist=np.linalg.norm(xy[t]-goal)
            hist=[h for h in trace[t]['instance_status'] if h['reported']]
            nearest=min((np.linalg.norm(np.array(h['position_mean'][:2])-goal) for h in hist),default=None)
            for w in [10,25,50,100]:
                b=min(t+1+w,T)
                last=min(t+w,T-1)
                segments.append(dict(**meta,t=t,track=track,window=w,V=c['value'],rank=idx+1,
                    rank_fraction=idx/max(1,len(sel['candidate_xy'])-1),candidates=len(sel['candidate_xy']),
                    dist=dist,steps=last-t,segment_steps=len(seq),cost=path[last]-path[t],held=c['hold_used'],
                    E=fs[t].get('local',[None]*len(sel['candidate_xy']))[idx],reported_near=nearest,
                    visible=nwin('visible',t+1,b),detected=nwin('detected',t+1,b),reports=nwin('reported',t+1,b),
                    geometry=ng[t+1:b].sum(),stalls=blocked[t:last].sum(),reached=(np.linalg.norm(xy[t:b]-goal,axis=1)<.5).any(),
                    switched=seq[-1][0]+1<b,aligned=valid[t:b].all(),complete=t+w<T))
    for k,table in [('diagnosis',cases),('action_budget',budget),('curves',curves),('ablation_tasks',summ),
             ('observations',samples),('segments',segments),('frozen',check),('areas',areas),('match_audit',verified)]:
        save(pd.DataFrame(table),k,k not in ('diagnosis','action_budget'))
if __name__=='__main__':calculate('--partial' not in sys.argv)
