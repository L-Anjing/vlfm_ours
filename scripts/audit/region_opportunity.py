"""Retrospective accounting on recorded observations, never called by a policy."""
from collections import defaultdict,Counter
import itertools,math,sys,json
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scripts.audit.effective_memory_results import (CACHE,BASE,DATA,GROUP,METHODS,RESIDUAL,episode,lines,trace,
    matches,paired,save,metrics,mean,events,SPLITS,BUDGETS)
OUT=GROUP/'regional_opportunity'
ORIGINAL='Original'
SAFE='Safe empty excursions'
RELAXED='Optimistic empty branches'
ORDER='Reordered productive visits'
FAST='Optimistic visit ordering'


def reference(i):
    with np.load(CACHE/f'ref_{i:02}.npz') as f:
        tree=cKDTree(f['points'])
        labels=f['regions']
        def at(xy):
            dist,idx=tree.query(xy)
            return np.where(dist<=.35,labels[idx],-1)
        return at,f['portals'],f['goals'],labels


def locations(records):
    return np.array([r['pose_xy'] for r in records]),np.array([r['heading'] for r in records])


def visits(ids):
    ids=ids.copy()
    # Symmetric short crossing jitter removal for OFFLINE labels only.
    for _ in range(2):
        marks=np.r_[0,np.where(np.diff(ids)!=0)[0]+1,len(ids)]
        for a,b in zip(marks,marks[1:]):
            if a and b<len(ids) and b-a<4 and ids[a-1]==ids[b]:ids[a:b]=ids[b]
    marks=np.r_[0,np.where(np.diff(ids)!=0)[0]+1,len(ids)]
    return [(int(a),int(b),int(ids[a])) for a,b in zip(marks,marks[1:])]


def changes(i,records):
    at,portals,goals,labels=reference(i)
    pos,h=locations(records)
    v=visits(at(pos))
    cross=[]
    for (_,_,src),(t,b,dst) in zip(v,v[1:]):
        if src<0 or dst<0 or b-t<3:continue
        choices=[(np.linalg.norm(pos[t]-p[2:4]),k) for k,p in enumerate(portals) if {src,dst}==set(p[:2])]
        if not choices:continue
        gap,k=min(choices)
        if gap<=max(.75,portals[k,4]/2+.25):
            cross.append(dict(t=t,end=b,src=src,dst=dst,portal=k,gap=gap,width=portals[k,4]))
    return v,cross


class Connector:
    def __init__(self,i,poses,headings):
        import habitat_sim
        self.pf=habitat_sim.PathFinder()
        assert self.pf.load_nav_mesh(DATA[i]['scene_id'].replace('.glb','.navmesh'))
        self.ep=episode(i)[0]
        self.h=headings
        self.pos=poses
        self.rot=Rotation.from_quat(self.ep['start_rotation'])
        self.w=self.rot.apply(np.c_[-poses[:,1],np.zeros(len(poses)),-poses[:,0]])+self.ep['start_position']

    def cost(self,start,end):
        import habitat_sim
        path=habitat_sim.ShortestPath()
        a,b=self.w[[start,end]]
        path.requested_start=self.pf.snap_point(a)
        path.requested_end=self.pf.snap_point(b)
        if not self.pf.find_path(path):return 10**6
        if max(np.linalg.norm(a-path.requested_start),np.linalg.norm(b-path.requested_end))>.35:return 10**6
        edges=self.rot.inv().apply(np.diff(np.array(path.points),axis=0)) if len(path.points)>1 else np.empty((0,3))
        edges=edges[np.linalg.norm(edges,axis=1)>.01]
        angles=np.r_[self.h[start],np.arctan2(-edges[:,0],-edges[:,2]),self.h[end]]
        turns=np.abs(np.angle(np.exp(1j*np.diff(angles))))
        return int(np.ceil(turns/(np.pi/6)-.002).clip(min=0).sum()+np.ceil(path.geodesic_distance/.25-1e-4))


def visit_table(i,records,hits,quality):
    v,cross=changes(i,records)
    at,portals,goals,labels=reference(i)
    xy,h=locations(records)
    local={j for a,b in events(records) for j in range(a,b)}
    portal_counts=Counter(int(r) for p in portals for r in p[:2])
    rooms=Counter(goals)
    done=Counter()
    seen=set()
    decomposition=dict(first=0.,same=0.,new=0.,unassigned=0.)
    details=[]
    out=[]
    for j,(a,b,r) in enumerate(v):
        current=[(t,g) for t,g in hits if a<=t<b]
        returning=r in seen
        pending=rooms[r]-done[r]
        same_gate=j>0 and j+1<len(v) and v[j-1][2]==v[j+1][2] and v[j-1][2]>=0
        transit=j>0 and j+1<len(v) and v[j-1][2]!=v[j+1][2] and min(v[j-1][2],v[j+1][2])>=0
        if current:kind='Productive return' if returning else 'Productive visit'
        elif r<0:kind='Ambiguous'
        elif pending>0:kind='Missed productive'
        elif transit:kind='Necessary transit return' if returning else 'Empty transit'
        elif rooms[r]>0 and returning:kind='Exhausted revisit'
        elif same_gate and portal_counts[r]==1:kind='Empty dead end'
        else:kind='Ambiguous'
        eligible=same_gate and pending==0 and not current and r>=0 and not any(a-1<=t<=b+1 for t,g in hits)
        path=np.linalg.norm(np.diff(xy[max(0,a-1):b+1],axis=0),axis=1).sum()
        observed=None if quality is None else float(quality[min(b,len(quality)-1)]-quality[a])
        out.append(dict(start=a,end=b,room=r,visit=kind,length=path,tp=len(current),remaining=pending,
                        quality=observed,local=sum(k in local for k in range(a,b)),revisit=returning,
                        removable=bool(eligible),dead_end=portal_counts[r]==1,
                        approach_dwell=min(3,b-a) if j else 0))
        seen.add(r)
        for t,g in current:
            region=int(goals[g])
            assigned=region in labels and region>=0
            category=('first' if not details else 'unassigned' if not assigned else 'same' if done[region] else 'new')
            weight=(500-t)/500/len(goals)
            decomposition[category]+=weight
            near=any(np.linalg.norm(p[2:4]-xy[t])<1.0 for p in portals)
            details.append(dict(t=t,gt=g,room=region,visit=j,category=category,auc=weight,
                                same_visit=any(old['visit']==j and old['room']==region for old in details),
                                after_return=returning and r==region,at_entry=near,outside=assigned and r!=region,
                                interior=assigned and r==region and not near,local=t-1 in local,
                                turned_recently=any(records[k]['action'] in [2,3] for k in range(max(0,t-3),t))))
            done[region]+=1
    assert abs(sum(decomposition.values())-metrics([t for t,g in hits],len(goals))['auc'])<1e-8
    assert sum(v['end']-v['start'] for v in out)==len(records)
    return out,details,decomposition


def compress(records,visits,hits,connector,n):
    raw=[t for t,_ in hits]
    out={}
    for typ in (ORIGINAL,SAFE,RELAXED):
        spans=[]
        for v in visits:
            a,b=v['start']-1,v['end']
            if typ==ORIGINAL or not v['removable'] or (spans and a<spans[-1]['end']):continue
            gap=np.linalg.norm(connector.pos[a]-connector.pos[b])
            rot=abs(np.angle(np.exp(1j*(connector.h[b]-connector.h[a]))))
            if typ==SAFE and (not v['dead_end'] or gap>.5 or rot>math.pi/3+.002):continue
            cost=connector.cost(a,b)
            if cost>=b-a:continue
            spans.append(dict(start=a,end=b,cost=cost,saved=b-a-cost,distance=v['length']))
        for inspect in ([0] if typ==ORIGINAL else [0,1,2,3,6]):
            # Inspection cost charged to every distinct classified entry, including productive ones.
            entries=[v['start'] for v in visits[1:] if v['room']>=0]
            times=[t-sum(z['saved'] for z in spans if z['end']<=t)+inspect*sum(a<t for a in entries) for t in raw]
            out[typ+(' + '+str(inspect)+' steps' if inspect else '')]=dict(
                **metrics(times,n),saved=sum(z['saved'] for z in spans)-inspect*len(entries),
                opportunities=len(spans),distance=sum(z['distance'] for z in spans),
                shifted=sum(x!=y for x,y in zip(times,raw)),saved_tp_steps=sum(raw)-sum(times),
                times=times,intervals=spans if not inspect else [])
    # Reorder only actual productive visits. Retain all internal actions through last discovery,
    # or retain only the first-to-last TP span. Connect recorded poses over the real navmesh.
    groups=[(v,[t for t,g in hits if v['start']<=t<v['end']]) for v in visits if v['tp']]
    for typ in (ORDER,FAST):
        blocks=[(max(12,v['start']) if typ==ORDER else ts[0],ts[-1],ts) for v,ts in groups]
        if any(a>ts[0] for a,_,ts in blocks):continue
        costs={(a,b):connector.cost(a,b) for a in [12]+[z[1] for z in blocks] for b,_,_ in blocks}
        best=raw
        chronological=raw
        shifted=0
        reordered=0
        for order in itertools.permutations(range(len(blocks))) if len(blocks)<=8 else []:
            t=prev=12
            discovery=[]
            for k in order:
                a,b,ts=blocks[k]
                t+=costs[prev,a]
                discovery.extend(t+dt-a for dt in ts)
                t+=b-a
                prev=b
            if (order==tuple(range(len(blocks))) and discovery and max(discovery)<500
                    and sum(discovery)<sum(raw)):
                chronological=discovery
            if discovery and max(discovery)<500 and sum(discovery)<sum(best):
                best=discovery
                shifted=sum(t!=u for t,u in zip(best,[t for k in order for t in blocks[k][2]]))
                reordered=sum(k!=idx for idx,k in enumerate(order))
        out[typ+' without sorting']=dict(**metrics(chronological,n),times=chronological,
                opportunities=len(blocks),reordered=0,saved_to_last=(raw[-1]-chronological[-1]) if raw else 0,
                shifted=sum(x!=y for x,y in zip(chronological,raw)),saved_tp_steps=sum(raw)-sum(chronological))
        out[typ]=dict(**metrics(best,n),times=best,opportunities=len(blocks),reordered=reordered,
                       saved_to_last=(raw[-1]-best[-1]) if raw else 0,
                       shifted=shifted,saved_tp_steps=sum(raw)-sum(best))
    return out


def budget(visits):
    totals=Counter()
    for v in visits:
        length=v['end']-v['start']
        totals['Local re-observation']+=v['local']
        totals[v['visit']]+=length-v['local']
    return dict(totals)


def main():
    records=[]
    oracle=[]
    for method,d in METHODS.items():
        if not (d/'episodes.csv').exists():continue
        for row in lines(d/'episodes_summary.jsonl'):
            i=row['ep_idx']
            seq=trace(d,i)
            hits=[(m['discovery_step'],m['gt_idx']) for m in matches(row,i)['matches']]
            at,ports,goals,labels=reference(i)
            integral=None
            if method==RESIDUAL:integral=np.load(CACHE/f'maps_{i:02d}.npz')['integral']
            elif 'quality_m2' in seq[0]:integral=[r['quality_m2'] for r in seq]
            table,details,parts=visit_table(i,seq,hits,integral)
            if method==RESIDUAL:coverage=np.load(CACHE/f'maps_{i:02d}.npz')['coverage']
            elif 'observed_m2' in seq[0]:coverage=[r['observed_m2'] for r in seq]
            else:coverage=None
            for v in table:
                v['observed_area']=None if coverage is None else float(coverage[min(len(seq)-1,v['end'])]-coverage[v['start']])
            if method==RESIDUAL:
                estimates=compress(seq,table,hits,Connector(i,*locations(seq)),len(goals))
                oracle.append(estimates)
            degree=Counter(int(k) for p in ports for k in p[:2])
            area=sum(labels>=0)*.01
            records.append(dict(method=method,episode=i,scene=DATA[i]['scene_id'],gt=len(goals),steps=len(seq),parts=parts,
               details=details,visits=table,budget=budget(table),rooms=len(set(labels)-{-1}),area=area,
               density=len(goals)/area,portals=len(ports),leaf=sum(d==1 for d in degree.values()),
               branches=sum(d>=3 for d in degree.values()),scale='Large' if area>=100 else 'Medium' if area>=60 else 'Small',
               topology='Branched' if sum(d>=3 for d in degree.values())>=2 else 'Low branching',
               **metrics([t for t,g in hits],len(goals))))
    assert len(oracle)==24
    results={}
    for split,minimum in SPLITS.items():
        subset=[r for r in records if r['gt']>=minimum]
        indices=[r['episode'] for r in subset if r['method']==RESIDUAL]
        methods={}
        for key in METHODS:
            rows=[r for r in subset if r['method']==key]
            if not rows:continue
            parts={name:mean([r['parts'][name] for r in rows]) for name in rows[0]['parts']}
            detail=[x for r in rows for x in r['details']]
            totals=Counter()
            for r in rows:totals.update(r['budget'])
            by_kind=defaultdict(list)
            for r in rows:
                for v in r['visits']:by_kind[v['visit']].append(v)
            methods[key]=dict(parts=parts,auc=sum(parts.values()),budget=totals,
                visit_stats={k:dict(count=len(v),steps=sum(x['end']-x['start'] for x in v),tp=sum(x['tp'] for x in v),
                                     observed_area=mean([x['observed_area'] for x in v if x['observed_area'] is not None]),quality=mean([x['quality'] for x in v if x['quality'] is not None])) for k,v in by_kind.items()},
                discovery=Counter(x['category'] for x in detail),tags={k:sum(x[k] for x in detail) for k in
                        ('same_visit','after_return','at_entry','outside','interior','local','turned_recently')})
        diagnostics={}
        for key in oracle[0]:
            rows=[oracle[i][key] for i in indices]
            diagnostics[key]=dict(**{k:mean([r[k] for r in rows]) for k in rows[0] if k not in ('intervals','times')},
               paired=paired([oracle[i][key]['auc']-oracle[i][ORIGINAL]['auc'] for i in indices],indices))
        for name in [ORDER,FAST]:
            diagnostics[name]['increment_from_order_only']=paired([
                 oracle[i][name]['auc']-oracle[i][name+' without sorting']['auc'] for i in indices],indices)
        strata={}
        for feature in ('scale','topology'):
            for group in sorted(set(r[feature] for r in subset)):
                sub=[r for r in subset if r[feature]==group]
                ids=[r['episode'] for r in sub if r['method']==RESIDUAL]
                strata[group]=dict(episodes=ids,scenes=len(set(DATA[i]['scene_id'] for i in ids)),
                        empty_cost=mean([oracle[i][RELAXED]['saved'] for i in ids]),
                        relaxed_effect=paired([oracle[i][RELAXED]['auc']-oracle[i][ORIGINAL]['auc'] for i in ids],ids),
                        methods={key:{k:mean([r[k] for r in sub if r['method']==key]) for k in ['auc']+[f'recall_{b}' for b in BUDGETS]} for key in methods})
        for key,m in methods.items():
            rows=[r for r in subset if r['method']==key]
            budget_total=sum(m['budget'].values())
            assert budget_total==sum(r['steps'] for r in rows)
            m['unused']=500*len(rows)-budget_total
            m['budget_ratio']={k:v/budget_total for k,v in m['budget'].items()}
            m['steps_per_tp']=budget_total/max(1,sum(len(r['details']) for r in rows))
            m['initial_visits']=sum(v['end']-v['start'] for r in rows for v in r['visits'] if not v['revisit'] and v['room']>=0)
            m['dead_end_mean']=mean([v['end']-v['start'] for r in rows for v in r['visits'] if v['visit']=='Empty dead end'])
        results[split]=dict(methods=methods,oracle=diagnostics,strata=strata)
    save(OUT/'summary.json',results)
    save(OUT/'manifest.json',dict(region='Semantic floor/rug/carpet mesh texture nearest-five vote <0.38m, propagate along 10cm reachable floor graph at most 2m, reject islands <0.5m2. GT via annotation room ID.',
       scope='Timing proxies on logged detections, never new discoveries. 12 initial actions. Entry cost charged at all assigned transitions. Safe requires single seam, gap <=0.5m, angle <=60deg. Reconnect via NavMesh plus 30deg heading costs. Ordering retains productive visit prefixes vs first-to-last spans. No PointNav guarantee.',
       budget='Local actions take priority over visit class. Entering different exits is transit proxy, not a proof of necessity. Turn within 3 actions is observational.',
       grouping='Small <60, medium 60–100, large >=100 m2. Branched means at least 2 degree-three junctions.'))
    save(OUT/'episodes.csv',[{**r,'visits':json.dumps(r['visits'],default=lambda x:x.item()),
                              'details':json.dumps(r['details'],default=lambda x:x.item()),
                              'oracle':json.dumps(oracle[r['episode']],default=lambda x:x.item()) if r['method']==RESIDUAL else None} for r in records])
    for method,v in results['MT-17']['methods'].items():print(method,v['parts'],v['discovery'])
    for k,v in results['MT-17']['oracle'].items():print(k,v['auc'],v.get('saved'),v['opportunities'])


if __name__=='__main__':main()
