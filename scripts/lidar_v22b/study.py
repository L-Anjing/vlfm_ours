"""Fixed-budget paired analysis. Event times count actions already executed (0-based)."""
from history import *
from common_metrics import episode_common_metrics
import sys
groups='ABCDEFGHI'
pairs='BA CB DC ED FB GE HG HE IB HB'.split()
horizons=[50,100,200,300,400,500]
def path(i,g):return base/'formal'/f'{g}{i}'
def ratio(x,n):return x/n if n else np.nan
def first_diff(a,b):
    return next((t for t,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)) if len(a)!=len(b) else None)
def route(r,d,dist,first):
    # Spatial recurrence proxies, not permanent labels of waste.
    xy=np.array([v['pose'][:2] for v in r])
    delta=np.diff(xy,axis=0)
    mid=(xy[1:]+xy[:-1])*.5
    cells=np.floor((xy+1.5)/3).astype(int)
    visited={};entries=0;turnback=transit=uncertain=stalled=productive=turn_new=0
    stall_steps=revisit=0;fd=0.;old=[];prev=None;beg=0
    progress=np.array([u['new_area']>0 or v['evidence_delta_2d_m2']>0 or v['new_surface_voxels']>0 for u,v in zip(d,r)])
    for stamps in first.values():progress[list(stamps.values())]=True
    for t,(u,v) in enumerate(zip(d,r)):
        if u.get('chosen') is not None:
            angle=v['decision']['chosen']
            if prev is None or angle['switched']:
                now=np.array(u['goal'])
                if len(old)>1 and np.min(np.linalg.norm(np.asarray(old[:-1])-now,axis=1))<.75:
                    revisit+=1;fd+=sum(dist[beg:t])
                old.append(now);beg=t
            prev=u['goal']
        f=tuple(cells[t])
        if f in visited and t-visited[f]>=20:entries+=1
        visited[f]=t
        if t and d[t-1]['action'] in (2,3) and progress[t]:turn_new+=1
        if t>=20 and t+50<len(d) and not progress[t-19:t+51].any():
            stalled+=dist[t-1];stall_steps+=1
        if t<=10 or dist[t-1]<.05:continue
        # Retrace within .30 m, opposite heading (cos <= -.7), gap >=10 actions.
        ids=np.where(np.linalg.norm(mid[:t-10]-mid[t-1],axis=1)<.30)[0]
        if len(ids) and np.any(delta[ids]@delta[t-1]<-.7*np.linalg.norm(delta[ids],axis=1)*np.linalg.norm(delta[t-1])):
            turnback+=dist[t-1]
            if progress[t]:productive+=dist[t-1]
            elif progress[t+1:t+51].any():transit+=dist[t-1]
            else:uncertain+=dist[t-1]
    return dict(frontier_revisit_count=revisit,frontier_revisit_distance=fd,region_reentry=entries,backtrack=turnback,
        backtrack_with_gain=productive,transit_proxy=transit,unresolved_backtrack=uncertain,new_view_turns=turn_new,
        strict_stall_m=stalled,strict_stall_steps=stall_steps)
def extract(i,g):
    p=path(i,g);a=read(p/'done.json');gt=read(p/'gt.json')
    d=lines(p,'decisions');r=lines(p,'search_v2');cm=lines(p,'common_observation');n=gt['n']
    act=a['actions'];N=len(act)
    assert len(r)==len(d)==N==len(gt['path'])==len(cm) and n==M[i]['reachable_count']
    assert act==[x['action'] for x in d] and N<=500
    assert N==500 or act[-1]==0
    rep=gt['reports'];first=gt['first']
    out=dict(split=M[i]['split'],scene=M[i]['scene_name'],task=i,method=g)
    meta=out.copy()
    for name,b in first.items():
        stamps=sorted(b.values())
        out[name]=len(b);out[name+'_recall']=len(b)/n
        out[name+'_auc']=sum(500-t for t in stamps)/500/n
        out[name+'_first']=min(stamps,default=np.nan)
        for k in horizons:out[name+str(k)]=sum(t<k for t in stamps)
        if name=='report':
            out['second']=stamps[1] if len(stamps)>1 else np.nan
            out['third']=stamps[2] if len(stamps)>2 else np.nan
    pos=[x['id'] for x in rep if x['status']=='true']
    false=sum(x['status']=='false' for x in rep)
    dup=len(pos)-len(set(pos))
    last=d[-1]
    out.update(n=n,unique=out['report'],recall=out['report_recall'],auc=out['report_auc'],steps=N,unused=500-N,
        reason=last['reason'] if act[-1]==0 else 'budget',terminal=int(act[-1]==0),unknown_frames=len(gt['unknown']),
        max_pose_error=gt['max_pose_error'],collision_diff=gt['collision_diff'],true=len(pos),false=false,
        unknown_reports=len(rep)-len(pos)-false,duplicates=dup,precision=ratio(len(pos),len(pos)+false),duplicate_rate=ratio(dup,len(pos)),
        path=sum(gt['path']),turns=act.count(2)+act.count(3),degrees=30*(act.count(2)+act.count(3)),collision=sum(a['collision']),
        resets=sum(x['reset'] for x in d),seconds=a['seconds'],peak_process_mib=a['peak'],coverage=last['coverage'],
        camera_only=np.mean([x['camera_only_vs_explored'] for x in d if 'camera_only_vs_explored' in x]),
        explored_only=np.mean([x['explored_only'] for x in d if 'explored_only' in x]),
        action_sha256=hashlib.sha256(bytes(act)).hexdigest())
    exits=[x for x in d if x.get('unexpected')]
    out.update(unexpected_pointnav_stop=len(exits),recovered_local_stop=sum(x.get('recovered',False) for x in exits),
        recovery_actions=sum(x.get('recovered',False) for x in exits),no_frontier_stop=int(last.get('empty',False)),
        map_boundary_failure=int(last['reason']=='map_edge'))
    out.update(episode_common_metrics(cm,list(first['report'].values())))
    out.update(route(r,d,gt['path'],first))
    def total(key):return sum(v.get(key,0) or 0 for v in r)
    out.update(repeated_surface=ratio(total('visible_surface_voxels')-total('new_surface_voxels'),total('visible_surface_voxels')),
        repeated_effective=ratio(total('repeated_surface_voxels'),total('visible_surface_voxels')),
        evidence_added=total('evidence_delta_2d_m2'),switches=sum(v.get('decision',{}).get('chosen',{}).get('switched',False) for v in r))
    dec=[x for x in d if 'held' in x];re=[x for x in dec if 'choices' in x]
    out.update(decisions=len(dec),holds=sum(x['held'] for x in dec),reselect=len(re),valid=0,lidar_unknown=0,competitive=0,
        changes=0,lidar_changes=0,memory_changes=0,binary_vs_acc=0,score_affected=0,penalized=0,instant_change=0)
    table=[];chain=[]
    for x in re:
        z=x['choices'];s=x['scores'];f=x['features'];idx=x['chosen'];sel=f[idx]
        assert s['choice']==z.get(g,z['B'])
        ref=z['E'] if g in 'GH' else z['B']
        geo=z['E'] if g in 'GH' else z.get(g,z['B']) if g in 'CDEI' else z['B']
        mem=z[g]!=ref if g in 'FGH' else False
        valid=sum(y['valid'] for y in f)
        out['valid']+=valid;out['lidar_unknown']+=len(f)-valid;out['competitive']+=s['competitive']
        out['changes']+=idx!=z['B'];out['lidar_changes']+=geo!=z['B'];out['memory_changes']+=mem
        out['binary_vs_acc']+=z['G']!=z['H']
        out['penalized']+=max(s['penalty'])>0
        out['score_affected']+=max(s['penalty']+s['bonus'])>0
        table.append(dict(**meta,t=x['t'],n=len(f),competitive=s['competitive'],valid=valid,original=x['original'],chosen=idx,
            reason=x['reason'],geometry=max((j for j in range(len(f)) if f[j]['valid']),key=lambda j:f[j]['gain'],default=None),
            V=sel['V'],gain=sel['gain'],local=sel['local'],bonus=s['bonus'][idx],penalty=s['penalty'][idx],
            maximum_penalty=max(s['penalty']),score=s['score'][idx],changed=idx!=z['B'],memory_changed=mem,
            shadow_without_lidar=z['F'] if g in 'FH' else z['B'],shadow_without_memory=ref if g in 'FGH' else idx,**z))
        for y in f:
            for sensor,u in [('lidar',y),('camera',y['cam'])]:
                valid=u.get('valid',False)
                prior=valid and u.get('prior',False)
                supported=prior and u['support']>=.75 and (sensor=='lidar' or u['unknown']<.1)
                low=supported and u['gain']<=.25
                chain.append(dict(**meta,sensor=sensor,total=1,valid=int(valid),prior=int(prior),supported=int(supported),
                    low_novel=int(low),eligible=int(u.get('eligible',False)),sufficient=int(u.get('eligible',False) and u['acc']>=.8),
                    memory_area=u.get('memory_area',0),missing=u.get('memory_missing',np.nan),quality=u.get('acc',np.nan)))
    for control in 'AB':
        acts=read(path(i,control)/'done.json')['actions']
        out['action_diff_'+control]=sum(l!=b for l,b in zip(act,acts))
        out['first_diff_'+control]=first_diff(act,acts)
    timing=[{**meta,**{k:x.get(k,np.nan) for k in ['mapping_ms','camera_ms','prediction_ms','selection_ms','evidence_ms']},
             'extra_ms':sum(x.get(k,0) for k in ['mapping_ms','camera_ms','prediction_ms','evidence_ms'])} for x in d]
    return out,table,chain,timing

def paired(df):
    rng=np.random.default_rng(100);rows=[];detail=[];scenes=[]
    measures=['unique','recall','auc','exposure','exposure_recall','exposure_auc','coverage','visible','detection','path',
        'repeated_surface','repeated_effective','redundant_search_distance_m','strict_stall_m','backtrack','frontier_revisit_count','switches','unused']
    for split,b in df.groupby('split'):
        for g,h in pairs:
            a=b[b.method==g].set_index('task').sort_index();c=b[b.method==h].set_index('task').sort_index()
            assert a.index.equals(c.index)
            delta=a[measures]-c[measures]
            hashes=(a.action_sha256!=c.action_sha256)
            for i,z in delta.iterrows():
                first=first_diff(*[read(path(i,t)/'done.json')['actions'] for t in (g,h)])
                detail.append(dict(split=split,pair=g+'-'+h,task=i,scene=a.loc[i,'scene'],different=hashes[i],first_diff=first,**z.to_dict()))
            u=delta.groupby(a.scene)
            sg=u.mean()
            for s,z in sg.iterrows():scenes.append(dict(split=split,pair=g+'-'+h,scene=s,**z.to_dict()))
            ids=rng.integers(0,len(sg),(5000,len(sg)))
            draws=u.sum().values[ids].sum(1)/u.size().values[ids].sum(1)[:,None]
            for j,m in enumerate(measures):
                v=delta[m];lo,hi=np.percentile(draws[:,j],[2.5,97.5])
                rows.append(dict(split=split,pair=g+'-'+h,measure=m,n=len(v),actions_changed=hashes.sum(),mean=v.mean(),median=v.median(),
                    plus=(v>1e-8).sum(),tie=(v.abs()<=1e-8).sum(),minus=(v< -1e-8).sum(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(dest/'paired_comparison.csv',index=False)
    pd.DataFrame(detail).to_csv(base/'paired_tasks.csv',index=False)
    pd.DataFrame(scenes).to_csv(base/'paired_scenes.csv',index=False)
def study(ids,partial=False):
    target=base if partial else dest
    records=[];tables=[];memory=[];time=[]
    for i in ids:
        for g in groups:
            row,dec,chain,tm=extract(i,g)
            records.append(row);tables+=dec;memory+=chain;time+=tm
    df=pd.DataFrame(records)
    df.to_csv(target/'episodes.csv',index=False)
    pd.DataFrame(tables).to_csv(target/'frontier_decisions.csv',index=False)
    keys=['split','method']
    tr=pd.DataFrame(memory)
    tr.groupby(keys+['sensor']).agg({**{k:'sum' for k in ['total','valid','prior','supported','low_novel','eligible','sufficient']},
        'memory_area':'mean','missing':'mean','quality':'mean'}).reset_index().to_csv(target/'memory_analysis.csv',index=False)
    times=pd.DataFrame(time)
    times.groupby(keys)[[k for k in times if k.endswith('_ms')]].quantile([.50,.95]).to_csv(base/'timing.csv')
    print(times.select_dtypes('number').quantile([.50,.95]).round(3).to_string())
    summary=[]
    for (sp,g),b in df.groupby(keys):
        means=b.select_dtypes('number').mean().to_dict()
        for k in ['task','n','steps']:means.pop(k,None)
        summary.append(dict(split=sp,method=g,tasks=len(b),reachable=b.n.sum(),micro=b.unique.sum()/b.n.sum(),
            pooled_precision=ratio(b.true.sum(),b.true.sum()+b.false.sum()),pooled_duplicate=ratio(b.duplicates.sum(),b.true.sum()),
            **means,**{k+'_n':b[k].count() for k in ['visible_first','detection_first','report_first','second','third']}))
    out=pd.DataFrame(summary)
    out.to_csv(target/'metrics.csv',index=False)
    print(out[['split','method','unique','recall','auc','exposure','coverage','memory_changes','lidar_changes','backtrack']].round(3).to_string(index=False))
    if not partial:
        paired(df)
        assert len(df)==162 and df.unknown_frames.sum()==0
        assert df.query("method=='A' and split=='main'")[['n','visible','exposure','detection','unique']].sum().tolist()==[208,109,95,66,47]
if __name__=='__main__':
    study(list(map(int,sys.argv[1:])) or sorted(tasks()),len(sys.argv)>1)
