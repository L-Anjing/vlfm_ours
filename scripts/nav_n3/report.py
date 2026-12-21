"""Reconcile original and new segment definitions. Macro denominators count usable episodes explicitly."""
from goal_audit import *
from analyze_fourway import analyze_run,frontier_reach_general
from collections import Counter
from vlfm.navigation.discrete import wrap
def local():
    d=base/'controlled'
    samples=read(d/'samples.json');out=[]
    for j,u in enumerate(samples):
        z=read(d/f's{j}.json')
        for v in z:
            log=v.pop('trace')
            app=[norm(x['app'],s) for x in log if x['app'] is not None for s in (x['pose'],x['next'])]
            v.update(id=j,approach=min(app,default=1e9)<=R or v['reason']=='arrived',
                physical50=min([norm(x['next'],v['f']) for x in log],default=1e9)<=.5,
                productive_and_near=v['productive'] and v['physical'],exhausted=v['n']>=50)
            out.append(v)
    q=pd.DataFrame(out)
    q.to_csv(dest/'controlled.csv',index=False)
    q.groupby(['mode','tag'])[['n','collisions','turns','distance','physical','physical50','approach','productive','area']].agg(['sum','mean','size']).to_csv(base/'controlled_summary.csv')
def reach(q):
    stats=[]
    for g,b in q.groupby('method'):
        for name,f in [('all',b),('uncensored',b[~b.censored]),('determinate',b[b.completion|b.nav_failure])]:
            for k in ['physical','approach','productive','completion','nav_failure','planner_failure','controller_failure','switch','censored','ambiguous','external','unknown','observed_after','physical_50','physical_75','approach_50','approach_75']:
                stats.append(dict(method=g,scope=name,measure=k,numerator=f[k].sum(),denominator=len(f),micro=f[k].mean(),
                    macro=f.groupby('task')[k].mean().mean(),macro_n=f.task.nunique(),excluded=len(b)-len(f)))
    pd.DataFrame(stats).to_csv(dest/'frontier_reach_audit.csv',index=False)

def legacy_reach_audit(episodes):
    path=dest/'frontier_reach_audit.csv'
    base=pd.read_csv(path)
    base=base[base.measure!='legacy_frontier_reach']
    rows=[]
    for g,b in episodes.groupby('backend'):
        v=b['legacy_frontier_reach'].astype(float)
        rows.append(dict(method=g,scope='all',measure='legacy_frontier_reach',
            numerator=int(b['frontier_target_reached'].sum()),
            denominator=int(b['frontier_goals'].sum()),
            micro=float(b['frontier_target_reached'].sum()/b['frontier_goals'].sum()),
            macro=float(v.mean()),macro_n=int(b.task.nunique()),excluded=0))
    pd.concat([base,pd.DataFrame(rows)],ignore_index=True).to_csv(path,index=False)

def nav_stats(g,i):
    p=path(g,i);ep=read(p/'episode.json');r=rows(p)
    assert ep['config_hash']==sha(cfgfile) and ep['actions_sha256']==hashlib.sha256(bytes(ep['actions'])).hexdigest()
    backend=ep['backend'] if g not in ('N3_A','N3_full','N3_raw','N3_C') else 'astar_lookahead'
    a,oldseg=analyze_run(p,i,g,backend,500)
    q=read(audit/f'{g}_{i}.json')
    if g in hist:
        assert len(oldseg)==len(q['legacy'])
        for x,y in zip(q['legacy'],oldseg):
            assert x['start_step']==y['start_step']
            x['legacy_reached']=y['target_reached']
            x['legacy_raw_reached']=y['raw_reached']
    a['legacy_frontier_reach']=a['frontier_reach_rate']
    a['backend']=g
    a['object_backend']='PointNav' if g in ['N0','N1c','N2c','N2Lc','N3_A','N3_raw','N3_full'] else g
    seq=ep['actions'];L=len(seq);pathlen=ep['path_length_m'];xy=np.asarray(ep['trajectory'])
    a.update(forward=seq.count(1),left=seq.count(2),right=seq.count(3),turns=seq.count(2)+seq.count(3),
        false_stop=int(seq[-1]==0 and not ep['success']),stop=int(seq[-1]==0),unused=500-L,
        explore_steps=ep['explore_steps'],navigate_steps=ep['navigate_steps'],early_failure=int(L<500 and not ep['success']),
        col_100=100*a['collision_count']/L,forward_col_100=100*a['collision_count']/max(1,seq.count(1)),
        no_progress_ratio=a['no_progress_steps']/L,efficiency=norm(xy[0],xy[-1])/pathlen if pathlen else None,
        angle=(seq.count(2)+seq.count(3))*sim.turn_angle,stop_status=r[-1]['nav'].get('status','none') if not seq[-1] else 'budget',
        lrl=sum(seq[k:k+3]==[2,3,2] for k in range(L-2)),rlr=sum(seq[k:k+3]==[3,2,3] for k in range(L-2)),
        alternating4=sum(seq[k:k+4] in ([2,3,2,3],[3,2,3,2]) for k in range(L-3)))
    a['actual_self_collision']=sum(x['action']==1 and x['step_displacement_m']<.10 for x in r)
    a['pointnav_resets']=sum(bool(x['nav'].get('pointnav_reset_now')) for x in r)
    a['stuck_stops']=sum(x['nav'].get('status')=='target_stuck_stop' for x in r)
    a['normal_stops']=sum(x['mode']=='navigate' and not x['action'] and raw(x) is not None and norm(x['pose'],raw(x))<pc.pointnav_stop_radius for x in r)
    a['abnormal_stops']=a['stop']-a['normal_stops']
    a['recovery_steps']=sum(x['nav'].get('status','').startswith('geometric_') or x['nav'].get('status','').startswith('escape_') for x in r)
    a['geometric_recovery']=sum(x['nav'].get('status','').startswith('geometric_') for x in r)
    a['repeated_pose']=0;a['backtracking']=0.;a['rapid_return']=0
    heads=np.array([x['heading'] for x in r])
    move=np.diff(xy,axis=0);mid=(xy[1:]+xy[:-1])*.5
    for t in range(10,L):
        nearby=np.linalg.norm(xy[:t-9]-xy[t],axis=1)<.10
        a['repeated_pose']+=int(np.any(nearby&(np.cos(heads[:t-9]-heads[t])>.97)))
        d=np.linalg.norm(move[t])
        if d>.05:
            ids=np.flatnonzero(np.linalg.norm(mid[:t-9]-mid[t],axis=1)<.30)
            if np.any(move[ids]@move[t]<-.7*np.linalg.norm(move[ids],axis=1)*d):a['backtracking']+=d
    segments=q['segments']
    for k in ['physical','approach','productive','completion','nav_failure','planner_failure','controller_failure','censored','unknown']:
        a[k]=sum(v[k] for v in segments)/len(segments) if segments else None
    good=[v for v in segments if v['completion']]
    a['segments']=len(segments);a['complete_n']=len(good)
    a['progress_m2_per_action']=sum(v['delta_known'] for v in segments)/max(1,sum(v['actions'] for v in segments))
    a['actions_per_completion']=np.mean([v['actions'] for v in good]) if good else None
    a['turns_per_completion']=np.mean([v['turns'] for v in good]) if good else None
    for x,y,z in zip(segments,segments[1:],segments[2:]):
        a['rapid_return']+=int(z['start_step']-x['end_step']<=10 and norm(x['initial_frontier'],z['initial_frontier'])<.5)
    plans=[];future=[]
    if (p/'planner.json').exists():
        log=read(p/'planner.json')
        a['nav_blacklists']=sum(y['event']=='release' and g!='N3_raw' for y in log['events'])
        a['nav_blacklist_unfreezes']=sum(y['event']=='unfreeze' for y in log['events'])
    for j,x in enumerate(r):
        z=x['nav']
        for at in z.get('attempts',[]):
            if 'plan' in at:
                v=at['plan']
                plans.append(dict(method=g,task=i,mode=x['mode'],t=j,reason=at['reason'],failure=v['failure_reason'],
                    expanded=v['expanded_nodes'],generated=v['generated_nodes'],pruned=v['pruned'],ms=v['search_time_ms'],
                    path_m=v['path_length_m'],turns=v['turn_count'],actions=len(v['actions'])))
        tail=z.get('future',[])
        for h in (1,5,10,25):
            if not tail or j+h>=len(r):continue
            supported=len(tail)>h
            branch=next((l for l in range(j+1,j+h) if r[l]['mode']!=x['mode'] or r[l]['nav'].get('plan_count')!=z.get('plan_count')),None)
            same=supported and z['sequence'][:h]==seq[j:j+h]
            w=r[j+h]
            future.append(dict(method=g,task=i,t=j,H=h,supported=supported,consistent=same,survived=same and branch is None,
                diverged=branch is not None,position=norm(w['pose'],tail[h]) if supported else None,
                heading=np.rad2deg(abs(wrap(w['heading']-tail[h][2]))) if supported else None,
                deviation=max(norm(r[j+k]['pose'],tail[k]) for k in range(1,h+1)) if supported else None))
    if g.startswith('N3'):
        a.update(nav_plans=len(plans),nav_replans=sum(v['reason'] not in ('new_goal','new_object') for v in plans),
            failures=sum(v['failure'] is not None for v in plans),expansion_cap=sum(v['failure']=='EXPANSION_LIMIT' for v in plans))
    return a,plans,future,q['legacy']
def pair(df):
    pool=[]
    for m,h in [('N1c','N1'),('N2c','N2'),('N2Lc','N2L'),('N3_A','N1c'),('N3_full','N3_A'),('N3_full','N3_raw'),('N3_C','N3_full'),*[(g,'N0') for g in fresh],('N3_full','N2c'),('N3_full','N2Lc')]:
        v=df[df.backend==m].set_index('task');b=df[df.backend==h].set_index('task')
        for k in ['success','spl','discovery_auc','path_length_m','turns','steps','collision_count','oscillation_steps','completion','physical','productive','nav_failure']:
            d=v[k]-b[k]
            for i in tasks:pool.append(dict(pair=m+' vs '+h,task=i,metric=k,delta=d[i],success_pair='%d%d'%(v.loc[i,'success'],b.loc[i,'success'])))
    z=pd.DataFrame(pool)
    z.to_csv(base/'paired_tasks.csv',index=False)
    z.groupby(['pair','metric']).delta.agg(['count','mean','median',lambda a:(a>0).sum(),lambda a:(a==0).sum(),lambda a:(a<0).sum()]).rename(columns={'<lambda_0>':'plus','<lambda_1>':'tie','<lambda_2>':'minus'}).to_csv(dest/'paired_comparison.csv')
def report(groups):
    out=[];plans=[];fut=[];oldsegs=[]
    for g in groups:
        for i in tasks:
            a,p,f,z=nav_stats(g,i);out.append(a);plans+=p;fut+=f;oldsegs+=z
    df=pd.DataFrame(out)
    oldtab=pd.DataFrame(oldsegs)
    oldtab.to_csv(base/'legacy_crosswalk.csv',index=False)
    oldtab[~oldtab.legacy_reached].groupby(['method','termination_reason']).size().unstack(fill_value=0).to_csv(dest/'legacy_misses.csv')
    for g,tab in df.groupby('backend'):
        if g in hist:
            ref=pd.read_csv(old/'episodes_fourway.csv')
            prev=ref[ref.backend_tag==g].sort_values('task')
            for k in ['success','spl','discovery_auc','frontier_reach_rate','steps','collision_count','legacy_fallback_steps']:
                assert np.allclose(tab.sort_values('task')[k],prev[k],equal_nan=True),k
    if groups==hist:return
    df.to_csv(dest/'episodes.csv',index=False)
    df.groupby('backend').mean(numeric_only=True).to_csv(dest/'metrics.csv')
    eff=df.groupby(['backend','success']).agg({'task':'size',**{k:'mean' for k in ['steps','path_length_m','turns','collision_count','no_progress_ratio','backtracking','repeated_pose','nav_replans','recovery_steps']}})
    eff.to_csv(dest/'navigation_efficiency.csv')
    pair(df);reach(pd.read_csv(dest/'frontier_segments.csv'));legacy_reach_audit(df)
    pd.DataFrame(plans).to_csv(dest/'planner_diagnostics.csv',index=False)
    f=pd.DataFrame(fut)
    f.to_csv(base/'pose_errors.csv',index=False)
    scores=[]
    for (g,h),b in f.groupby(['method','H']):
        for k,m in [('issued',b.supported),('survived',b.survived),('replanned',b.supported&b.diverged)]:
            v=b[m]
            scores.append(dict(method=g,H=h,window=k,n=len(v),eligible=len(b),consistent=v.consistent.sum(),
                survived=v.survived.sum(),mean_pos=v.position.mean(),median_pos=v.position.median(),
                p90=v.position.quantile(.9),heading_deg=v.heading.mean(),trajectory_max=v.deviation.mean()))
    pd.DataFrame(scores).to_csv(dest/'prediction_accuracy.csv',index=False)
if __name__=='__main__':
    local()
    if len(sys.argv)>1:report(hist)
    else:aggregate();report(hist+fresh)
