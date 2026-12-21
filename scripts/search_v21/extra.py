"""Pair by start and cluster by scene. All additional associations are retrospective."""
from stats import *
def effects():
    summary=[];windows=[];events=[]
    diag=load('diagnosis')
    for g,i,d,e in multi():
        tr=rows(d,'search_v2',e);fs=gt(g,i)['frames'];n=len(fs)
        for f,v in zip(fs,read(OUT/"gt"/f"physical_{g}_{i}.json")["collisions"]):f["collision"]=v
        sub=diag[(diag.task==i)&(diag.method==g)]
        rec=rows(OUT/d.parent.name/d.name.replace('M0','Replay'),'search_v2',e) if g=='M0' else None
        meta=dict(task=i,split=M[i]['split'],scene=M[i]['scene_name'],method=g)
        sw=[];best=defaultdict(float)
        for t,(r,f) in enumerate(zip(tr,fs)):
            a=r.get('decision');c=a['chosen'] if a else {}
            if c.get('switched'):sw.append(t)
            if t:
                prev=tr[t-1];delta=r['distance_m']-prev['distance_m']
                chasing=None
                if prev.get('decision'):
                    pt=np.array(prev['decision']['chosen']['xy'])
                    chasing=np.linalg.norm(np.array(prev['pose'][:2])-pt)-np.linalg.norm(np.array(r['pose'][:2])-pt)
                moved=delta>=.01
                improved=any(x['k'] in best and x['pix']>best[x['k']] for x in f['items'] if x['pix']>=25)
                new=r['new_explored_area_m2']>0 or f['new']>0
                transit=not new and moved and chasing is not None and chasing>.01
                stalled=not new and not moved and prev['action']==1
                events.append(dict(**meta,t=t-1,mode=prev['mode'],action=prev['action'],turn=prev['action'] in [2,3],
                    collision=fs[t-1]['collision'],motion=delta,geometry=r['new_explored_area_m2'],new_surface=f['new'],
                    new_visible=(sub.visible==t).sum(),new_hit=(sub.detected==t).sum(),new_report=(sub.reported==t).sum(),
                    better_area=improved,repeat_only=f['new']==0,switch_burst=sum(t-10<=j<t for j in sw)>=3,
                    transit_proxy=transit,no_translation_no_gain=stalled,uncertain=not(new or transit or stalled)))
            for x in f['items']:best[x['k']]=max(best[x['k']],x['pix'])
            if not rec or not a:continue
            ci=c['index_base'];q=rec[t]['decision']['diagnostic']
            assert c['xy']==rec[t]['decision']['chosen']['xy']
            for w in [10,25,50,100]:
                end=min(n-1,t+w)
                def gain(k):return ((sub[k]>t)&(sub[k]<=end)).sum()
                windows.append(dict(**meta,t=t,track=c['track_id'],window=w,V=c['value'],C=q['conf'][ci],support=q['support'][ci],
                    cosine=q['cosine'],rank=ci+1,held=c['hold_used'],switched=c['switched'],dist=q['distance'][ci],
                    boundary=q['unknown_cells'][ci],E=f['local'][ci],new_visible=gain('visible'),new_det=gain('detected'),
                    new_report=gain('reported'),cost=tr[end]['distance_m']-r['distance_m'],complete=end==t+w,
                    collisions=sum(v['collision'] for v in fs[t:end]),geometry=sum(v['new_explored_area_m2'] for v in tr[t+1:end+1])))
    save(pd.DataFrame(events),'action_effects',True)
    a=pd.DataFrame(windows);save(a,'decision_windows',True)
    b=a.sort_values('t').drop_duplicates(['task','track','window'])
    for (sp,w),part in b.groupby(['split','window']):
        for k in ['V','C','cosine','rank','dist','boundary','E','support']:
            z=part.dropna(subset=[k])
            summary.append(dict(split=sp,window=w,k=k,n=len(z),**{y:spearman(z[k],z[y]) for y in ['new_visible','new_det','new_report','cost','geometry']}))
    save(pd.DataFrame(summary),'predictors',True)
def group_results():
    masks=load('mask_frames');extra=[]
    for (sp,m),a in masks.groupby(['split','mask']):
        for label,b in [('all',a),('no_other_visible',a[~a.other_visible])]:
            l,h=boot(b.scene,b.adjusted)
            extra.append(dict(split=sp,mask=m,subset=label,n=len(b),scenes=b.scene.nunique(),delta=b.delta.mean(),
                adjusted=b.adjusted.mean(),scene_balanced=b.groupby('scene').adjusted.mean().mean(),low=l,high=h,
                area_corr=spearman(b.pixels,b.original),count_corr=spearman(b.n,b.original),
                top_change=b.rank_change.sum(),control_change=b.control_change.sum()))
    save(pd.DataFrame(extra),'mask_summary',True)
    obs=load('observations').query('method=="M0"')
    dedup=obs.sort_values('t').drop_duplicates(['task','k','group']).copy()
    dedup['d_bin']=np.floor(dedup.distance)
    dedup['theta']=np.floor(dedup.angle/10)
    dedup['size_bin']=np.floor(np.log2(dedup.pix)/2)
    stats=[]
    for sp,a in dedup.groupby('split'):
        for axes in [[],['d_bin'],['d_bin','theta'],['d_bin','theta','size_bin']]:
            res=[]
            for name,b in a.groupby(['scene']+axes):
                if b.det.nunique()<2:continue
                res.append(dict(scene=b.scene.iloc[0],n=len(b),pairs=b.det.sum()*(~b.det).sum(),auc=auc(b.det,b.q)))
            r=pd.DataFrame(res)
            stats.append(dict(split=sp,controls='scene '+' '.join(axes),n=r.n.sum(),pairs=r.pairs.sum(),auc=np.average(r.auc,weights=r.pairs)))
    save(pd.DataFrame(stats),'quality_matched',True)
    result=[]
    for (sp,label),a in load('voxel_auc').groupby(['split','label']):
        for k in ['count','binary','max','distance_angle']:
            d=a.acc-a[k];lo,hi=boot(a.scene,d)
            result.append(dict(split=sp,label=label,reference=k,n=len(d),scenes=a.scene.nunique(),delta=d.mean(),
                scene_balanced=d.groupby(a.scene).mean().mean(),low=lo,high=hi))
    save(pd.DataFrame(result),'voxel_intervals',True)
    x=load('diagnosis').merge(load('proximity'),on=['task','method','id'],validate='1:1')
    x['navdist']=pd.cut(x.minimum,[-1,1,3,5,np.inf]).astype(str)
    counts=x.groupby(['split','method','cause','navdist']).size().rename('pairs').reset_index()
    save(counts,'distance_bands',True)
    for sp,a in x.query('method=="M0"').groupby('split'):
        print(sp,'unseen',a[a.cause=='A'].navdist.value_counts().to_dict())
        print('union opportunity|reported', (a.opportunity.notna()|a.reported.notna()).sum(),'union opportunity|detected',(a.opportunity.notna()|a.detected.notna()).sum())
        print('first det geometry', (a.detected==a.geometry).sum())
def paired():
    data=load('ablation_tasks')
    output=[]
    for sp,z in data.groupby('split'):
        for a,b in [('M0',g) for g in ['Nearest','Geometry','Random17','Random43','MH','M4']]+[('SemFixed','NearFixed'),('M4','M5')]:
            x=z[z.method==a].set_index('task');y=z[z.method==b].set_index('task')
            assert set(x.index)==set(y.index) and len(x)
            for k in ['unique','auc','recall','got1','got2','got3','got4','at100','at200']:
                d=x[k]-y[k];l,h=boot(x.scene,d)
                output.append(dict(split=sp,group=a,vs=b,metric=k,n=len(d),delta=d.mean(),median=d.median(),
                    wins=(d>0).sum(),ties=(d==0).sum(),losses=(d<0).sum(),low=l,high=h))
    save(pd.DataFrame(output),'paired_contrasts',True)
if __name__=='__main__':
    if 'paired' in sys.argv:paired()
    else:group_results();effects()
