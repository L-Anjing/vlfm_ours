from analyze import *

def load(k):
    return pd.read_csv((ART if k in ['diagnosis','action_budget'] else OUT)/(k+'.csv'),na_values='UNKNOWN')
def per_group(df):return df.groupby(['split','method'])
def ablate():
    a=load('ablation_tasks')
    res=[];paired=[]
    for (sp,g),b in per_group(a):
        ref=a[(a.split==sp)&(a.method=='M0')].set_index('task')
        b=b.set_index('task').sort_index()
        assert set(b.index)==set(ref.index)
        d=b.unique-ref.unique
        lo,hi=boot(b.scene,d)
        res.append(dict(split=sp,group=g,N=len(b),scenes=b.scene.nunique(),unique=b.unique.mean(),macro=b.recall.mean(),
              micro=b.unique.sum()/b.n.sum(),auc=b.auc.mean(),median=b.unique.median(),mean_delta=d.mean(),median_delta=d.median(),
              win=(d>0).sum(),tie=(d==0).sum(),loss=(d<0).sum(),scene_ci_low=lo,scene_ci_high=hi,
              reports=b.reports.sum(),unknown=b.unknown.sum(),false=b.false.sum(),
              **{k:b[k].mean() for k in b if k.startswith(('at','got'))}))
        for i,r in b.iterrows():paired.append(dict(task=i,group=g,split=sp,scene=r.scene,delta=d.loc[i],delta_auc=r.auc-ref.loc[i,'auc']))
    save(pd.DataFrame(res),'ablation');save(pd.DataFrame(paired),'paired',True)

def funnel():
    df=load('diagnosis')
    out=[];funnel=[]
    for (sp,g),a in per_group(df):
        out.append(dict(split=sp,method=g,n=len(a),**a.cause.value_counts().to_dict(),**{'observed_'+x:y for x,y in a.observed_cause.value_counts().items()}))
        alive=np.ones(len(a),bool)
        for k in ['id','visible','meaningful','opportunity','detected','geometry','associated','confirmed','reported']:
            x=a[k].notna().to_numpy()
            prev=alive.sum()
            if k=='detected':alive&=a.ever_opportunity_hit.to_numpy()
            alive&=x
            funnel.append(dict(split=sp,method=g,stage=k,all=x.sum(),fraction=x.mean(),nested=alive.sum(),
                lost=prev-alive.sum(),conversion=alive.sum()/prev if prev else None,off_path=x.sum()-alive.sum()))
    save(pd.DataFrame(out).fillna(0),'failure_breakdown')
    save(pd.DataFrame(funnel),'funnel')

def quality():
    a=load('observations')
    a['phys']=a.scene+'_'+a.k.astype(str)
    bins=dict(q=np.linspace(0,1,11),distance=[0,1,2,3,4,5,1e4],angle=[0,10,20,30,40,90],pix=[25,100,400,1600,6400,307201])
    result=[];scores=[]
    for (sp,g),b in per_group(a):
        for mode,c in [('frame',b),('view',b.sort_values('t').drop_duplicates(['task','k','group']))]:
            d=c.copy()
            d['near']=-d.distance
            d['axis']=np.clip((4.75-d.distance)/4.25,0,1)*np.cos(np.deg2rad(d.angle))**2
            for k in ['near','axis','q','pix','qmax','positive']:
                scores.append(dict(split=sp,method=g,mode=mode,term=k,auc=auc(d.det,d[k]),N=len(d)))
            for k,edges in bins.items():
                for l,u in zip(edges,edges[1:]):
                    r=d[(d[k]>=l)&(d[k]<u)]
                    lo,hi=boot(r.scene,r.det.astype(float))
                    result.append(dict(split=sp,method=g,mode=mode,term=k,lower=l,upper=u,n=len(r),physical=r.phys.nunique(),
                        scenes=r.scene.nunique(),hits=r.det.sum(),rate=r.det.mean(),scene_low=lo,scene_high=hi))
    save(pd.DataFrame(result),'evidence_analysis')
    save(pd.DataFrame(scores),'auc_q',True)
def semantic():
    a=load('segments')
    results=[];strata=[]
    for (sp,g,w),d in a.groupby(['split','method','window']):
        for mode,b in [('all',d),('complete',d[d.complete]),('aligned',d[d.aligned&d.complete])]:
            if not len(b):continue
            v=b.V
            rank=b.groupby('task').V.rank(pct=True)
            x=dict(split=sp,method=g,window=w,subset=mode,n=len(b),N_scenes=b.scene.nunique(),distinct_rank=b['rank'].nunique(),
                not_first=(b['rank']!=1).sum())
            for y in ['reports','visible','detected','geometry','cost']:
                x['rho_'+y]=spearman(v,b[y])
                x['within_'+y]=spearman(rank,b[y])
            x['rho_E_report']=spearman(b.E.fillna(-1),b.reports) if b.E.notna().all() else spearman(b.dropna(subset=['E']).E,b.dropna(subset=['E']).reports)
            x['rho_relative']=spearman(b.rank_fraction,b.reports)
            for j in range(3):
                sub=b[(rank>j/3)&(rank<=(j+1)/3)]
                x['p'+str(j)]=(sub.reports>0).mean()
            results.append(x)
            if mode=='all':
                for unit in ['task','scene']:
                    for name,vv in b.groupby(unit):
                        strata.append(dict(split=sp,method=g,window=w,unit=unit,key=name,n=len(vv),
                            rho_V=spearman(vv.V,vv.reports),p_report=(vv.reports>0).mean(),rank_gt1=(vv['rank']>1).sum()))
    save(pd.DataFrame(results),'semantic_analysis');save(pd.DataFrame(strata),'strata',True)

def voxel_stats():
    units=[];bands=[]
    for g,i,d,e in multi():
        if g!='M0':continue
        f=OUT/'gt'/f'surface_{i}.npz'
        if not f.exists():continue
        data=np.load(f)['x']
        for t in np.unique(data[:,0]):
            _,ids,k,tgt,count,bb,mx,acc,last,revisit,opp,det,rep=data[data[:,0]==t].T
            wt=np.where(tgt,1.,20.)
            for b in range(5):
                keep=(np.minimum(4,np.floor(acc*5))==b)
                future=keep&(revisit>0)&(rep>=t)&(rep<9999)
                bands.append(dict(split=M[i]['split'],task=i,t=t,band=b,area=wt[keep].sum()*.0025,
                    gt_remaining=(tgt[keep]*(rep[keep]>=t)).sum()*.0025,
                    revisit=(wt[keep]*revisit[keep]).sum()*.0025,future=future.sum()*.0025))
            # Smooth inverse-frequency design by using identical systematic sample for AUROC.
            same=ids%20==0
            for name,y,eligible in [
                ('opportunity',(opp<t)&(tgt>0),tgt>0),
                ('remaining',(rep>=t)&(tgt>0),same),
                ('new_detection',(det<9999)&(tgt>0),same&(revisit>0)&(det>=t)),
                ('new_report',(rep<9999)&(tgt>0),same&(revisit>0)&(rep>=t))]:
                if not y[eligible].any() or y[eligible].all():continue
                scores={}
                for metric,x in [('geometric',np.ones(len(bb))),('count',count),('binary',bb),('max',mx),('acc',acc),('distance_angle',last)]:
                    scores[metric]=auc(y[eligible],x[eligible]*(1 if name=='opportunity' else -1))
                units.append(dict(split=M[i]['split'],scene=M[i]['scene_name'],task=i,t=t,label=name,
                    n=eligible.sum(),positive=y[eligible].sum(),**scores))
    save(pd.DataFrame(units),'voxel_auc',True);save(pd.DataFrame(bands),'voxel_density',True)
if __name__=='__main__':
    funnel();quality();semantic();voxel_stats();ablate()
