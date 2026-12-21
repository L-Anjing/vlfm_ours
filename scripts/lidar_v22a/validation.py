from summary import *

def context():
    # Outcome-side layout diagnostics; never used to choose a forecast.
    tags=[];conf=[];profiles=[]
    for i in sorted(tasks()):
        path=TMP/str(i)
        p=np.load(path/'p.npy')
        frames=np.load(path/'laser.npz')
        e=np.load(path/'ev.npz')
        history=np.zeros(8000000,'f')
        delta=[];L=[]
        for t in range(len(p)):
            ids,val=e[str(t)]
            val=val.view('f')
            assert np.all(val>=history[ids]-1e-6)
            delta.append(float(np.sum(val-history[ids]))*.0025)
            history[ids]=val
            r=frames['arr_'+str(t)]
            dirs=S.pattern(t)[3]
            # Four horizontal sectors around the agent, no invented rays for invalid beams.
            ok=(np.abs(dirs[:,2])<.06)&np.isfinite(r)
            sides=np.array([np.median(r[ok&(dirs@(v*sign)>.985)]) if np.any(ok&(dirs@(v*sign)>.985)) else np.nan
                 for v in np.eye(3)[:2] for sign in [1,-1]])
            L.append(sides)
        for t,(f,b,l,r) in enumerate(L):
            tags.append(dict(task=i,t=t,front=f,back=b,left=l,right=r,corridor=(l+r<3 and f+b>5),
                corner=(min(l,r)<1.4 and f<1.5),open_plan=(min(f,b,l,r)>1.8),increment=delta[t]))
        for kind in ['off','shadow']:
            if (path/kind/'comparison.json').exists():
                record=read(path/kind/'comparison.json')
                tab=path/kind/'depth.tsv'
                if tab.exists():
                    d=pd.read_csv(tab,sep=' ',header=None)
                    record.update(depth_mismatches=int(d[2].sum()),max_abs=d[4].max(),mean_abs=d[3].mean())
                    if kind=='shadow':
                        record['depth_hash_equal']=tab.read_bytes()==(path/'off/depth.tsv').read_bytes()
                conf.append(dict(task=i,run=kind,**record))
    csvout(pd.DataFrame(tags),'context',TMP)
    csvout(pd.DataFrame(conf),'shadow',TMP)
    for i in [0,15]:
        a,b=[np.load(TMP/f'profile{i}_{k}.npz') for k in [0,1]]
        assert np.array_equal(a['hashes'],b['hashes'])
        for j,v in enumerate([a,b]):
            profiles.append(dict(task=i,enabled=j,frames=len(v['hashes']),cpu_MB=float(v['rss']),gpu_MiB=int(max(v['gpu'])),
                render_p50=np.median(v['ms']),render_p95=np.percentile(v['ms'],95),
                rotate_NN_median=np.median(v['rotation']) if j else np.nan,forward_NN_median=np.median(v['forward']) if j else np.nan))
    csvout(pd.DataFrame(profiles),'resources',TMP)
def supplemental():
    tag=pd.read_csv(TMP/'context.csv');q=table('queries')
    result=[]
    for sp,b in q.groupby('split'):
        z=b.copy()
        z['target']=z.t+z.H
        z=z.merge(tag.rename(columns={'t':'target'}),on=['task','target'])
        for i,a in tag.groupby('task'):
            ix=z.task==i
            if ix.any():
                acc=np.cumsum(a.increment).to_numpy()
                z.loc[ix,'true_ev']=acc[z.loc[ix,'target']]-acc[z.loc[ix,'t']]
        for (m,h),b in z.groupby(['method','H']):
            for key in ['corridor','corner','open_plan','all']:
                d=b[b[key]] if key!='all' else b
                x=d[d['mode']=='end'];y=d[d['mode']=='path']
                if len(x)<2:continue
                result.append(dict(split=sp,method=m,h=h,layout=key,n=len(x),iou=x.vis_iou.mean(),new_iou=x.new_iou.mean(),
                    unknown=x.unknown.mean(),mae=(x.actual-x.area).abs().mean(),rho=rho(x.area,x.actual),
                    actual_path_delta_vs_area=rho(y.area,y.true_ev),actual_path_delta_vs_surface=rho(y.surface,y.true_ev),
                    actual_path_delta_vs_egain=rho(y.evidence.fillna(0),y.true_ev) if m not in 'AB' else np.nan))
    csvout(pd.DataFrame(result),'supplement',TMP)
    # Compare actual winners with matched task, distribution of prediction ties held fixed.
    ranks=pd.read_csv(TMP/'rank_states.csv',na_values='UNKNOWN')
    ranks=ranks[(ranks.group=='action')&(ranks.score=='area')&~ranks.flat]
    comparisons=[]
    for sp,b in ranks.groupby('split'):
        for k in ['top','regret']:
            a=b.groupby(['scene','method'])[k].mean().unstack()
            for m,n in [('B','A'),('D','C'),('E','C'),('E','B')]:
                v=a[m]-a[n];lo,hi=interval(v)
                comparisons.append(dict(split=sp,metric=k,contrast=m+'-'+n,delta=v.mean(),lo=lo,hi=hi))
    csvout(pd.DataFrame(comparisons),'ranking_pairs',TMP)
def speed():
    # Same candidate set for each method, timed separately, no renderer or state restoration in timing.
    times=[]
    for i in sorted(set(v['task'] for v in BR)):
        rec=next(v for v in BR if v['task']==i)
        t=rec['step']
        points=traj(i)[1][t]['decision']['selection']['candidate_xy']
        path=TMP/str(i);laser=np.load(path/'laser.npz')
        poses=np.load(path/'p.npy');d=np.load(path/'d.npy',mmap_mode='r')
        cg,lg=Grid(),Grid();c=First();ev=np.zeros(8000000,'f')
        e=np.load(path/'ev.npz')
        for j,p in enumerate(poses[:t+1]):
            lg.update(*S.rays(laser['arr_'+str(j)],j,p),j,p[2,3])
            a,_=cg.observe(d[j],p,j);c.update(a.bev,a.hit,j)
            ids,values=e[str(j)];ev[ids]=values.view('f')
        for m in METHODS:
            tm=clock()
            for pt in points:
                ps=approach(p,pt)
                views=[forecast(cg,lg,b,m) for b in ps]
                v=combine(views,ps,ev,p[2,3],2 if m in 'AB' else 3)
                v.new(c)
            times.append(dict(task=i,method=m,count=len(points),ms=clock()-tm))
    csvout(pd.DataFrame(times),'batch_ms',TMP)
if __name__=='__main__':
    for k in sys.argv[1:]:globals()[k]()
