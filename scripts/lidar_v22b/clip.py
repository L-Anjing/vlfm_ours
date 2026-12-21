"""Matched M0 ray-source experiment. No output used by the policy."""
from history import *
from vlfm.lidar_b.lookahead import *
from vlfm.lidar.prediction import action_poses
from vlfm.lidar.geometry import Grid
from summary import rank as ranking, rho
from concurrent.futures import ProcessPoolExecutor

def crop(t,r,p,k):
    dirs=S.pattern(t)[3]
    az=np.abs(np.arctan2(dirs[:,1],dirs[:,0]))
    keep=np.isfinite(r)
    if k%2==0:keep&=az<=np.deg2rad(39.5)
    if k<2:
        # Axial depth w.r.t. closest horizontal optical axis (0,90,180,270).
        # Inside the forward FOV this is exactly the original forward component.
        axial=r*np.max(np.abs(dirs[:,:2]),axis=1)
        keep&=(axial>.5)&(axial<5.)
    return S.rays(np.where(keep,r,np.nan),t,p)

def run(i):
    folder=base/'capture'/str(i)
    poses=np.load(folder/'p.npy')
    laser=np.load(folder/'laser.npz')
    depth=np.load(folder/'d.npy',mmap_mode='r')
    acts=np.load(folder/'actions.npz')
    _,trace,_=traj(i)
    ref=Grid();cam=Plane()
    truth=[ref.observe(d,p,t)[0] for t,(p,d) in enumerate(zip(poses,depth))]
    methods=[Grid() for _ in range(4)]
    first=[{} for _ in methods]
    lc=[Plane() for _ in methods]
    # Native 3D updates use the same cropped ray packets as the planar counts.
    seen=set()
    results=[];pairs=[];orders=[];leads=[[] for _ in methods]
    for t,p in enumerate(poses):
        r=laser['arr_'+str(t)]
        origin=p.copy();origin[2,3]=0
        cam.camera(depth[t],origin,t)
        fresh=set(truth[t].surf)-seen;seen.update(fresh)
        query=(t%25==0 or t in [1,5,12,15])
        if query:
            real=[ref.observe(acts[f'd{t}_{a}'],acts[f'p{t}_{a}'],t)[0].bev for a in range(3)]
            actual=np.array([np.sum(cam.state[v]==0)*CELL for v in real])
        decision=trace[t].get('decision',{})
        for k,(plane,grid) in enumerate(zip(lc,methods)):
            o,x,h=crop(t,r,p,k)
            _,_,hits=grid.update(o,x,h,t,p[2,3])
            o[2]-=p[2,3];x[:,2]-=p[2,3];plane.add(o,x,h,t)
            for z in np.unique(hits[hits>=0]):first[k].setdefault(z,t)
            leads[k].extend(t-first[k][z] if z in first[k] else -1 for z in fresh)
            meta=dict(task=i,split=M[i]['split'],scene=M[i]['scene_name'],method='L'+str(k))
            if query:
                pred=np.array([np.sum(cam.state[plane.cast(q,2).bev]==0)*CELL for q in action_poses(origin)])
                info=ranking(pred,actual)
                for horizon in [1,5,10,25,50]:
                    if t+horizon>=len(poses):continue
                    view=plane.cast(poses[t+horizon],2)
                    surface=set(truth[t+horizon].surf)-seen
                    pairs.append(dict(**meta,t=t,H=horizon,pred=np.sum(cam.state[view.bev]==0)*CELL,
                        true=np.sum(cam.state[truth[t+horizon].bev]==0)*CELL,prior=sum(z in first[k] for z in surface),
                        n=len(surface),support=view.support,**info))
            if decision and not decision['chosen']['hold_used']:
                pts=np.asarray(decision['selection']['candidate_xy']);vals=decision['selection']['candidate_value']
                fs=[dict(candidate(cam,plane,None,pt,p[:2,3]),xy=pt) for pt in pts]
                dist=np.linalg.norm(pts-p[:2,3],axis=1)
                z={g:rank(g,vals,fs,dist)['choice'] for g in 'CDEI'}
                orders.append(dict(**meta,t=t,n=len(pts),valid=sum(a['valid'] for a in fs),
                    local=sum(a['local'] or 0 for a in fs),nlocal=sum(a['local'] is not None for a in fs),
                    ray=sum(a['gain'] or 0 for a in fs),**z))
    for k,m in enumerate(lc):
        x=np.asarray(leads[k]);early=x>0
        results.append(dict(task=i,split=M[i]['split'],scene=M[i]['scene_name'],method='L'+str(k),camera=(cam.state!=0).sum()*CELL,
            extra=((m.state!=0)&(cam.state==0)).sum()*CELL,free_only=((m.state==1)&(cam.state==0)).sum()*CELL,
            early=early.sum(),n=len(x),lead_sum=x[early].sum()))
    for key,data in [('clip',results),('clip_pred',pairs),('clip_rank',orders)]:
        pd.DataFrame(data).to_csv(base/f'{key}_{i}.csv',index=False)
    print('CLIP',i,flush=True)
def summary():
    def load(k):return pd.concat([pd.read_csv(base/f'{k}_{i}.csv') for i in tasks()])
    p=load('clip_pred');r=load('clip_rank');res=[]
    for (sp,m),b in load('clip').groupby(['split','method']):
        v=r[(r.split==sp)&(r.method==m)]
        a=p[(p.split==sp)&(p.method==m)]
        for h,q in a.groupby('H'):
            x=q[~q.flat]
            res.append(dict(split=sp,method=m,H=h,episodes=len(b),extra=b.extra.mean(),free_only=b.free_only.mean(),
                lead=b.early.sum()/b.n.sum(),mean_steps=b.lead_sum.sum()/b.early.sum(),lookahead=q.prior.sum()/q.n.sum(),
                rho=rho(q.pred,q.true),mae=(q.pred-q.true).abs().mean(),predicted=q.pred.mean(),actual=q.true.mean(),
                support=q.support.mean(),action_top=x.top.mean(),action_n=len(x),reselect=len(v),competitive=(v.n>1).sum(),
                local=v.local.sum()/max(v.nlocal.sum(),1),ray=v.ray.sum()/max(v.valid.sum(),1),candidate_valid=v.valid.sum()/v.n.sum(),
                **{'change_'+g:(v[g]!=0).sum() for g in 'CDEI'}))
    pd.DataFrame(res).to_csv(dest/'lidar_ablation.csv',index=False)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,sorted(tasks())))
    summary()
