"""Replay V2.1 actual counterfactual prefixes. Never query suffix observations until predictions are sealed."""
from clip import *
def process(i):
    folder=base/'capture'/str(i)
    poses=np.load(folder/'p.npy');laser=np.load(folder/'laser.npz')
    depth=np.load(folder/'d.npy',mmap_mode='r')
    ref=Grid();cam=Plane();lc=[Plane() for _ in range(4)]
    samples=[];scores=[]
    branches=[(j,s) for j,s in enumerate(BR) if s['task']==i]
    assert len(set(s['step'] for j,s in branches))==1
    step=branches[0][1]['step']
    for t,p in enumerate(poses[:step+1]):
        origin=p.copy();origin[2,3]=0
        cam.camera(depth[t],origin,t)
        for k,plane in enumerate(lc):
            o,x,h=crop(t,laser['arr_'+str(t)],p,k)
            o[2]-=p[2,3];x[:,2]-=p[2,3];plane.add(o,x,h,t)
    frozen=[[candidate(cam,l,None,np.array(s['point']),p[:2,3]) for j,s in branches] for l in lc]
    truth=[]
    for j,s in branches:
        with np.load(folder/f'branch{j}.npz') as b:
            u=np.unique(np.concatenate([ref.observe(d,q,k)[0].bev for k,(q,d) in enumerate(zip(b['p'],b['d']))]))
            truth.append(CELL*(cam.state[u]==0).sum())
    for k,col in enumerate(frozen):
        vals=[v['gain'] for v in col]
        ids=[a for a,v in enumerate(vals) if v is not None]
        real=np.array(truth)
        dist=np.array([np.linalg.norm(np.array(s['point'])-p[:2,3]) for j,s in branches])
        chosen=min(ids,key=lambda a:(-vals[a],dist[a])) if ids else int(dist.argmin())
        scores.append(dict(method='L'+str(k),task=i,t=step,branches=len(col),valid=len(ids),
            complete=len(ids)==len(col),all_tie=np.ptp(real)==0,top=real[chosen]==real.max(),regret=real.max()-real[chosen]))
        for a,(j,s) in enumerate(branches):
            samples.append(dict(method='L'+str(k),task=i,step=step,j=j,actual=real[a],local=col[a]['local'],pred=vals[a],chosen=a==chosen))
    return samples,scores
if __name__=='__main__':
    samples=[];scores=[]
    for i in sorted(set(s['task'] for s in BR)):
        a,b=process(i);samples.extend(a);scores.extend(b)
    pd.DataFrame(samples).to_csv(base/'branches_clipped.csv',index=False)
    q=pd.DataFrame(scores)
    q.to_csv(base/'branch_rank.csv',index=False)
    print(q.groupby('method')[['valid','complete','top','regret']].mean())
    f=dest/'lidar_ablation.csv'
    data=pd.read_csv(f)
    for metric in ('top','complete','regret'):
        data['frontier_'+metric]=data.method.map(q.groupby('method')[metric].mean()).where(data.split=='main')
    data.to_csv(f,index=False)
