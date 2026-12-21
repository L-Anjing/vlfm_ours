"""Isolated GL timing and optical consistency. No service calls."""
from capture import *
import resource
def memory():
    text=subprocess.check_output(['nvidia-smi'],text=True)
    import re
    lines=[s for s in text.splitlines() if re.search(r'\b'+str(os.getpid())+r'\b',s)]
    return sum(int(re.search(r'(\d+)MiB',s).group(1)) for s in lines) or None
def measure(i,on):
    r=Rig(on,False)
    common,tr,acts=traj(i)
    ss=states(r,i,common,acts)
    durations=[];hashes=[];rotation=[];forward=[];gpu=[]
    for j,st in enumerate(ss[:125]):
        ts=time.perf_counter()
        o=r.obs(st)
        elapsed=1000*(time.perf_counter()-ts)
        if j>=5:durations.append(elapsed)
        if j in [4,60,120]:gpu.append(memory())
        hashes.append(hashlib.sha256(o['depth'].tobytes()+o['rgb'].tobytes()).hexdigest())
        if on:
            p=pose(F['episodes'][i],st)
            cloud=S.points(S.measure(faces(o),j),j,'episodic',p)
            if j:
                error=cKDTree(prev).query(cloud[::5])[0]
                (rotation if acts[j-1] in (2,3) else forward).extend(error)
            prev=cloud
    r.close()
    return dict(ms=durations,hashes=hashes,gpu=gpu,rotation=rotation,forward=forward,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
if __name__=='__main__':
    i=int(sys.argv[1]);on=bool(int(sys.argv[2]))
    data=measure(i,on)
    np.savez_compressed(TMP/f'profile{i}_{int(on)}.npz',**data)
    print(i,on,data['gpu'],data['rss'],np.percentile(data['ms'],[50,95]),flush=True)
