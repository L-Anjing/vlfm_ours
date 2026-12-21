"""Resident CPU map footprint on historical M0 ray packets; excludes GPU renderer and shared clients."""
from history import *
from vlfm.lidar_b.lookahead import Plane
def rss():
    return int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0])/1024
ds=base/'capture'
qa=np.concatenate([np.load(ds/str(i)/'qa.npz')['time'] for i in tasks()])
p=ds/'0'
poses=np.load(p/'p.npy')
laser=np.load(p/'laser.npz')
ranges=[laser[f'arr_{j}'] for j in range(len(poses))]
depth=np.load(p/'d.npy')
s=rss()
cam=Plane();lidar=Plane()
after=rss()
for t,b in enumerate(poses):
    b[2,3]=0.
    cam.camera(depth[t],b,t)
    lidar.add(*S.rays(ranges[t],t,b),t)
res=dict(rss_base=s,rss_empty=after,rss_final=rss(),m0_task=0,measure_ms=np.percentile(qa[:,1],[50,95]).tolist(),samples=len(qa))
print(res)
(base/'overhead.json').write_text(json.dumps(res))
