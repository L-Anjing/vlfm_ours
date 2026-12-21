from pathlib import Path
import numpy as np, cv2, json, sys, os, hashlib, gzip, struct,zlib
from omegaconf import OmegaConf
cv2.setNumThreads(1)
root=Path(__file__).resolve().parents[2]
old=root/'results/nav_backend';dest=root/'results/nav_backend_n3';base=root/'runtime/nav_n3'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=read(old/'manifest_n2l.json')
tasks=[r['task'] for r in manifest['tasks']]
cfgfile=root/manifest['base_config'];fixture=root/manifest['fixture']
assert sha(cfgfile)==manifest['base_config_sha256'] and sha(fixture)==manifest['fixture_sha256']
fixturedata=json.loads(gzip.decompress(fixture.read_bytes()))
cfg=OmegaConf.load(cfgfile)
sim=cfg.habitat.simulator;agent=sim.agents.main_agent;pc=cfg.habitat_baselines.rl.policy
cam=agent.sim_sensors.depth_sensor
fx=cam.width*.5/np.tan(np.deg2rad(cam.hfov/2))
hist=['N0','N1','N2','N2L'];fresh=['N3_raw','N3_A','N3_full','N3_C','N1c','N2c','N2Lc']
def path(g,i):
    return (root/'runtime/nav_backend' if g in hist else base)/'runs'/g/f'task_{i:02d}'
def data(g,i):return base/'replay'/f'{g}_{i}.bin'
def rows(p,name='telemetry'):
    f=p/(name+'.jsonl')
    return [json.loads(x) for x in f.open()] if f.exists() else []
def setup(i,limit=500):
    import vlfm.run,habitat
    from habitat.config.default import patch_config
    c=OmegaConf.load(cfgfile)
    c.habitat.dataset.data_path=str(fixture)
    c.habitat.dataset.split='val'
    c.habitat.environment.max_episode_steps=limit
    c.habitat_baselines.eval.video_option=[]
    c.habitat.simulator.agents.main_agent.sim_sensors.pop('semantic_sensor',None)
    c=patch_config(c)
    env=habitat.Env(c);env.seed(100)
    f=fixturedata['episodes'][i]
    env.current_episode=next(e for e in env.episodes if e.episode_id==f['episode_id'] and Path(e.scene_id).name==Path(f['scene_id']).name)
    return c,env
def newmap():
    from vlfm.mapping.obstacle_map import ObstacleMap
    return ObstacleMap(pc.min_obstacle_height,pc.max_obstacle_height,pc.agent_radius,pc.obstacle_map_area_threshold,pc.hole_area_thresh)
def pose(o):
    return np.array([o['gps'][0],-o['gps'][1],o['compass'][0]],float)
def observe(m,o):
    from depth_camera_filtering import filter_depth
    from vlfm.utils.geometry_utils import xyz_yaw_to_tf_matrix
    x,y,h=pose(o)
    m.update_map(filter_depth(o['depth'].squeeze().copy(),blur_type=None),
        xyz_yaw_to_tf_matrix(np.array([x,y,cam.position[1]]),h),cam.min_depth,cam.max_depth,fx,fx,np.deg2rad(cam.hfov))
def footprint(raw,p):
    # Independent actual depth endpoints, plus first-return horizontal free rays.
    x,y,h=p;c,s=np.cos(h),np.sin(h)
    z=raw.squeeze()[2::5,2::5]
    d=z*(cam.max_depth-cam.min_depth)+cam.min_depth
    j=(cam.width/2-np.arange(2,cam.width,5))/fx
    height=cam.position[1]+d*((cam.height/2-np.arange(2,cam.height,5))/fx)[:,None]
    hit=(z>0)&(z<1)&(height>=.05)&(height<1.8)
    def xy(a):
        return np.rint(np.stack([500-20*(y+a*(s+c*j)),500+20*(x+a*(c-s*j))],-1)).astype('i')
    pts=xy(d)[hit];u,v=pts.T
    mask=(u>=0)&(u<1000)&(v>=0)&(v<1000)
    surf=np.unique(v[mask]*1000+u[mask])
    band=slice(43,53)
    end=xy(np.min(np.where(hit[band],d[band],np.inf),0).clip(0,5))
    ok=hit[band].sum(0)>=5
    free=np.zeros((1000,1000),'B')
    a=(round(500-20*y),round(500+20*x))
    for q in end[ok]:cv2.line(free,a,tuple(q),1,1)
    return np.flatnonzero(free).astype('i'),surf
def record(f,m,o,t):
    area,surf=footprint(o['depth'],pose(o))
    bits=np.packbits(np.stack([m.explored_area,m._map,m._navigable_map.astype(bool)]))
    rgb=cv2.imencode('.jpg',o['rgb'][:,:,:3][:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,88])[1].tobytes()
    b=zlib.compress(bits.tobytes()+area.tobytes()+surf.tobytes(),1)
    f.write(struct.pack('<IIII',t,len(rgb),len(b),len(area))+rgb+b)
def frames(g,i,rgb=False):
    with data(g,i).open('rb') as f:
        t=0
        while True:
            b=f.read(16)
            if not b:break
            k,l,n,u=struct.unpack('<IIII',b);assert k==t;t+=1
            im=f.read(l)
            b=zlib.decompress(f.read(n))
            maps=np.unpackbits(np.frombuffer(b,'B',375000)).reshape(3,1000,1000).view(bool)
            ids=np.frombuffer(b,'i',offset=375000)
            yield maps,ids[:u],ids[u:],cv2.imdecode(np.frombuffer(im,'B'),1) if rgb else None
