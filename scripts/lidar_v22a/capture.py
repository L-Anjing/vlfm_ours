"""Independent Habitat replay. GT keys are consumed only by the evaluator."""
from audit import *
import habitat_sim as hs
import time,base64,quaternion,yaml,cv2
from vlfm.lidar.sensor import *
from native import prefix,pose_at
from verify_object_bayes_semantics import annotation_ids
from scipy.spatial import cKDTree
from dataclasses import asdict

TMP=ROOT/'runtime/lidar_v22a'
DEST=ROOT/'results/lidar_v22a'
CFG=yaml.safe_load((OLD/'multi_main/M0_s0/hydra/.hydra/config.yaml').read_text())['habitat']['simulator']
S=Sensor()
ARCH=ROOT/'archives/search_v21.zip'
def archived(name):
    with zipfile.ZipFile(ARCH) as z:return z.read('runtime/search_v21/'+name)
BR=json.loads(archived('branches.json'))
def tasks():
    return {i:(d,e) for g,i,d,e in multi() if g=='M0'}

def traj(i):
    d,e=tasks()[i]
    return rows(d,'common_observation',e),rows(d,'search_v2',e),e['actions']

class Rig:
    def __init__(self,laser=True,eval_sem=True):
        self.laser=laser;self.eval_sem=eval_sem
        self.sim=None;self.scene=None
    def render(self,ep,p):
        if not self.sim:
            cfg=hs.SimulatorConfiguration()
            cfg.scene_id=str(Path('data/scene_datasets')/ep['scene_id'])
            cfg.scene_dataset_config_file=ep.get('scene_dataset_config') or CFG['scene_dataset']
            cfg.gpu_device_id=0;cfg.enable_physics=False;cfg.load_semantic_mesh=self.eval_sem
            a=hs.agent.AgentConfiguration()
            specs=[]
            for name,typ in [('rgb',hs.SensorType.COLOR),('depth',hs.SensorType.DEPTH),('semantic',hs.SensorType.SEMANTIC)]:
                if name=='semantic' and not self.eval_sem:continue
                k=CFG['agents']['main_agent']['sim_sensors']['depth_sensor' if name=='depth' else 'rgb_sensor']
                spec=hs.CameraSensorSpec();spec.uuid=name;spec.sensor_type=typ
                spec.resolution=[k['height'],k['width']];spec.position=k['position']
                spec.hfov=k['hfov'];spec.orientation=k['orientation']
                specs.append(spec)
            a.sensor_specifications=specs+(S.specs() if self.laser else [])
            self.sim=hs.Simulator(hs.Configuration(cfg,[a]))
            self.scene=ep['scene_id']
        st=hs.AgentState()
        st.position=np.array(ep['start_position'],np.float32)
        q=ep['start_rotation'];st.rotation=np.quaternion(q[3],*q[:3]).normalized()
        self.sim.get_agent(0).set_state(st,reset_sensors=True)
    def close(self):
        if self.sim:self.sim.close()
    def obs(self,st):
        self.sim.get_agent(0).set_state(st,reset_sensors=True)
        return self.sim.get_sensor_observations()

def pose(ep,st):
    q=ep['start_rotation']
    return np.linalg.inv(habitat_base(ep['start_position'],np.quaternion(q[3],*q[:3])))@habitat_base(st.position,st.rotation)
def check(c,obs):
    ref=np.frombuffer(base64.b64decode(c['rgb_samples']),np.uint8).reshape(8,8,3)
    err=abs(ref.astype(float)-obs['rgb'][20::60,20::80,:3])
    return err.mean()<=6 and (err.max(axis=2)<=12).mean()>=.75
def faces(o):
    return np.stack([o['mid_'+str(k)] for k in range(5)])
def seam(d):
    n=S.c.resolution
    v,u=np.mgrid[0:n:3,n-10:n]
    p=np.stack([np.ones_like(v),(S.center-u)/S.f,(S.center-v)/S.f],-1)
    q=p@S.rot[3]
    x,y=np.rint(S.center-S.f*q[...,1:]/q[...,:1]).astype(int).transpose(2,0,1)
    ok=(x>=0)&(x<n)&(y>=0)&(y<n)
    a=[]
    for k in range(4):
        left=d[k,v[ok],u[ok]]*q[ok,0]
        right=d[(k-1)%4,y[ok],x[ok]]
        j=(left>.1)&(right>.1)&(left<20)&(right<20)
        a.extend(abs(left[j]-right[j]))
    return a
def QA(obs,r,t):
    p=S.points(r,t)
    p=p[p[:,0]>.5]
    u,v=np.rint([319.5-FX*p[:,1]/p[:,0],239.5-FX*(p[:,2]-.88)/p[:,0]]).astype(int)
    ok=(u>=0)&(v>=0)&(u<640)&(v<480)&(p[:,0]<5)
    zz=obs['depth'][v[ok],u[ok]]
    valid=(zz>.5)&(zz<5)
    err=abs(zz[valid]-p[ok,0][valid])
    cam=camera_cloud(obs['depth'][2::4,2::4],np.eye(4),4)[1]
    nn=cKDTree(cam).query(p[ok][valid])[0]
    return err,nn,seam(faces(obs)),ok.sum()

def states(r,i,common,acts):
    ep=F['episodes'][i]
    st,valid,_,errors=prefix(r,ep,common,acts)
    assert all(valid),max(errors)
    return st
def branches(i):
    for j,s in enumerate(BR):
        if s['task']!=i:continue
        pre='multi_main/Branch%d_s%d/'%(j,s['shard'])
        cm=list(map(json.loads,archived(pre+'common_observation.jsonl').splitlines()))
        actions=json.loads(archived(pre+'episodes.jsonl'))['actions']
        yield j,s,cm,actions
def capture(i,smoke=False):
    ep=F['episodes'][i]
    folder=TMP/('smoke' if smoke else str(i))
    folder.mkdir(exist_ok=True)
    if not smoke and (folder/'captured.json').exists():return
    common,tr,acts=traj(i)
    r=Rig();ss=states(r,i,common,acts)
    off=Rig(False) if i in [0,3,24] or smoke else None
    if off:off.render(ep,None)
    bposes=np.array([pose(ep,s) for s in ss])
    if smoke:ss=ss[:25]
    from replay import SurfaceSearchEvidence,BaseMap,SearchV2Config
    mem=SurfaceSearchEvidence(BaseMap(),SearchV2Config())
    delta={}
    samples=[];ranges=[];times=[];sem=[];labels=annotation_ids(ep)
    qa=[];action_data={};chosen=[];action_images={}
    agent=r.sim.get_agent(0)
    for t,st in enumerate(ss):
        start=time.perf_counter()
        obs=r.obs(st);now=time.perf_counter()
        lidar=S.measure(faces(obs),t);done=time.perf_counter()
        times.append([(now-start)*1e3,(done-now)*1e3])
        assert check(common[t],obs),(i,t)
        if off:
            ref=off.obs(st)
            assert np.array_equal(ref['depth'],obs['depth']) and np.array_equal(ref['rgb'],obs['rgb']),(i,t)
        if smoke or t%50==0:qa.append(QA(obs,lidar,t))
        h=mem.observe(np.clip((obs["depth"]-.5)/4.5,0,1),pose_at(common[t],.88),.5,5,FX,FX,tr[t]["detector_ok"],t,str(i))
        ids=mem.views[h["view_group"]][2] if h["view_group"] is not None else np.empty(0,int)
        delta[str(t)]=np.stack([ids.astype("i"),mem.eacc[ids].view("i")])
        samples.append(obs['depth'][2::4,2::4].copy())
        sem.append(obs['semantic'][2::4,2::4].copy())
        ranges.append(lidar)
        if t%25==0 or t in [1,5,12,15]:
            for a,name in enumerate(['move_forward','turn_left','turn_right']):
                agent.set_state(st,reset_sensors=True)
                collided=agent.act(name)
                alt=agent.get_state()
                d=r.sim.get_sensor_observations()
                action_data[f'd{t}_{a}']=d['depth'][2::4,2::4].copy()
                action_data[f'p{t}_{a}']=pose(ep,alt)
                action_data[f'c{t}_{a}']=collided
                if t+1<len(ss) and acts[t]==a+1:
                    assert np.linalg.norm(alt.position-ss[t+1].position)<.002 and check(common[t+1],d)
                if i in [0,3,9,15] and t<=100:
                    action_images[f'r{t}_{a}']=cv2.resize(d['rgb'][:,:,:3],(320,240))
            agent.set_state(st,reset_sensors=True)
        if i in [0,3,9,15] and t<135:
            chosen.append(cv2.resize(obs['rgb'][:,:,:3],(400,300)))
    if off:off.close()
    for j,s,cm,actions in ([] if smoke else branches(i)):
        bs=states(r,i,cm,actions)
        dep=[];rgb=[]
        assert np.allclose([pose(ep,v) for v in bs[:s['step']+1]],bposes[:s['step']+1],atol=.002)
        for k in range(s['step']+1,min(len(bs),s['step']+26)):
            obs=r.obs(bs[k])
            assert check(cm[k],obs),(j,k)
            dep.append(obs['depth'][2::4,2::4])
            rgb.append(cv2.resize(obs['rgb'][:,:,:3],(320,240)))
        np.savez(folder/f'branch{j}.npz',p=[pose(ep,v) for v in bs[s['step']+1:s['step']+1+len(dep)]],d=dep,rgb=rgb)
    r.close()
    np.save(folder/'p.npy',bposes[:len(ss)])
    np.save(folder/'d.npy',samples)
    np.save(folder/'sem.npy',sem)
    np.save(folder/'rgb.npy',chosen)
    np.savez(folder/'actions.npz',**action_data,**action_images)
    np.savez(folder/"ev.npz",**delta)
    np.savez(folder/'laser.npz',*ranges)
    np.savez(folder/'qa.npz',depth=np.concatenate([x[0] for x in qa]),nn=np.concatenate([x[1] for x in qa]),
        seam=np.concatenate([x[2] for x in qa]),possible=sum(x[3] for x in qa),time=times)
    summary=dict(task=i,frames=len(ss),compare_off=bool(off),height_change=float(np.ptp(bposes[:,2,3])),
        samples=len(qa),seam_count=sum(len(x[2]) for x in qa),valid=float(np.mean([np.isfinite(x).mean() for x in ranges])))
    for j in range(3):
        data=np.concatenate([x[j] for x in qa])
        summary['q'+str(j)]=np.quantile(data,[.5,.9,.95]).tolist() if len(data) else []
    (folder/'captured.json').write_text(json.dumps(summary))
    print('CAPTURE',summary,flush=True)
if __name__=='__main__':
    if 'smoke' in sys.argv:capture(0,True)
    else:
        for i in sorted(tasks()):capture(i)
