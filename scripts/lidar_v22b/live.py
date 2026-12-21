"""One real Lab environment per seed/start. Only the shadow controller receives lidar."""
import os,sys,time,json,hashlib,random,gc,resource
from pathlib import Path
import numpy as np,cv2,torch
from omegaconf import OmegaConf
import vlfm.run,habitat
from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
from habitat.config.default import patch_config
from habitat_baselines.common.tensor_dict import TensorDict
from vlfm.policy.habitat_policies import HabitatITMPolicyV2
from vlfm.bamos.object_eval_capture import DetectionEvaluationCapture
from vlfm.search_v2.common_obs import CommonObservationTracker
from vlfm.lidar.sensor import Sensor
from vlfm.vlm import server_wrapper as sw
from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
from vlfm.vlm.sam import MobileSAMClient
from audit import multi,read,ROOT,rows,key
tmp=ROOT/'runtime/lidar_v22b'
sensor=Sensor()
original=HabitatSim.create_sim_config
def rig(self,suite):
    cfg=original(self,suite)
    agent=cfg.agents[0]
    agent.sensor_specifications=list(agent.sensor_specifications)+sensor.specs()
    return cfg
HabitatSim.create_sim_config=rig
# Cache only deterministic RPCs with identical model endpoint, inputs and parameters.
request=sw._send_request
def memo(url,**kwargs):
    h=hashlib.sha256(url.encode())
    for k,x in sorted(kwargs.items()):
        h.update(k.encode())
        if isinstance(x,np.ndarray):
            h.update(str((x.dtype,x.shape)).encode());h.update(np.ascontiguousarray(x))
        else:h.update(json.dumps(x,sort_keys=True).encode())
    path=tmp/'cache'/h.hexdigest()
    if path.exists():return json.loads(path.read_bytes())
    obj=request(url,**kwargs)
    part=path.with_suffix('.'+str(os.getpid()))
    part.write_text(json.dumps(obj));part.replace(path)
    return obj
sw._send_request=memo
seg=MobileSAMClient.segment_bbox
old_cloud=ObjectPointCloudMap.update_map
def segment(self,img,bbox):
    mask=seg(self,img,bbox);cap.mask(img,bbox,mask);return mask
def cloud(self,*a,**kw):
    c=old_cloud(self,*a,**kw);cap.cloud(c if c is not None else self.last_observation_cloud);return c
MobileSAMClient.segment_bbox=segment
ObjectPointCloudMap.update_map=cloud
torch.set_num_threads(1);cv2.setNumThreads(1)
def configuration(d):
    cfg=OmegaConf.load(d/'hydra/.hydra/config.yaml')
    cfg.habitat.dataset.split='val'
    cfg.habitat.simulator.agents.main_agent.sim_sensors.pop('semantic_sensor',None)
    return patch_config(cfg)

@torch.no_grad()
def run(i,g,out,limit=500,override=None):
    global cap
    if (out/'done.json').exists():return
    out.mkdir(exist_ok=True,parents=True)
    assert not (out/'search_v2.jsonl').exists(),out
    d,e=next((d,e) for name,j,d,e in multi() if name=='M0' and j==i)
    cfg=configuration(d)
    sn=read(d/'search_v2_config.json')
    if g!='probe':sn['evidence']='accumulated'
    (out/'config.json').write_text(json.dumps(sn))
    os.environ.update(BAMOS_OUTPUT=str(out),SEARCH_V2_GROUP='M0',SEARCH_V2_CONFIG=str(out/'config.json'),BAMOS_EPISODE_KEY=key(e))
    random.seed(100);np.random.seed(100);torch.manual_seed(100)
    env=habitat.Env(cfg)
    env.seed(100)
    env.current_episode=next(x for x in env.episodes if x.episode_id==e['episode_id'] and x.scene_id==e['scene_id'])
    obs=env.reset()
    policy=HabitatITMPolicyV2.from_config(cfg)
    policy.eval()
    cap=DetectionEvaluationCapture(out)
    c=CommonObservationTracker(out)
    ctrl=policy._search_v2
    if g!='probe':
        from vlfm.lidar_b.online import attach
        hook=attach(ctrl,g,out,override)
        if override is None:
            from records import record
            hook.record=record
    original_observe=ctrl.observe_evidence
    def record(p,rgb,raw,pose,near,far,fx,fy,*args,**kw):
        xy=p._observations_cache['robot_xy']
        c.observe(key(e),p._num_steps,raw,pose,near,far,fx,fy,xy,rgb=rgb)
        cap.begin(key(e),p._num_steps,p._observations_cache['object_map_rgbd'][0],p._target_object)
        return original_observe(p,rgb,raw,pose,near,far,fx,fy,*args,**kw)
    ctrl.observe_evidence=record
    acts=[];collision=[];start=time.time()
    ref=rows(d,'search_v2',e) if g in ('probe','A') else []
    for t in range(limit):
        inp=TensorDict({k:torch.as_tensor(np.array(obs[k]),device='cuda').unsqueeze(0) for k in ('rgb','depth','objectgoal','gps','compass','heading')})
        before=time.time()
        r=sensor.measure(np.stack([env.sim._prev_sim_obs['mid_'+str(k)] for k in range(5)]),t)
        if g!='probe':hook.packet=r
        action=int(policy.act(inp,None,None,torch.tensor([[t>0]],device='cuda')).actions.item())
        if ctrl.finish_calls!=t+1:
            assert action==0
            print('BOUNDARY',t,flush=True);break
        cap.finish(policy,None,time.time()-before)
        if ref:
            z=ctrl.last_finished_row
            assert action==e['actions'][t] and np.allclose(z['pose'],ref[t]['pose'],atol=1e-5),(t,z['pose'],ref[t]['pose'],action,e['actions'][t])
            if z.get('decision'):
                a=z['decision'];b=ref[t]['decision']
                assert np.allclose(a['chosen']['xy'],b['chosen']['xy'],atol=1e-5) and np.allclose(a['selection']['candidate_value'],b['selection']['candidate_value'],atol=2e-6)
        acts.append(action)
        obs=env.step(action)
        collision.append(bool(env.sim.previous_step_collided) if action==1 else False)
        if t%50==0:print('PROGRESS',i,g,t,round(time.time()-start,1),flush=True)
        if env.episode_over:break
    env.close()
    if ref and acts!=e['actions'][:limit]:raise ValueError('historical trajectory mismatch')
    rec=dict(i=i,method=g,episode_id=e['episode_id'],scene_id=e['scene_id'],episode_steps=len(acts),actions=acts,collision=collision,
             seconds=time.time()-start,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (out/'done.json').write_text(json.dumps(rec))
    print('DONE',i,g,len(acts),round(rec['seconds'],1),flush=True)
if __name__=='__main__':
    i=int(sys.argv[1]);name=sys.argv[2]
    for g in (['probe'] if sys.argv[3]=='probe' else sys.argv[3]):
        run(i,g,tmp/name/f'{g}{i}',int(sys.argv[4]) if len(sys.argv)>4 else 500)
        gc.collect()
