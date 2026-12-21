"""Replay synchronized LiDAR packets after each M0 decision. Never supply a goal."""
from audit import *
import runpy
TMP=ROOT/'runtime/lidar_v22a'
def run(i,off=False):
    d,e=next((d,e) for g,j,d,e in multi() if g=='M0' and i==j)
    spec=read(d/'trial_spec.json')
    out=TMP/str(i)/('off' if off else 'shadow')
    if not (out/'COMPLETED.json').exists():
        out.mkdir(exist_ok=True)
        env=dict(os.environ,V22_OFF=str(int(off)),BAMOS_OUTPUT=str(out),SEARCH_V2_CONFIG=str(d/'search_v2_config.json'),V22_TASK=str(i),
                 SEARCH_V2_GROUP='M0',SEARCH_V2_REUSE_PORTS='1',OBJECT_BAYES_CONFIG=str(ROOT/'config/object_bayes/baseline.json'),
                 OBJECT_BAYES_MODE='baseline',BAMOS_MODE='baseline',BAMOS_SEED='100',BAMOS_MISS_RATE='0',OBJECT_ERROR_CONDITION='normal')
        args=['bash','scripts/run_lidar_shadow.sh','habitat.dataset.data_path='+str(ROOT/spec['fixture']),
              'habitat_baselines.test_episode_count=1','habitat.environment.max_episode_steps=500']
        with (out/'job.log').open('w') as f:subprocess.run(args,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    a=lines(d,'search_v2');b=lines(out,'search_v2')
    assert len(a)==len(b)==len(e['actions'])==len(lines(d,'common_observation'))==len(lines(out,'common_observation'))
    checks=dict(actions=e['actions']==lines(out,'episodes')[0]['actions'],frames=len(b),
        rgb=all(x['rgb_samples']==y['rgb_samples'] for x,y in zip(lines(d,'common_observation'),lines(out,'common_observation'))),
        frontiers=all((x.get('decision') or {}).get('selection')==(y.get('decision') or {}).get('selection') for x,y in zip(a,b)),
        goals=all(x['last_goal']==y['last_goal'] and x['instance_status']==y['instance_status'] for x,y in zip(a,b)))
    (out/'comparison.json').write_text(json.dumps(checks))
    print('SHADOW',i,checks,flush=True)
    assert all(checks.values()),checks
def observe(i):
    from vlfm.search_v2.controller import SearchV2Controller
    from vlfm.lidar.sensor import Sensor
    from vlfm.lidar.geometry import Grid
    prev=SearchV2Controller.finish
    folder=TMP/str(i)
    laser=np.load(folder/'laser.npz')
    poses=np.load(folder/'p.npy')
    dep=np.load(folder/'d.npy',mmap_mode='r')
    gtfree=Grid();s=Sensor()
    def post(self,policy,action,mode):
        prev(self,policy,action,mode)
        t=self.last_finished_row['step']
        p=poses[t];x,y,yaw=self.last_finished_row['pose']
        assert np.linalg.norm(p[:2,3]-[x,y])<.002 and np.allclose(p[:2,0],[np.cos(yaw),np.sin(yaw)],atol=.001)
        raw=policy._observations_cache['bamos_raw_depth']
        difference=np.abs(raw[2::4,2::4]-np.clip((dep[t]-.5)/4.5,0,1))
        with (Path(os.environ['BAMOS_OUTPUT'])/'depth.tsv').open('a') as fh:
            print(t,hashlib.sha256(raw.tobytes()).hexdigest(),np.sum(difference>1e-4),difference.mean(),difference.max(),file=fh)
        if os.environ.get('V22_OFF')=='1':return
        gtfree.update(*s.rays(laser['arr_'+str(t)],t,p),t,p[2,3])
        gtfree.cast(p,2)
        if t in (12,75):
            np.savez_compressed(folder/f'value{t}.npz',v=policy._value_map._value_map[:,:,0])
    SearchV2Controller.finish=post
    runpy.run_path('scripts/evaluate_bamos.py',run_name='__main__')
if __name__=='__main__':
    if 'V22_TASK' in os.environ:observe(int(os.environ['V22_TASK']))
    else:
        for i in [0,3,9]:run(i)
        for i in [15,6]:
            run(i,True);run(i)
            root=TMP/str(i)
            assert (root/'off/depth.tsv').read_bytes()==(root/'shadow/depth.tsv').read_bytes()
