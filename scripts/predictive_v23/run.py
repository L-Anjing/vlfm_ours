import os,sys,json,importlib.util
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
import habitat
from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
from vlfm.lidar.sensor import Sensor
sensor=Sensor();original=HabitatSim.create_sim_config
holder=[]
def rig(self,suite):
    cfg=original(self,suite);cfg.agents[0].sensor_specifications=list(cfg.agents[0].sensor_specifications)+sensor.specs();return cfg
HabitatSim.create_sim_config=rig
init=habitat.Env.__init__
def envinit(self,*a,**kw):
    init(self,*a,**kw);holder.append(self)
habitat.Env.__init__=envinit
from runner import install_policy
from navdata_b2 import low_surface
from vlfm.navigation.discrete import Params
from vlfm.policy.habitat_policies import HabitatITMPolicyV2 as Policy
from vlfm.predictive_exploration.online import Online
import atexit, taskmap
factory=Policy.from_config
mode,method,task,out,limit=sys.argv[1:];out=Path(out);out.mkdir(parents=True,exist_ok=True)
def create(cfg):
    p=factory(cfg);install_policy(p,replace(Params.load(cfg),cooldown=50));p._predictive=Online(p,holder[-1],method,out)
    # OpenCV buffers frames until release; ensure the raw recording is flushed
    # even though Online keeps a closure cycle with the policy.
    atexit.register(p._predictive.video.release)
    return p
Policy.from_config=staticmethod(create)
if mode=='single':
    import live
    sys.argv=['live','--backend','pointnav','--task',task,'--out',str(out),'--max-steps',limit,'--video-out',str(out/'replay.mp4')]
    live.main()
else:
    spec=importlib.util.spec_from_file_location('multi_live',ROOT/'scripts/lidar_v22b/live.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Multi runner's own rig would otherwise install the same sensors twice.
    HabitatSim.create_sim_config=rig
    module.rows=lambda *a: []
    # Stable manifest/fixture-verified mapping (all 18 tasks, no wrong fallback).
    module.multi=taskmap.m0_yield
    (out/'task_map.json').write_text(json.dumps(taskmap.info(int(task)),indent=2))
    module.run(int(task),'probe',out,int(limit))
(out/'COMPLETE').write_text('complete')
