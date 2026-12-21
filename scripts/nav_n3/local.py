"""Paired Habitat branches, each launched from an actual prefix. No policy access to evaluator outputs."""
from navdata import *
from vlfm.navigation.discrete import *
from vlfm.navigation.astar_lookahead import AStarLookaheadNavigator
from vlfm.navigation.scan_planner_adapter import ScanPlannerNavigator
import torch,copy,base64
from vlfm.utils.geometry_utils import xyz_yaw_to_tf_matrix
from collections import defaultdict
import vlfm.run
from vlfm.policy.habitat_policies import HabitatITMPolicyV2
C=Params.load(cfg)
def select():
    frozen=[]
    for i in tasks:
        used=[]
        for g in hist:
            a=rows(path(g,i));acts=[x['action'] for x in a]
            pos=[]
            for t,r in enumerate(a):
                n=r['nav'];f=n.get('raw_goal_xy')
                if r['mode']!='explore' or f is None or np.linalg.norm(np.array(f)-r['pose'])<.65:continue
                if not any(np.linalg.norm(np.array(f)-v)<1e-4 for v in r['frontiers']):continue
                cyc=acts[t:t+3] in ([2,3,2],[3,2,3])
                if g.startswith('N2'):
                    tag='timeout' if n.get('scan_plan_timeout') else ('failure' if n['status'] in ('blacklisted','escape_turn','forward_blocked_turn') else 'ordinary')
                else:tag='alternation' if cyc else 'ordinary'
                priority={'timeout':3,'failure':2,'alternation':3,'ordinary':1}[tag]
                pos.append((priority,t,tag))
            if not pos:continue
            picks=[]
            if g=='N0' and pos[0][1]==12:picks.append((12,'initial'))
            for _,t,tag in sorted(pos,key=lambda k:(-k[0],k[1])):
                r=a[t]
                if any(abs(t-j)<15 for j,_ in picks) or any(np.linalg.norm(np.array(r['pose'])-x)<.5 for x in used):continue
                picks.append((t,tag));break
            for t,tag in picks:
                r=a[t];used.append(r['pose'])
                frozen.append(dict(i=i,g=g,t=t,f=r['nav']['raw_goal_xy'],category=tag))
    return frozen
def scan_args(o):
    x,y,h=pose(o)
    return dict(raw_depth=o['depth'].squeeze(),tf_camera_to_episodic=xyz_yaw_to_tf_matrix(np.array([x,y,cam.position[1]]),h),
        min_depth=cam.min_depth,max_depth=cam.max_depth,fx=fx,fy=fx,camera_height=cam.position[1])
def neural(p,o,step,f,stop=False):
    s=pose(o);p._num_steps=step;p._policy_info={}
    p._observations_cache=dict(robot_xy=s[:2],robot_heading=s[2],nav_depth=torch.tensor(o['depth'][None],device='cuda'))
    return int(p._pointnav_legacy(np.asarray(f),stop=stop).item())
def point_state(p):
    z=p._pointnav_policy
    return (p._last_goal.copy(),z.pointnav_test_recurrent_hidden_states.clone(),z.pointnav_prev_actions.clone())
def restore(p,state):
    z=p._pointnav_policy
    p._last_goal=state[0].copy();z.pointnav_test_recurrent_hidden_states=state[1].clone();z.pointnav_prev_actions=state[2].clone()

def branch(env,p,mem,ob,o0,saved,u,mode,tag,warm):
    t=u['t'];f=np.array(u['f']);original=f.copy()
    env.sim.get_agent(0).set_state(saved,reset_sensors=True)
    restore(p,mem)
    m=copy.deepcopy(ob);o=o0
    nav=Discrete(C,True);astar=AStarLookaheadNavigator()
    if tag=='N2':
        scan=ScanPlannerNavigator(worker_log_dir=base/'scan')
        for j,h in enumerate(warm):
            s=pose(h);scan.observe_from_observation(**scan_args(h),robot_xy=s[:2],heading=s[2],step=j)
    anchor=support(m,f)
    log=[];reason='limit';seen=set();app=None;gain=0
    for k in range(51):
        s=pose(o)
        if k:
            observe(m,o);a,b=footprint(o['depth'],s)
            seen.update(set(np.union1d(a,b)).intersection(anchor))
            gain=np.count_nonzero(m.explored_area.ravel()[list(seen)])/400
            pts=np.asarray(m.frontiers).reshape(-1,2)
            near=min(pts,key=lambda x:np.linalg.norm(x-f)) if len(pts) else None
            left=near is None or np.linalg.norm(near-f)>.5
            if mode=='live':
                if gain>=.25 and (left or np.linalg.norm(near-original)>=.25):reason='productive';break
                if left:reason='disappeared';break
                f=near
        if np.linalg.norm(s[:2]-original)<=.25:reason='physical';break
        if k==50:break
        if tag=='N0':
            act=neural(p,o,t+k,f);app=f.tolist()
        elif tag=='N3':
            nav.begin(m,s,t+k,seen)
            act=nav.command(m,s,f,frozen=True)
            if act is None:reason=nav.events[-1]['reason'];break
            app=nav.plan['predicted'][-1][:2]
        else:
            be=astar if tag=='N1' else scan
            z=be.act(s[:2],s[2],f,m,step=t+k,**(scan_args(o) if tag=='N2' else {}))
            act=int(z.action);app=z.telemetry.get('approach_xy')
            if z.needs_new_goal:reason=z.telemetry.get('status','release');break
        if not act:reason='network_stop';break
        o=env.step(int(act))
        log.append(dict(pose=s.tolist(),goal=f.tolist(),action=act,app=app,collision=bool(act==1 and env.sim.previous_step_collided),
            next=pose(o).tolist(),moved=float(np.linalg.norm(pose(o)[:2]-s[:2]))))
    if tag=='N2':scan.close()
    return dict(**u,mode=mode,tag=tag,n=len(log),reason=reason,physical=bool(np.linalg.norm(s[:2]-original)<=.25),area=gain,
        productive=bool(gain>=.25),distance=sum(z['moved'] for z in log),collisions=sum(z['collision'] for z in log),
        turns=sum(z['action'] in (2,3) for z in log),trace=log)
@torch.no_grad()
def trial(u):
    i,g,t=u['i'],u['g'],u['t'];rs=rows(path(g,i));common=rows(path(g,i),'common_observation')
    c,env=setup(i,2000);o=env.reset();m=newmap()
    p=HabitatITMPolicyV2.from_config(c);p.eval();p._pointnav_policy.reset()
    warm=[];records=[]
    for j in range(t+1):
        observe(m,o);r=rs[j];s=pose(o)
        assert np.linalg.norm(s[:2]-r['pose'])<.001 and abs(wrap(s[2]-r['heading']))<.001
        if j==t:break
        if t==12:warm.append(o)
        if g=='N0' and r['mode']!='initialize' and r['nav'].get('raw_goal_xy') is not None:
            a=neural(p,o,j,r['nav']['raw_goal_xy'],r['mode']=='navigate')
            assert a==r['action'],(g,i,j,a,r['action'])
        o=env.step(int(r['action']))
    assert np.allclose(m.frontiers,rs[t]['frontiers'],atol=.001)
    assert base64.b64encode(o['rgb'][20::60,20::80,:3].astype('B').tobytes()).decode()==common[t]['rgb_samples']
    saved=env.sim.get_agent(0).get_state()
    mem=point_state(p)
    for tag in (['N0','N1','N3','N2'] if t==12 else ['N0','N1','N3']):
        for mode in ['fixed','live']:
            rec=branch(env,p,mem,m,o,saved,u,mode,tag,warm)
            if tag=='N0' and g=='N0' and rec['trace']:assert rec['trace'][0]['action']==rs[t]['action']
            records.append(rec)
    env.close();return records

if __name__=='__main__':
    torch.set_num_threads(1)
    d=base/'controlled';d.mkdir(exist_ok=True)
    p=d/'samples.json'
    if not p.exists():p.write_text(json.dumps(select()))
    for j,u in enumerate(read(p)):
        if len(sys.argv)>1 and j%int(sys.argv[1])!=int(sys.argv[2]):continue
        dst=d/f's{j}.json'
        if dst.exists():continue
        print('START',j,u)
        out=trial(u);dst.write_text(json.dumps(out));print('OK',j,len(out))
