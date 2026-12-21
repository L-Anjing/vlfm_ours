"""Independent frame and pursuit audit on the recorded, pre-action RGB-D BEV."""
from lifetime import *
from vlfm.navigation.discrete import Params,validmap
from vlfm.navigation.astar_lookahead import build_safe_grid
from scipy.ndimage import label
from scipy.spatial import cKDTree
import time,pandas as pd
audit=base/'audit';audit.mkdir(exist_ok=True)
def regions(maps,pose):
    known,obs,nav=maps
    good=known&nav&~obs
    x,y=rc(pose)
    if not (0<=x<1000 and 0<=y<1000 and good[x,y]):return good,np.zeros_like(good)
    out=good.astype('B')
    cv2.floodFill(out,None,(y,x),2,flags=4)
    return good,out==2
def goal(maps,component,robot,f,xy,tree,valid,discrete=None):
    if xy is None:return None
    x,y=rc(xy);inside=0<=x<1000 and 0<=y<1000
    d=dict(xy=xy,in_map_bounds=inside,distance_to_robot=norm(robot,xy),distance_to_raw_goal=norm(f,xy))
    k,o,n=[bool(layer[x,y]) if inside else False for layer in maps]
    connected=bool(inside and component[x,y])
    reason=('outside' if not inside else 'occupied' if o else 'inflated' if not n else 'unknown' if not k else
            'disconnected' if not connected else 'clearance' if not valid[x,y] else 'connected')
    d.update(is_explored=k,is_occupied=o,is_navigable=n,known_free=k and n and not o,
        in_robot_connected_component=connected,clearance=float(tree.query([x,y])[0])/20 if tree is not None else None,
        continuous_path_exists=connected,discrete_path_exists=False if not connected else discrete,goal_validity_reason=reason,
        planner_safe=bool(inside and valid[x,y]))
    return d
def single(g,i):
    name=audit/f'{g}_{i}.json'
    if name.exists():return
    assert not read(data(g,i).with_suffix('.json'))['diff']
    rs=rows(path(g,i));segments=lifecycle(g,i)
    legacy=lifecycle(g,i,True) if g in hist else []
    index={t:q['segment_id'] for q in segments for t in range(q['start_step'],q['end_step']+1)}
    cm=Params.load(cfg)
    allrows=[];details=[];last=None;sid=-1
    for t,(r,(maps,area,surf,_)) in enumerate(zip(rs,frames(g,i))):
        f=raw(r);z=r['nav'];s=r['pose'];mode=r['mode']
        if f is None:
            details.append(None);last=None;continue
        if mode=='navigate' and (last is None or lastmode!=mode or norm(f,last)>.5):sid+=1
        drift=norm(last,f) if last is not None and lastmode==mode else None
        last=f;lastmode=mode
        m=SimpleNamespace(size=1000,pixels_per_meter=20,_episode_pixel_origin=np.array([500,500]),
            explored_area=maps[0],_map=maps[1],_navigable_map=maps[2])
        known,connected=regions(maps,s)
        alg=z.get('backend','')
        n3=alg.startswith('discrete')
        if n3:valid=validmap(m,cm)
        elif alg=='astar_lookahead':valid=build_safe_grid(m).safe
        else:valid=known
        obs=np.argwhere(maps[1])
        tree=cKDTree(obs) if len(obs) else None
        approach=z.get('approach_xy')
        if 'pointnav' in alg or not r['action']:approach=None
        planner=(f if 'pointnav' in alg else approach) if r['action'] else None
        look=z.get('lookahead_xy')
        roles={'raw_goal':f,'approach_goal':approach,'planner_goal':planner,'lookahead_goal':look,
               'stop_reference':f if mode=='navigate' else None}
        d={k:goal(maps,connected,s,f,x,tree,valid,True if n3 and k in ('planner_goal','approach_goal') and z.get('sequence') else None) for k,x in roles.items()}
        d['path_end']=goal(maps,connected,s,f,z['path_xy'][-1] if z.get('path_xy') else None,tree,valid)
        status=z.get('status','');a=d['raw_goal'];b=d['approach_goal'];q=d['planner_goal']
        stop=('normal' if mode=='navigate' and a['distance_to_robot']<pc.pointnav_stop_radius else 'abnormal') if r['action']==0 else ''
        repl=bool(z.get('replanned') or any(x['reason']!='new_goal' and 'plan' in x for x in z.get('attempts',[])))
        attempt=any('plan' in x for x in z.get('attempts',[])) or z.get('scan_plan_requested',False) or (alg=='astar_lookahead' and (repl or not t or z.get('plan_count')!=rs[t-1]['nav'].get('plan_count')))
        nfail=sum(bool(x.get('plan',{}).get('failure_reason')) for x in z.get('attempts',[]))
        invalid=q is not None and q['goal_validity_reason']!='connected'
        near=a['distance_to_robot']<2.
        osc=[x['action'] for x in rs[t:t+3]] in ([2,3,2],[3,2,3])
        event=dict(method=g,task=i,t=t,mode=mode,goal_type='object' if mode=='navigate' else 'frontier',
            segment=index[t] if mode=='explore' else sid,drift=drift,raw_state=a['goal_validity_reason'],
            raw_invalid=not a['known_free'],raw_free=a['known_free'],disconnected=a['known_free'] and not a['in_robot_connected_component'],
            plan_present=q is not None,planner_invalid=invalid,plan_unsafe=q is not None and not q['planner_safe'],
            approach_defined=b is not None,approach_valid=b is not None and b['goal_validity_reason']=='connected',
            approach_reached=b is not None and min(b['distance_to_robot'],norm(r['next_pose'],approach))<=R,
            approach_expected='pointnav' not in alg and not stop=='normal',replan=repl,replan_invalid=repl and invalid,
            plan_attempt=bool(attempt),plan_success=bool(attempt and z.get('path_xy') and not z.get('scan_plan_timeout') and not nfail),
            timeout=bool(z.get('scan_plan_timeout')),resolver_failures=nfail,stop=stop,normal_stop=stop=='normal',abnormal_stop=stop=='abnormal',
            stuck_stop=status=='target_stuck_stop',osc=osc,near_osc=near and osc,invalid_osc=invalid and osc,
            near_stall=near and t>=10 and norm(s,rs[t-10]['pose'])<.10,raw_invalid_replan=repl and not a['known_free'],
            raw_invalid_osc=osc and not a['known_free'],legacy_fallback=bool(z.get('legacy_fallback')),status=status,
            plan_requested=bool(z.get('scan_plan_requested')),controller=alg,delta=z.get('delta_theta_deg'))
        details.append(dict(**d,**event));allrows.append(event)
    obj=dict(details=details,segments=segments,legacy=legacy)
    tmp=name.with_suffix('.part');tmp.write_text(json.dumps(obj,default=lambda x:x.item()));tmp.replace(name)
    print('AUDIT',g,i,len(segments),flush=True)
def aggregate():
    seg=[];legacy=[];rec=[]
    for g in hist+fresh:
        for i in tasks:
            q=read(audit/f'{g}_{i}.json')
            seg+=q['segments'];legacy+=q['legacy']
            rec.extend({k:v for k,v in row.items() if not isinstance(v,dict)} for row in q['details'] if row)
    df=pd.DataFrame(rec)
    df.to_csv(base/'goal_frames.csv',index=False)
    pd.DataFrame(seg).to_csv(dest/'frontier_segments.csv',index=False)
    pd.DataFrame(legacy).to_csv(base/'legacy_crosswalk.csv',index=False)
    results=[]
    for (g,mode),group in df.groupby(['method','mode']):
        for key,den in [('raw_invalid',None),('disconnected','raw_free'),('planner_invalid','plan_present'),('plan_unsafe','plan_present'),
             ('approach_valid','approach_expected'),('approach_reached','approach_defined'),('plan_success','plan_attempt'),('timeout','plan_attempt'),
             ('replan_invalid','replan'),('raw_invalid_replan','replan'),('raw_invalid_osc','osc'),('invalid_osc','osc'),
             ('near_osc',None),('near_stall',None),('resolver_failures',None),('normal_stop',None),('abnormal_stop',None),('stuck_stop',None)]:
            part=group if not den else group[group[den]]
            for scope in ['frame','segment']:
                flags=part[key].astype(bool)
                if scope=='segment':flags=flags.groupby([part.task,part.segment]).max()
                results.append(dict(method=g,mode=mode,scope=scope,metric=key,numerator=flags.sum(),denominator=len(flags),
                    rate=flags.mean(),events=part[key].sum()))
    pd.DataFrame(results).to_csv(dest/'goal_validity.csv',index=False)
if __name__=='__main__':
    if 'aggregate' in sys.argv:aggregate()
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(3) as pool:
            while True:
                todo=[(g,i) for i in tasks for g in hist+fresh if data(g,i).exists() and not (audit/f'{g}_{i}.json').exists()]
                futures=[pool.submit(single,*v) for v in todo]
                for f in futures:f.result()
                if len(list(audit.glob('*.json')))==len(tasks)*len(hist+fresh):break
                time.sleep(12)
        aggregate()
