"""Frozen evaluator for pursuit identity, measured progress and competing endpoints."""
from navdata import *
from vlfm.navigation.discrete import rc,support
from types import SimpleNamespace
R=.25
def norm(a,b):return float(np.linalg.norm(np.asarray(a)[:2]-np.asarray(b)[:2]))
def raw(r):
    z=r['nav']
    if r['mode'] not in ('explore','navigate') or z.get('step',r['step'])!=r['step']:return None
    if z.get('status','').startswith('geometric_'):return None
    return z.get('raw_goal_xy')
def signature(m,f):
    ids=support(m,np.asarray(f))
    if not len(ids):return ids,None
    vec=np.array([np.mean(ids//1000)-500,500-np.mean(ids%1000)])/20-f
    return ids,vec/max(np.linalg.norm(vec),1e-6)
def associate(a,b,x,y,p,q):
    d=norm(a,b)
    if d<.04:return True,'exact'
    alignment=0 if p is None or q is None else p@q
    overlap=len(np.intersect1d(x,y,assume_unique=True))/max(1,min(len(x),len(y)))
    if d<=.5 and (alignment>.2 or overlap>.40):return True,'drift'
    if d<=1 and alignment>.6 and overlap>.2 and (np.array(b)-a)@p>0:return True,'advance'
    if d<=.5 or (d<=1 and overlap>.15):return False,'ambiguous'
    return False,'switch'

def lifecycle(g,i,legacy=False):
    tr=rows(path(g,i));records=[];active=None
    obj=SimpleNamespace(size=1000,pixels_per_meter=20)
    def close(t,why,r):
        nonlocal active
        if active is None:return
        a=active;anchor=a['initial_frontier']
        end=t-1;p=tr[end]['next_pose'];w=tr[a['start_step']:t]
        nav=[v['nav'] for v in w]
        actions=[v['action'] for v in w];status=nav[-1].get('status')
        physical=a['minimum_distance']<=R;app=a['app_min'] is not None and a['app_min']<=R
        productive=a['productive']
        external=why in ('object','switch','budget','recovery')
        fail=[z.get('plan',{}).get('failure_reason') for z in nav[-1].get('attempts',[]) if z.get('plan',{}).get('failure_reason')]
        stall=len(w)>=15 and norm(w[-15]['pose'],p)<.10 and sum(v['step_displacement_m'] for v in w[-15:])<.25
        cycles=any(actions[j:j+4] in ([2,3,2,3],[3,2,3,2]) for j in range(len(w)-3))
        blocked=sum(v['collision'] for v in w[-10:])>=3
        reasons=[]
        if physical:reasons.append('PHYSICAL_REACHED')
        if productive:reasons.append(a['event'])
        if app:reasons.append('APPROACH_REACHED')
        if why=='object':reasons.append('OBJECT_DISCOVERED')
        if fail:reasons.append('GOAL_UNREACHABLE' if fail[-1] in ('INVALID_GOAL','NO_PATH') else 'PLANNER_FAILURE')
        if nav[-1].get('scan_plan_timeout'):reasons.append('LOCAL_TIMEOUT')
        if status=='blacklisted' and not fail:reasons.append('PLANNER_FAILURE' if nav[-1].get('replan_reason') in ('no_path','unreachable') else 'RECOVERY_INTERRUPTION')
        if blocked:reasons.append('COLLISION_BLOCKED')
        if stall:reasons.append('OSCILLATION' if cycles else 'CONTROLLER_STALL')
        if why=='ambiguous':reasons.append('UNKNOWN')
        if why=='switch' and r is not None:
            same=any(norm(a['final_frontier'],v)<.5 for v in r['frontiers'])
            reasons.append('SEMANTIC_SWITCH' if same else 'MAP_INVALIDATION')
        reasons.append(dict(budget='EPISODE_TIMEOUT',stop='EPISODE_STOP',recovery='RECOVERY_INTERRUPTION').get(why,'UNKNOWN'))
        main=reasons[0];planner=main in ['PLANNER_FAILURE','LOCAL_TIMEOUT','GOAL_UNREACHABLE']
        controller=main in ['CONTROLLER_STALL','COLLISION_BLOCKED','OSCILLATION']
        censored=main in ['EPISODE_STOP','EPISODE_TIMEOUT','OBJECT_DISCOVERED','SEMANTIC_SWITCH','RECOVERY_INTERRUPTION']
        a.update(end_step=end,termination_reason=main,labels='|'.join(dict.fromkeys(reasons)),interruption=why,
            final_distance=norm(p,anchor),actual_path_length=sum(v['step_displacement_m'] for v in w),actions=len(w),
            executed_actions=''.join(map(str,actions)),turns=sum(u in (2,3) for u in actions),arrived_flag=any(z.get('arrived',False) for z in nav),
            physical=physical,approach=app,completion=physical or productive or app,**{'physical_'+str(k):a['minimum_distance']<=k/100 for k in (25,50,75)},
            **{'approach_'+str(k):a['app_min'] is not None and a['app_min']<=k/100 for k in (25,50,75)},
            planner_failure=planner,controller_failure=controller,nav_failure=planner or controller,external=external,
            censored=censored,ambiguous=why=='ambiguous',unknown=main in ['UNKNOWN','MAP_INVALIDATION'],switch=why=='switch',stall=stall,alternating=cycles)
        records.append(a);active=None
    for t,(r,(maps,free,surf,_)) in enumerate(zip(tr,frames(g,i))):
        obj.explored_area,obj._map,obj._navigable_map=maps
        f=r['nav'].get('raw_goal_xy') if legacy else raw(r)
        if r['mode']!='explore':f=None
        if f is not None:ids,direction=signature(obj,f)
        if active is not None:
            a=active;prev=a['final_frontier'];anchor=a['initial_frontier']
            seen.update(omega.intersection(free));visible.update(omega.intersection(surf))
            new=sum(obj.explored_area.flat[k] for k in seen)
            a.update(delta_known=new/400,delta_surface=len(visible)/400,final_unknown_support=sum(not obj.explored_area.flat[k] and obj._navigable_map.flat[k] for k in omega)/400)
            near=[v for v in r['frontiers'] if norm(v,anchor)<=.5]
            if len(near)>1:a['split_merge']=True
            if f is not None and normal is not None and norm(f,anchor)<=1.25:
                a['advance']=max(a['advance'],float((np.array(f)-anchor)@normal))
            if not a['productive'] and r['mode']=='explore' and (new>=100 or len(visible)>=20) and (not near or a['advance']>=.25):
                a.update(productive=True,event='PRODUCTIVE_ADVANCE' if a['advance']>=.25 else 'PRODUCTIVE_INVALIDATION',productive_step=t)
            if a['minimum_distance']<=R and (new>a['at_arrival'] or len(visible)>a['surf_arrival']):a['observed_after']=True
            if f is None:close(t,'object' if r['mode']=='navigate' else 'recovery',r)
            else:
                same,why=associate(prev,f,last_ids,ids,last_dir,direction)
                if legacy:same=norm(f,anchor)<=.5
                if not same:close(t,why if why=='ambiguous' else 'switch',r)
                elif why!='exact':a['drift']+=1
        if f is None:continue
        if active is None:
            omega=set(ids);seen=set();visible=set();normal=direction
            ap=r['nav'].get('approach_xy')
            # A SCAN horizon waypoint is a subgoal, not the terminal viewing position.
            if r['nav'].get('approach_kind')=='local_horizon_subgoal':ap=None
            active=dict(method=g,task=i,episode_id=f'{g}_{i}',segment_id=len(records),start_step=t,initial_robot_pose=r['pose']+[r['heading']],
                initial_frontier=f,initial_distance=norm(r['pose'],f),minimum_distance=norm(r['pose'],f),moving_min=1e6,
                navigation_goal=ap,app_min=None,initial_unknown_support=len(omega)/400,final_unknown_support=len(omega)/400,
                delta_known=0.,delta_surface=0.,advance=0.,drift=0,productive=False,productive_step=None,event='',
                observed_after=False,at_arrival=0,surf_arrival=0,split_merge=False,legacy_reached=False)
        a=active
        for xy in (r['pose'],r['next_pose']):
            dist=norm(xy,a['initial_frontier'])
            if dist<=R<a['minimum_distance']:a.update(at_arrival=a['delta_known']*400,surf_arrival=len(visible))
            a['minimum_distance']=min(a['minimum_distance'],dist)
            a['moving_min']=min(a['moving_min'],norm(xy,f))
            if a['navigation_goal'] is not None:a['app_min']=min(a['app_min'] if a['app_min'] is not None else 1e6,norm(xy,a['navigation_goal']))
            ref=r['nav'].get('approach_xy') if g!='N0' else None
            a['legacy_reached']|=norm(xy,ref if ref is not None else a['initial_frontier'])<=.9 or r['nav'].get('arrived',False)
        a['final_frontier']=f;last_dir=direction;last_ids=ids
    close(len(tr),'stop' if tr[-1]['action']==0 else 'budget',None)
    return records
