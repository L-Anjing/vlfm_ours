"""Restore the measured action prefix with native no-slide filtering for collision diagnostics."""
from replay import *
def prefix(r,ep,common,acts):
    r.render(ep,pose_at(common[0],.88))
    sim=r.sim;agent=sim.get_agent(0)
    if getattr(r,'fixed_scene',None)!=r.scene:
        settings=habitat_sim.NavMeshSettings()
        settings.agent_height=.88;settings.agent_radius=.18
        assert sim.recompute_navmesh(sim.pathfinder,settings)
        r.fixed_scene=r.scene
    r.render(ep,pose_at(common[0],.88))
    agent.controls.move_filter_fn=sim.pathfinder.try_step_no_sliding
    cfg=agent.agent_config.action_space
    for name in ['turn_left','turn_right']:cfg[name].actuation.amount=30.
    cfg['move_forward'].actuation.amount=.25
    states=[];aligned=[];collision=[];errors=[]
    for a,c in zip(acts,common):
        state=agent.get_state()
        states.append(state)
        x,y,yaw=c['pose']
        p=world(ep,state.position)
        err=np.linalg.norm(p[:2]-[x,y])
        errors.append(float(err))
        aligned.append(bool(err<.002))
        if a==0:collision.append(False)
        else:collision.append(bool(agent.act(['stop','move_forward','turn_left','turn_right'][a])))
    return states,aligned,collision,errors
def probe():
    r=OfflineRenderer(yaml.safe_load((OLD/'multi_main/M0_s0/hydra/.hydra/config.yaml').read_text()))
    for g,i,d,e in sorted(multi(),key=lambda x:x[1]):
        common=rows(d,'common_observation',e)
        ep=F['episodes'][i]
        states,a,c,err=prefix(r,ep,common,e['actions'])
        if g=='M0':
            reach=[];pf=r.sim.pathfinder
            for goal in F['goals_by_category'][Path(ep['scene_id']).name+'_chair']:
                for vp in goal['view_points']:
                    pos=np.asarray(vp['agent_state']['position'],np.float32)
                    if not pf.is_navigable(pos):continue
                    path=habitat_sim.ShortestPath()
                    path.requested_start=pf.snap_point(np.array(ep['start_position'],np.float32))
                    path.requested_end=pos
                    if pf.find_path(path) and path.geodesic_distance<=40:
                        reach.append(int(goal['object_id']));break
            (OUT/'gt'/f'actual_reach_{i}.json').write_text(json.dumps(reach))
        target=OUT/'gt'/f'{g}_{i}.json.gz'
        data=json.load(gzip.open(target))
        matched=[]
        for f in data['frames']:
            t=f['t']
            if not a[t] or f['aligned']:continue
            r.sim.get_agent(0).set_state(states[t],reset_sensors=True)
            img=r.sim.get_sensor_observations()['rgb_eval'][20::60,20::80,:3]
            expected=np.frombuffer(base64.b64decode(common[t]['rgb_samples']),np.uint8).reshape(8,8,3)
            diff=abs(img.astype(float)-expected)
            if diff.mean()<=6 and (diff.max(axis=2)<=12).mean()>=.75:matched.append(t)
        print('NATIVE',g,i,len(a),sum(a),sum(c),max(err),len(matched),flush=True)
        (OUT/'gt'/f'physical_{g}_{i}.json').write_text(json.dumps(dict(aligned=a,collisions=c,matched=matched,errors=err)))
    r.close()
if __name__=='__main__':probe()
