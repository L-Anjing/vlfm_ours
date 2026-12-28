"""Causal CPU-only reconstruction using cached RGB-D, with a read-only binary ranking check."""
from pathlib import Path
import json,math,sys
import numpy as np
import cv2
from depth_camera_filtering import filter_depth
from vlfm.mapping.obstacle_map import ObstacleMap
from vlfm.nbv.search_verify_nbv import SearchVerifyConfig, SearchVerifyNBVPlanner
from vlfm.navigation.astar_lookahead import build_safe_grid
from scripts.eval.evaluate_offline_semantic_decisions import CACHE, RUN, lines, frozen_inputs
OUT=Path("runtime/cache/effective_memory")
cv2.setNumThreads(1)


from vlfm.nbv.entrance_geometry import coarse


def score_at(planner,grid,rxy,h,t,record):
    cfg=planner.config
    safe=build_safe_grid(grid,planner._astar_cfg)
    planner._apply_temp_blocked_to_safe_grid(safe,t)
    q=planner.spatial_map.b_sp
    occ,exp=grid._map.astype(bool),grid.explored_area.astype(bool)
    pool=planner._sample_discrete_local_candidates(rxy,h,safe,occ,exp,q,None,None,np.empty((0,0)),t,set())
    if not pool:return [t,-1,-1,-1,-1,-1]
    binary=(q>0).astype('float32')
    def rank(c):
        return planner._score_viewpoint(c.pose_xy,c.yaw,c.cost_m*cfg.lambda_local_action,occ,exp,binary,
                                        None,safe.ppm,safe.origin,None,local=True)[:2]
    best=pool[0][0]
    alt=max((c for c,_ in pool),key=lambda c:(rank(c)[0],-len(c.actions)))
    # Keep global threshold fixed. Exact status of global comparison requires the score.
    from scripts.eval.evaluate_offline_semantic_decisions import candidate_pool
    global_pool=candidate_pool(planner,grid,rxy,t)
    threshold=.65*max(0.,global_pool[0]['uniform'] if global_pool else 0)
    score,gain=rank(alt)
    return [t,int(best.actions==alt.actions),int(gain>=.28 and score>=threshold),
            int(abs(best.j_unc-record['g_search'])<=.001 and len(best.actions)==record['plan_len']),
            best.score-alt.score, len(alt.actions)]


def build(i):
    path=OUT/f"maps_{i:02d}.npz"
    if path.exists():return
    records=lines(RUN/f"episodes/ep_{i:03d}/steps.jsonl")
    grid=ObstacleMap(min_height=.61,max_height=.88,agent_radius=.18,area_thresh=1.5,hole_area_thresh=100000)
    cfg=SearchVerifyConfig.from_variant('expected_area_uniform')
    planner=SearchVerifyNBVPlanner(cfg,1000,20)
    hfov=math.radians(79)
    focal=320/math.tan(hfov/2)
    maps,quality,coverage,binary,integral=[],[],[],[],[]
    last=None
    for t,r in enumerate(records):
        with np.load(CACHE/f"episode_{i:02d}/frames/{t:03d}.npz") as f:
            tf=f['tf_camera_to_episodic']
            dep=filter_depth(np.clip((f['depth']-.5)/4.5,0.,1.),blur_type=None)
        xy=tf[:2,3]
        h=math.atan2(tf[1,0],tf[0,0])
        assert np.linalg.norm(xy-r['pose_xy'])<.001 and abs(np.angle(np.exp(1j*(h-r['heading']))))<.001
        grid.update_map(dep,tf,.5,5.,focal,focal,hfov)
        grid.update_agent_traj(xy,h)
        planner.update_from_observation(xy,h,grid,step=t)
        q=planner.spatial_map.b_sp
        if t==0 or r['action']==1 or records[t-1]['action']==1:
            pt=grid._xy_to_px(xy[None,:])[0]
            assert np.all(pt[::-1]==planner.spatial_map.xy_to_rc(xy))
        maps.append(coarse(grid.explored_area,grid._map))
        quality.append(cv2.resize(q,(250,250),interpolation=cv2.INTER_AREA).T[::-1].copy())
        coverage.append(np.count_nonzero(q)/400)
        integral.append(q.sum(dtype=float)/400)
        dec=r.get('nbv_decision') or {}
        if dec.get("decision")=="local_reobs_start":
            binary.append(score_at(planner,grid,xy,h,t,dec))
        if dec.get('reason') in ('arrived_switch','stall_switch') and last is not None:planner._suppress(last,t)
        if dec.get('chosen_goal_xy') is not None:last=np.asarray(dec['chosen_goal_xy'])
        if t and records[t-1]['action']==1 and np.linalg.norm(prev-xy)<.05:
            if ((records[t-1].get('nbv_decision') or {}).get('decision') or '').startswith('local_reobs'):
                planner._temp_blocked_pts.append((prev+.25*np.array([math.cos(h),math.sin(h)]),t+cfg.temp_block_ttl_steps))
        prev=xy
    assert np.all(np.diff(integral)>=-1e-6)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,maps=maps,quality=quality,coverage=coverage,integral=integral,binary=binary)
    tmp.replace(path)
    print(i,len(records),len(binary),sum(row[3]==1 for row in binary),integral[-1],flush=True)


if __name__=='__main__':
    from multiprocessing import Pool
    frozen_inputs()
    with Pool(5) as workers:workers.map(build,[int(x) for x in sys.argv[1:]] or list(range(24)),chunksize=1)
