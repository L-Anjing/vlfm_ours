"""Frontier-only evaluation. Never write to VLFM maps or issue a yaw command."""
import cv2
import numpy as np
from .evidence import quality


def suppressed(vm,points,evidence,reduce_fn=None):
    # Match ValueMap.sort_waypoints' truncation, clipped circle and original >0 support.
    radius=int(.5*vm.pixels_per_meter)
    origin=vm._episode_pixel_origin
    values=[]
    for x,y in points:
        r=vm.size-(int(-x*vm.pixels_per_meter)+origin[0])
        c=int(-y*vm.pixels_per_meter)+origin[1]
        patch=np.s_[max(0,r-radius):r+radius+1,max(0,c-radius):c+radius+1]
        sem=vm._value_map[patch]
        circle=cv2.circle(np.zeros(sem.shape[:2],np.uint8),(radius,radius),radius,1,-1)
        channels=[]
        for v in np.moveaxis(sem,2,0):
            support=(circle>0)&(v>0)
            channels.append(float(np.median(v[support]*(1-evidence[patch][support]))) if support.any() else -1.)
        values.append(channels[0] if len(channels)==1 else tuple(channels))
    return np.asarray(values if vm._value_channels==1 else reduce_fn(values))


def predict(m,point,robot,known,evidence):
    grid=m.grid
    ppm=m.ppm
    obs=m.obs
    ray=point-robot
    dist=np.linalg.norm(ray)
    if dist<1e-5:return None
    direction=ray/dist
    # Find a known navigable sample on the incoming side, preferring one metre back.
    offsets=np.arange(0,min(dist,1.5)+1e-6,1/ppm)
    sites=point-offsets[:,None]*direction
    cols,rows=grid._xy_to_px(sites).T
    inside=(cols>=0)&(rows>=0)&(cols<grid.size)&(rows<grid.size)
    ids=np.flatnonzero(inside)
    ids=ids[grid.explored_area[rows[ids],cols[ids]] & grid._navigable_map[rows[ids],cols[ids]].astype(bool)]
    if not len(ids):return None
    i=ids[np.argmin(abs(offsets[ids]-m.settings.approach))]
    site=sites[i]
    yaw=float(np.arctan2(direction[1],direction[0]))
    half=np.arctan(obs.depth.shape[1]/(2*obs.fx))
    far=obs.max_depth*m.settings.distance_fraction
    angles=yaw+np.linspace(-half,half,int(np.ceil(2*half*far*ppm))+1)
    length=np.arange(.5,far*ppm,.5)
    rr=rows[i]+np.rint(np.cos(angles)[:,None]*length).astype(int)
    cc=cols[i]-np.rint(np.sin(angles)[:,None]*length).astype(int)
    inside=(rr>=0)&(rr<grid.size)&(cc>=0)&(cc<grid.size)
    idx=np.clip(rr*grid.size+cc,0,grid.size**2-1)
    unexplored=~known.ravel()[idx]&inside
    blocked=~inside|unexplored|grid._map.ravel()[idx].astype(bool)
    reachable=np.logical_and.accumulate(~blocked,axis=1)
    prefix=np.ones_like(blocked);prefix[:,1:]=reachable[:,:-1]
    boundary=np.unique(idx[prefix&unexplored])
    cells=np.unique(idx[reachable])
    # Compute Q once at each distinct cell centre; never score behind a blocker.
    dx=(cells//grid.size-rows[i])/ppm
    dy=(cols[i]-cells%grid.size)/ppm
    d=np.hypot(dx,dy)
    theta=np.arctan2(dy*direction[0]-dx*direction[1],dx*direction[0]+dy*direction[1])
    mask=(abs(theta)<half)&(d<far)&(d*np.cos(theta)>obs.min_depth)
    q=quality(d[mask],theta[mask],half,obs.min_depth,far)
    e=evidence.ravel()[cells[mask]]
    if m.settings.evidence=='binary':gain=(e==0).sum()
    elif m.settings.evidence=='maximum':gain=np.maximum(q-e,0).sum()
    else:gain=((1-e)*q).sum()
    return dict(site=site.tolist(),yaw=yaw,gain=float(gain/ppm**2),
                boundary=float(len(boundary)/ppm),known_cells=int(mask.sum()))


def preview(policy,frontiers,pts,values,signature):
    # Read-only counterpart of deployed _get_best_frontier; checked against real selection.
    robot=policy._observations_cache['robot_xy']
    last=policy._last_frontier
    if not np.array_equal(last,np.zeros(2)):
        delta=np.linalg.norm(pts-last,axis=1)
        j=int(delta.argmin())
        if delta[j]<=.5 and values[j]+.01>policy._last_value:
            return j,True,0
    for j,p in enumerate(pts):
        if not policy._acyclic_enforcer.check_cyclic(robot,p,signature):
            return j,False,j
    # Preserve even the deployed all-cyclic fallback's indexing convention.
    return int(np.argmax(np.linalg.norm(frontiers-robot,axis=1))),False,len(pts)


def rank(policy,frontiers,points,values,m):
    evidence=m.search_evidence
    robot=policy._observations_cache['robot_xy']
    sem=np.asarray(values,float)
    signature=tuple(values[:2])
    original,held,cycles=preview(policy,frontiers,points,values,signature)
    if m.settings.scoring=='suppress':
        scores=suppressed(policy._value_map,points,evidence,getattr(policy,'_reduce_values',None))
        parts=[dict(suppression=float(v-s)) for v,s in zip(sem,scores)]
    else:
        known=m.known()
        parts=[predict(m,p,robot,known,evidence) for p in points]
        # 1 m of first unknown boundary is a separate 1 m²-equivalent exploration term.
        utility=np.array([0. if a is None else a['gain']+a['boundary'] for a in parts])
        scores=sem+m.settings.bonus*utility/(1+utility)
    order=np.argsort(-scores,kind='stable')
    ordered=points[order];raw=[values[i] for i in order]
    j,hold2,skip2=preview(policy,frontiers,ordered,raw,signature)
    chosen=int(order[j])
    record=dict(n=len(points),xy=points.tolist(),semantic=sem.tolist(),score=scores.tolist(),
                terms=parts,order=order.tolist(),original=original,proposal=chosen,
                held=[held,hold2],cycles=[cycles,skip2],top_changed=bool(order[0]!=0))
    return ordered,raw,record
