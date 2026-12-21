"""A selected local effect, not an estimate of the aggregate effect."""
from videos import *
from masks import mask_control
from analyze import historical
from stats import load
def sequence(r):
    ex=load('mask_frames').query('mask=="box" and rank_change==1').nlargest(1,'adjusted').iloc[0]
    i=int(ex.task);t=int(ex.t)
    d,e=next((d,e) for a,j,d,e in multi() if a=='M0' and j==i)
    c=rows(d,'common_observation',e)
    ep=F['episodes'][i];ys=heights(r,ep,c,e['actions'])
    for u in range(t-16,t):
        obs,ok,_,_=render(r,ep,c[u],ys);assert ok
        a=blank('BLIP-2    /    A local effect on a real trajectory',f'Task {i}     M0 holdout     Step {u}     Offline test follows at step {t}')
        a[80:560,320:960]=obs['rgb_eval'][:,:,:3]
        text(a,'Selected example with largest adjusted effect among top-1 changes. No policy feedback.',26,607)
        yield a,1
    obs,ok,_,_=render(r,ep,c[t],ys);assert ok
    rgb=obs['rgb_eval'][:,:,:3].copy();sem=obs['semantic_eval']
    allids=[int(v['object_id']) for v in F['goals_by_category'][Path(ep['scene_id']).name+'_chair']]
    prev=[v for v in historical(d,i)['verified_reports'] if v['step']<t]
    rep={v['gt_instance_id'] for v in prev if v['outcome']=='true'}
    box=np.zeros_like(sem,bool)
    for det in gt('M0',i)['frames'][t]['dets']:
        if det['instance'] in {v['instance_id'] for v in prev}:
            x,y,u,v=np.rint(det['box']).astype(int);box[max(0,y):v,max(0,x):u]=True
    assert box.sum()==ex.pixels
    rng=np.random.default_rng([100,i,t])
    for mask in [np.isin(sem,list(rep)),box]:
        if mask.sum()>=100:ctrl=mask_control(mask,np.isin(sem,allids)|mask,rng)
    blur=cv2.GaussianBlur(rgb,(51,51),15)
    a=blank('Reported chair    /    Paired blur test',f'Task {i}     M0 holdout     Step {t}     Original prompt     Same mask shape and area')
    for j,(title,img,score) in enumerate([('Replay',rgb,ex.original),('Reported box',np.where(box[...,None],blur,rgb),ex.masked),('Control',np.where(ctrl[...,None],blur,rgb),ex.control)]):
        x=10+422*j
        a[125:437,x:x+416]=cv2.resize(img,(416,312))
        text(a,title,x+6,104,fg,.7);text(a,'Cosine   %.4f'%score,x+6,480,green,.76)
    text(a,'Estimated top frontier changes under the box blur at this frame only.',17,550,orange,.71)
    text(a,'Selected local effect. The main-set average does not show consistent score inflation.',17,603)
    yield a,36
if __name__=='__main__':
    r=OfflineRenderer(yaml.safe_load((OLD/'multi_main/M0_s0/hydra/.hydra/config.yaml').read_text()))
    try:export('mask',sequence(r))
    finally:r.close()
