"""Short camera reconstructions at recorded poses with historical RGB sample checks."""
from replay import *
from analyze import gt
from figures import worldxz
from imageio_ffmpeg import write_frames
import cv2
dark=(15,28,42); fg=(232,243,249); muted=(148,175,188); green=(89,222,177); orange=(255,178,87)
def text(a,s,x,y,color=fg,size=.61):
    cv2.putText(a,str(s),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def export(name,seq):
    w=write_frames(str(ART/(name+'.mp4')),(1280,640),fps=6,codec='libx264',quality=7,macro_block_size=16)
    w.send(None)
    n=0
    for frame,repeat in seq:
        for _ in range(repeat):w.send(np.ascontiguousarray(frame));n+=1
    w.close()
    v=cv2.VideoCapture(str(ART/(name+'.mp4')))
    j=0
    while v.read()[0]:j+=1
    v.release()
    assert n==j>0
    print('DECODE',name,j,flush=True)
def shot(r,g,i,times,k=None):
    if k is not None:
        d,e=next((p,b) for a,j,p,b in multi() if a==g and j==i)
        ep=F['episodes'][i];fs=gt(g,i)['frames']
    else:
        d=OLD/'normal'/g;e=lines(d,'episodes')[i]
        ep=json.load(gzip.open(ROOT/'results/fixtures/hm3d_24.json.gz'))['episodes'][i]
    c=rows(d,'common_observation',e)
    ys=heights(r,ep,c,e['actions'])
    imgs={}
    for t in times:
        obs,ok,_,_=render(r,ep,c[t],ys)
        assert ok,(g,i,t)
        rgb=obs['rgb_eval'][:,:,:3].copy()
        if k is not None:
            mask=(obs['semantic_eval']==k).astype('uint8')
            cv2.drawContours(rgb,cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,orange,2)
            for det in fs[t]['dets']:
                if det['id']==k:
                    x,y,u,v=np.rint(det['box']).astype(int)
                    cv2.rectangle(rgb,(x,y),(u,v),green,2)
            text(rgb,f'Target pixels   {mask.sum()}',14,462,fg)
        imgs[t]=(rgb,e['actions'][t])
    return imgs
def blank(title,subtitle):
    a=np.full((640,1280,3),dark,np.uint8)
    text(a,title,18,34,fg,.83);text(a,subtitle,18,66,muted)
    return a
def losses(r):
    for i,t0,k,title,msg in [
        (0,286,144,'No matched detection','10,837 pixels  /  1.10 m  /  Q 0.706  /  no verified hit in episode'),
        (4,273,138,'Geometry loss','SAM match  /  no valid cloud points  /  no instance created'),
        (1,398,97,'Instance creation gate','Valid cloud  /  new_near_range_retained_only  /  no instance created')]:
        frames=shot(r,'M0',i,range(t0-12,t0+10),k)
        for t,(rgb,act) in frames.items():
            a=blank('M0    /    '+title,f'HM3D   {M[i]["scene_name"]}     Task {i}     Chair #{k}     Step {t}     RGB replay + offline GT')
            a[82:562,:640]=rgb
            focus=next((item for item in gt_cache[i][t]['items'] if item['k']==k),None)
            text(a,'Diagnosis at step '+str(t0),688,145,orange,.76)
            for l,s in enumerate(msg.split('  /  ')):text(a,s,688,193+l*35)
            text(a,'Current frame',688,389,muted)
            if focus:
                text(a,'Visible pixels    '+str(focus['pix']),688,429)
                text(a,'Mean Q           %.3f'%focus['q'],688,468)
            else:text(a,'No visible GT pixels',688,429)
            text(a,'Orange   GT surface',18,611,orange)
            text(a,'Green   matched detection',333,611,green)
            text(a,'Frame numbers are zero-based',862,611,muted)
            yield a,10 if t==t0 else 1
def pair(r):
    i=1;k=71
    groups=['M0','M4']
    nav=np.load(OUT/'gt'/f'{i}.npz')
    z=nav['nav'];lo=nav['lo'][[0,2]]
    goal=next(a for a in F['goals_by_category'][Path(F['episodes'][i]['scene_id']).name+'_chair'] if int(a['object_id'])==k)
    point=np.array(goal['position'])[[0,2]]
    paths={};imgs={}
    for g in groups:
        d,e=next((p,b) for a,j,p,b in multi() if a==g and j==i)
        paths[g]=worldxz(i,np.array([x['pose'][:2] for x in rows(d,'common_observation',e)]))
    times=list(range(0,330,10))+list(range(330,354))+list(range(360,500,10))
    for g in groups:imgs[g]=shot(r,g,i,sorted({min(t,len(paths[g])-1) for t in times}),k)
    for t in times:
        a=blank('Where coverage diverges    /    Chair #71',f'Task 1     {M[i]["scene_name"]}     Step {t}     Start-floor navmesh and target projection     Offline GT')
        for j,g in enumerate(groups):
            n=min(t,len(paths[g])-1);x=640*j
            a[86:386,x:x+400]=cv2.resize(imgs[g][n][0],(400,300))
            b=np.zeros((*z.shape,3),np.uint8);b[:]=(29,47,61);b[z]=(92,113,128)
            pix=lambda p:np.rint((p-lo)/.05).astype('int32')
            cv2.polylines(b,[pix(paths[g][:n+1])],False,green,4)
            cv2.circle(b,tuple(pix(point)),10,orange,-1)
            cv2.circle(b,tuple(pix(paths[g][n])),7,fg,-1)
            idx=np.vstack([pix(paths['M0']),pix(paths['M4']),pix(point)])
            h,v=np.maximum(idx.min(0)-30,0);p,q=idx.max(0)+31
            b=b[v:q,h:p]
            scale=min(230/b.shape[1],300/b.shape[0])
            b=cv2.resize(b,None,fx=scale,fy=scale)
            a[86:86+b.shape[0],x+403:x+403+b.shape[1]]=b
            text(a,g+'    /    '+('reported at 344' if not j else 'never visible in this episode'),x+12,452,green if not j else orange,.73)
            text(a,'Recorded step '+str(n)+('   (terminated)' if n<t else ''),x+12,496)
        text(a,'Orange   same GT chair',14,595,orange);text(a,'White   agent',387,595);text(a,'Green   executed path',751,595,green)
        yield a,10 if t==344 else 1
def hold(r):
    ts=range(12,50);imgs=[shot(r,g,9,ts) for g in ['A','F']]
    for t in ts:
        a=blank('Single goal    /    Task 9    /    Step '+str(t),'F, G and evidence-free H execute identical actions.   First A vs F action divergence at step 25.')
        for j in range(2):
            rgb,act=imgs[j][t]
            a[80:560,640*j:640*j+640]=rgb
            text(a,['A   /   failure at budget','F   /   success in 50 actions'][j],640*j+16,604)
            text(a,['STOP','FORWARD','LEFT','RIGHT'][act],640*j+495,604,orange if t==25 else green)
        yield a,10 if t in [25,49] else 1
if __name__=='__main__':
    r=OfflineRenderer(yaml.safe_load((OLD/'multi_main/M0_s0/hydra/.hydra/config.yaml').read_text()))
    gt_cache={i:gt('M0',i)['frames'] for i in [0,1,4]}
    try:
        export('losses',losses(r))
        export('coverage',pair(r))
        export('persistence',hold(r))
    finally:r.close()
