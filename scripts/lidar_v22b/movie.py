"""Encode logged, action-synchronous frames. Nothing here touches the simulator."""
from history import *
import imageio_ffmpeg as ff
import time,sys,struct,zlib,subprocess
cv2.setNumThreads(1)
groups='ABCDEFGHI'
meta=read(dest/'manifest.json')
names=dict(zip(groups,meta['groups']))
root=dest/'MP4'
W,H=1600,900
white=(240,244,247);muted=(179,183,157);red=(62,74,252);gold=(38,163,255);green=(126,243,90);violet=(247,110,220)
dark=(29,21,15);grey=(53,46,40);blue=(249,157,65);yellow=(69,211,255)
lut=np.zeros((256,3),np.uint8)
for k in range(256):
    col=grey
    if k&3==1:col=yellow
    if k&4:col=blue
    if k&8:col=(206,219,127)
    if k&32:col=(202,94,34)
    if k&16:col=green
    if k&3==2:col=(3,3,3)
    lut[k]=col
def palette(cmap):
    l=cv2.applyColorMap(np.arange(256,dtype=np.uint8),cmap).reshape(256,3)
    l[0]=grey
    return l
ev=palette(cv2.COLORMAP_VIRIDIS);val=palette(cv2.COLORMAP_INFERNO)
def label(im,text,x,y,s=.53,c=white,w=1):
    cv2.putText(im,str(text),(x,y),cv2.FONT_HERSHEY_SIMPLEX,s,c,w,cv2.LINE_AA)
def episode(i,g):return base/'formal'/f'{g}{i}'
def limits(i):
    pts=[[0,0]]
    for g in groups:
        p=episode(i,g)
        for r in lines(p,'search_v2'):
            pts.append(r['pose'][:2])
            if r.get('decision'):pts.extend(r['decision']['selection']['candidate_xy'])
    (x,y)=(np.max(pts,0)+np.min(pts,0))*.5
    dx,dy=np.ptp(pts,axis=0)
    return x,y,min(22,300/(dx+5),730/(dy+5))
def encode(target,size):
    target.parent.mkdir(exist_ok=True,parents=True)
    proc=ff.write_frames(str(target),size,pix_fmt_in='bgr24',pix_fmt_out='yuv420p',fps=8,codec='libx264',quality=None,
        macro_block_size=1,output_params=['-crf','21','-preset','veryfast','-threads','2','-movflags','+faststart'])
    proc.send(None)
    return proc
def check(target,n,size):
    assert target.stat().st_size>0
    reader=ff.read_frames(str(target),pix_fmt='bgr24',input_params=['-threads','2'])
    info=next(reader)
    assert info['size']==size and abs(info['duration']-n/8)<.02 and 'yuv420p' in info['pix_fmt'] and info['codec']=='h264',info
    samples=[]
    for j,a in enumerate(reader):
        if j in (0,n//2,n-1):
            im=np.frombuffer(a,'B').reshape(size[1],size[0],3)
            assert im.std()>12
            samples.append(cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA))
    assert j+1==n and len(samples)==3
    cv2.imwrite(str(base/'sample'/f'{target.stem}.jpg'),np.vstack(samples))
    return sha(target)
def display(z):
    return '-' if z is None else f'{z:.3f}'
def make(i,g,bounds):
    p=episode(i,g)
    a=read(p/'done.json');gt=read(p/'gt.json')
    scene=Path(a['scene_id']).parent.name
    folder=g+'_'+names[g]
    target=root/folder/f"{scene}_{i}_{g}.mp4"
    if (p/'video.json').exists():
        assert target.exists() and read(p/'video.json')['bounds']==list(bounds)
        return
    ds=lines(p,'decisions');rs=lines(p,'search_v2')
    boxes={x['frame_id']:x['detections'] for x in lines(p,'detection_reports_eval')}
    x,y,scale=bounds
    ox,oy=386+scale*y,162+scale*x
    T=np.array([[scale/10,0,ox-25*scale],[0,-scale/10,oy+25*scale]])
    def pos(pt):return (int(round(ox-scale*pt[1])),int(round(oy-scale*pt[0])))
    def dot(img,xy,c,r,w=-1):cv2.circle(img,pos(xy),r,c,w,cv2.LINE_AA)
    trail=[];sw=0;seq=[]
    n=len(a['actions'])
    assert len(rs)==len(ds)==n
    enc=encode(target,(W,H));start=time.time()
    with (p/'frames.bin').open('rb') as st:
        for t,(r,d) in enumerate(zip(rs,ds)):
            j,act,nrgb,nmap=struct.unpack('<4I',st.read(16))
            assert j==t and act==a['actions'][t]==d['action']==r['action']
            seq.append(act)
            im=cv2.imdecode(np.frombuffer(st.read(nrgb),'B'),1)
            layers=np.frombuffer(zlib.decompress(st.read(nmap)),np.uint8).reshape(3,500,500)
            v,m,e=[cv2.warpAffine(u,T,(772,324),flags=cv2.INTER_NEAREST) for u in layers]
            vm,lm,em=val[v],lut[m],ev[e]
            for det in boxes.get(t,[]):
                u,b,uu,bb=np.rint(det['box']).astype(int)
                k=det['instance_id']
                reported=any(s['reported'] and s['instance_id']==k for s in r['instance_status'])
                color=gold if reported else green
                cv2.rectangle(im,(u,b),(uu,bb),color,2)
                tag=('?' if k is None else '#'+str(k))+(' reported' if reported else ' candidate')
                label(im,tag,min(u,488),max(18,b-5),.58,dark,3)
                label(im,tag,min(u,488),max(18,b-5),.58,color)
            axy=r['pose'];yaw=axy[2];trail.append(pos(axy))
            sel=r.get('decision',{})
            sw+=int(sel.get('chosen',{}).get('switched',False))
            candidates=sel.get('selection',{}).get('candidate_xy',[])
            k=d.get('chosen')
            if k is not None:
                for f in candidates:dot(vm,f,white,3)
                orig=candidates[d.get('original',k)]
                dot(vm,orig,violet,11,3)
                for panel in (vm,lm,em):dot(panel,d['goal'],green,6,2)
            for s in r['instance_status']:
                if s['reported']:dot(em,s['position_mean'],gold,5)
            for panel in (vm,lm,em):
                cv2.polylines(panel,[np.array(trail,np.int32)],False,white,1,cv2.LINE_AA)
                dot(panel,axy,red,5)
                u,b=trail[-1]
                cv2.arrowedLine(panel,(u,b),(int(u-18*np.sin(yaw)),int(b-18*np.cos(yaw))),red,3,cv2.LINE_AA,tipLength=.4)
                cv2.line(panel,(14,304),(14+round(2*scale),304),white,3)
                label(panel,'2 m',21+round(2*scale),310,.44)
            canvas=np.full((H,W,3),dark,'B')
            canvas[75:399,24:456]=cv2.resize(im,(432,324),interpolation=cv2.INTER_AREA)
            canvas[75:399,806:1578]=vm
            canvas[452:776,24:796]=lm
            canvas[452:776,806:1578]=em
            label(canvas,f'{g}   /   '+names[g].replace('_',' ').upper(),24,47,.87,white,2)
            label(canvas,'01    RGB    /    CHAIR',478,104,.55,muted)
            label(canvas,scene,478,141,.58)
            label(canvas,f"task {i}    {'MAIN' if i<24 else 'HOLDOUT'}",478,166,.55)
            label(canvas,['STOP','MOVE FORWARD','TURN LEFT','TURN RIGHT'][act],478,215,.69,green,2)
            verified=sum(j<=t for j in gt['first']['report'].values())
            label(canvas,f'Online reports     {r["reported_total"]}',478,264,.58)
            label(canvas,f'GT unique          {verified}',478,294,.58,gold)
            label(canvas,'Offline verification',478,322,.49,muted)
            label(canvas,f'Step   {t+1:03d} / 500',478,379,.84,white,2)
            label(canvas,'02    VLFM VALUE',806,47,.60,white,2)
            label(canvas,'Original',1060,47,.57,violet,2);label(canvas,'Selected',1160,47,.57,green,2)
            label(canvas,'Frontiers',1280,47);label(canvas,'Robot',1400,47,.57,red,2)
            label(canvas,'03    LiDAR BEV'+('    SHADOW ONLY' if g in 'ABF' else ''),24,435,.56,white,2)
            label(canvas,'Camera',376,435,.52,blue,2);label(canvas,'LiDAR only',468,435,.52,yellow,2);label(canvas,'Predicted new',599,435,.52,green,2)
            label(canvas,'04    ACCUMULATED E'+('    SHADOW ONLY' if g not in 'FH' else ''),806,435,.56,white,2)
            label(canvas,'Reports',1280,435,.53,gold,2);label(canvas,'Track',1395,435)
            if g=='G':label(canvas,'Binary',1490,435,.52,muted)
            f=d['features'][k] if d.get('features') and k is not None else {}
            gain=f.get('local' if g=='C' else 'gain')
            pen=d['scores']['penalty'][k] if 'scores' in d and not d.get('recovered') else None
            reason='RECOVERY' if d.get('recovered') else d['reason'].replace('_',' ').upper()
            for u,txt in [(24,f"Path   {sum(gt['path'][:t]):.1f} m"),(240,f'Switches   {sw}'),(415,'V   '+display(d.get('value'))),(610,'Gain m2   '+display(gain)),(855,'Penalty   '+display(pen))]:
                label(canvas,txt,u,841,.61)
            label(canvas,reason,1110,841,.61,green,2)
            cv2.rectangle(canvas,(24,872),(24+round(1554*(t+1)/500),876),green,-1)
            enc.send(canvas)
        assert not st.read(1)
    enc.close()
    h=check(target,n,(W,H))
    rec=dict(scene=scene,episode=i,local_episode=a['episode_id'],method=g,task=i,seed=100,steps=n,unique=len(gt['first']['report']),
             exposure=len(gt['first']['exposure']),video=str(target.relative_to(dest)),sha256=h,action_sha256=hashlib.sha256(bytes(seq)).hexdigest(),bounds=bounds)
    (p/'video.json').write_text(json.dumps(rec))
    print('DECODED',i,g,n,round(time.time()-start,1),flush=True)
def batch(i):
    b=limits(i)
    for g in groups:make(i,g,b)
if __name__=='__main__':
    (base/'sample').mkdir(exist_ok=True)
    if len(sys.argv)>1 and sys.argv[1]=='sample':
        assert all((episode(3,g)/'gt.json').exists() for g in groups)
        make(3,'A',limits(3))
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as pool:
            pending=set(meta['video_tasks']);futures=[]
            while pending:
                for f in futures:
                    if f.done():f.result()
                for i in sorted(pending):
                    if all((episode(i,g)/'gt.json').exists() for g in groups):
                        pending.remove(i);futures.append(pool.submit(batch,i))
                if pending:time.sleep(12)
            for f in futures:f.result()
