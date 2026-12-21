"""Synchronized action-clock films, assembled from checked simulator renders and pre-action telemetry."""
from goal_audit import *
import imageio_ffmpeg as ff
from concurrent.futures import ThreadPoolExecutor
from vlfm.navigation.discrete import Params,advance
cv2.setNumThreads(1)
films=dest/'MP4';checked=base/'checked';checked.mkdir(exist_ok=True)
names={'N3_full':'N3-B   BOTH FRONTIER GOAL SET + PATH HOLD','N3_A':'N3-A   N1 APPROACH + DISCRETE','N3_C':'N3-C   DUAL GOAL SET','N3_raw':'RAW   DIRECT DISCRETE','N0':'N0   POINTNAV','N1':'N1   A* LOOKAHEAD','N2':'N2   SCAN RGB-D','N2L':'N2-L   SCAN LIDAR'}
names['N3_full']='N3-B   FRONTIER GOAL SET + PATH HOLD'
C=Params.load(cfg)
white=(230,239,243);dim=(179,178,156);bg=(27,20,16);unknown=(62,55,50);free=(182,225,184);disco=(233,184,146)
infl=(115,109,157);blue=(255,88,26);purple=(245,45,179);red=(37,49,249);green=(25,147,25);orange=(0,122,255);cyan=(247,214,30);yellow=(15,225,247)
def label(a,s,x,y,size=.53,color=white,width=1,maxw=0):
    s=str(s)
    if maxw:size=min(size,size*maxw/max(1,cv2.getTextSize(s,0,size,width)[0][0]))
    cv2.putText(a,s,(x,y),0,size,color,width,cv2.LINE_AA)
def writer(p,size):
    p.parent.mkdir(exist_ok=True,parents=True)
    w=ff.write_frames(str(p),size,fps=8,pix_fmt_in='bgr24',pix_fmt_out='yuv420p',codec='libx264',macro_block_size=1,
        quality=None,output_params=['-preset','veryfast','-crf','20','-threads','2','-movflags','+faststart'])
    w.send(None);return w
def decoder(p):
    return ff.read_frames(str(p),pix_fmt='bgr24',input_params=['-threads','2'],output_params=['-threads','1'])
def verify(p,n,size,ids):
    v=decoder(p);info=next(v)
    assert info['size']==size and info['codec']=='h264' and 'yuv420p' in info['pix_fmt'] and abs(info['duration']-n/8)<.02
    samples=[]
    for j,b in enumerate(v):
        if j in [0,n//2,n-1]:
            img=np.frombuffer(b,'B').reshape(size[1],size[0],3)
            assert img.std()>10
            samples.append(cv2.resize(img,(640,360),interpolation=cv2.INTER_AREA))
    assert j+1==n
    cv2.imwrite(str(checked/(p.stem+'.jpg')),np.vstack(samples))
    result=dict(video=str(p.relative_to(dest)),width=size[0],height=size[1],frames=n,actions=ids,video_sha256=sha(p),fps=8)
    (checked/(p.stem+'.json')).write_text(json.dumps(result));print('DECODED',p.stem,n,flush=True)
def target(g,i):return films/g/f'{g}_task{i:02d}.mp4'
def display(q):return '-' if q is None else ('%.2f'%q)
def stage(r,d,s,t):
    if r['mode']=='initialize':return 'INITIAL SCAN'
    if r['action']==0:return r['nav'].get('status','STOP').upper() if d else 'NO CURRENT GOAL'
    if d is None:return 'RECOVERY / NO EXECUTABLE TARGET'
    if s is None:return r['nav'].get('status','').upper()
    if s['end_step']==t:return s['termination_reason']
    if s['productive_step'] is not None and s['productive_step']<=t:return s['event']
    return 'TRACKING'
def film(g,i):
    dst=target(g,i)
    if (checked/(dst.stem+'.json')).exists():return
    datafile=read(audit/f'{g}_{i}.json')
    rs=rows(path(g,i));ep=read(path(g,i)/'episode.json')
    det={x['frame_id']:x['detections'] for x in rows(path(g,i),'detection_reports_eval')}
    actions=bytes(r['action'] for r in rs);key=hashlib.sha256(actions).hexdigest()
    assert key==ep['actions_sha256'] and len(rs)==len(datafile['details'])
    enc=writer(dst,(1600,900));trail=[];collisions=[];replans=0
    grid=SimpleNamespace(size=1000,pixels_per_meter=20)
    segs={j:s for s in datafile['segments'] for j in range(s['start_step'],s['end_step']+1)}
    omega=set();fresh=set();heat=np.zeros((1000,1000),'B')
    for t,((maps,area,surf,img),r,d) in enumerate(zip(frames(g,i,True),rs,datafile['details'])):
        xy=r['pose'];trail.append(xy);h=r['heading'];z=r['nav'];a=r['action'];s=segs.get(t)
        seen,obs,nav=maps;grid.explored_area,grid._map,grid._navigable_map=maps
        if r['collision']:collisions.append(xy)
        if d and d['replan']:replans+=1
        if not s:heat.fill(0)
        elif t==s['start_step']:
            heat.fill(0);ids,_=signature(grid,s['initial_frontier']);omega=set(ids);fresh=set();heat.flat[ids]=1
        else:
            fresh.update(omega.intersection(area));fresh.update(omega.intersection(surf))
            heat.flat[list(fresh)]=2
        status=stage(r,d,s,t)
        state=lambda k:d.get(k) if d else None
        rg=state('raw_goal');ag=state('approach_goal');lg=state('lookahead_goal')
        pal=np.array([unknown,free,(8,8,9),infl,disco],np.uint8)
        kn,reach=regions(maps,xy);code=np.zeros_like(kn,'B');code[kn]=4;code[reach]=1;code[~nav]=3;code[obs]=2
        canvas=np.full((900,1600,3),bg,'B')
        for x in det.get(t,[]):
            u,v,w,b=np.rint(x['box']).astype(int)
            cv2.rectangle(img,(u,v),(w,b),yellow,2)
            label(img,ep['target_category'],u,max(20,v-5),.6,yellow,2)
        canvas[65:425,18:498]=cv2.resize(img,(480,360))
        label(canvas,names.get(g,g+'   POINTNAV FINAL')+'     /     TASK %02d'%i,18,40,.8,white,2,740)
        label(canvas,'01    '+ep['target_category'].upper(),516,100,.58,dim,2)
        label(canvas,r['mode'].upper(),516,142,.75,cyan,2)
        label(canvas,'STEP   %03d   /   500'%(t+1),516,178,.65,white,2)
        label(canvas,r['action_name'],516,212,.58,yellow,2)
        for j,(name,u) in enumerate([('Raw',rg),('Approach',ag)]):
            label(canvas,name+'    '+(u['goal_validity_reason'].upper() if u else 'N/A'),516,260+j*65,.5,white,1,265)
            label(canvas,('d   '+display(u['distance_to_robot'])+' m   /   CC '+('yes' if u['in_robot_connected_component'] else 'no')) if u else '-',516,284+j*65,.49,dim)
        label(canvas,'Discrete path   '+({True:'yes',False:'no',None:'unknown'}[(ag or rg or {}).get('discrete_path_exists')]),516,401,.52)
        label(canvas,'02   RGB-D BEV',804,40,.65,white,2)
        for x,txt,col in [(1032,'Frontier',blue),(1159,'Raw',purple),(1245,'Approach',orange),(1402,'Lookahead',yellow)]:label(canvas,txt,x,40,.53,col,2)
        label(canvas,'03   LOCAL   /   5 cm grid',18,462,.59,white,2)
        label(canvas,'Path',405,462,.55,green,2);label(canvas,'Executed',504,462,.55,cyan,2)
        label(canvas,'04   FRONTIER   /   '+status,804,462,.57,white,2,748)
        for col,row,scale,centre,kind in [(804,65,23,xy,0),(18,480,94,xy,1),(804,480,42,s['initial_frontier'] if s else xy,2)]:
            width=772;height=360 if kind==0 else 300
            panel=canvas[row:row+height,col:col+width]
            ox=width//2-scale*centre[0];oy=height//2+scale*centre[1]
            def px(p):return round(ox+scale*p[0]),round(oy-scale*p[1])
            def warp(layer):
                return cv2.warpAffine(layer,np.array([[0.,scale/20,ox-scale*25],[scale/20,0.,oy-scale*25]]),(width,height),flags=cv2.INTER_NEAREST)
            panel[:]=pal[warp(code)]
            if kind==2:
                ht=warp(heat);panel[ht==1]=(162,102,54);panel[ht==2]=(114,206,49)
                if s:
                    cv2.drawMarker(panel,px(s['initial_frontier']),white,cv2.MARKER_STAR,19,2)
                    normdir=direction_cache if t!=s['start_step'] else signature(grid,s['initial_frontier'])[1]
                    direction_cache=normdir
                    if normdir is not None:cv2.arrowedLine(panel,px(s['initial_frontier']),px(np.array(s['initial_frontier'])+normdir),purple,2,cv2.LINE_AA)
            if kind==1:
                yy,xx=np.ogrid[:height,:width]
                mask=(np.mod(yy-oy+scale/40,scale/20)<1)|(np.mod(xx-ox+scale/40,scale/20)<1)
                panel[mask]=(panel[mask]*.87).astype('B')
                for u in collisions[-6:]:cv2.drawMarker(panel,px(u),red,cv2.MARKER_TILTED_CROSS,12,2)
                cv2.circle(panel,px(xy),round(C.radius*scale),red,2)
            for f in r['frontiers']:cv2.circle(panel,px(f),5,blue,2,cv2.LINE_AA)
            def poly(arr,color):
                if len(arr)>1:cv2.polylines(panel,[np.array(list(map(px,arr)),'i')],False,color,2,cv2.LINE_AA)
            poly(trail,cyan)
            if d and a:poly(z.get('path_xy') or [],green)
            if kind==1 and d:
                for q in z.get('future',[])[1:]:cv2.circle(panel,px(q),3,green,-1)
                if a==1:cv2.arrowedLine(panel,px(xy),px(advance([*xy,h],1,C)),red,2)
            if rg:
                if r['mode']=='navigate':cv2.drawMarker(panel,px(rg['xy']),purple,cv2.MARKER_DIAMOND,22,2)
                else:cv2.circle(panel,px(rg['xy']),10,purple,2,cv2.LINE_AA)
            if ag:cv2.drawMarker(panel,px(ag['xy']),orange if ag['goal_validity_reason']=='connected' else red,cv2.MARKER_TILTED_CROSS,17,3)
            if lg:cv2.circle(panel,px(lg['xy']),7,yellow,2)
            if rg and not ag and rg['goal_validity_reason']!='connected':cv2.drawMarker(panel,px(rg['xy']),red,cv2.MARKER_TILTED_CROSS,11,2)
            cv2.circle(panel,px(xy),5,red,-1)
            cv2.arrowedLine(panel,px(xy),px(np.array(xy)+np.array([np.cos(h),np.sin(h)])*max(.34,19/scale)),red,3,cv2.LINE_AA,tipLength=.4)
            cv2.line(panel,(13,height-17),(13+round(scale),height-17),white,3)
            label(panel,'1 m',20+round(scale),height-12,.43)
        queue=' '.join('SFLR'[j] for j in z.get('sequence',[])[:5]) or '-'
        reason=z.get('replan_reason') or next((u.get('plan',{}).get('failure_reason') or u['reason'] for u in z.get('attempts',[])),None) or z.get('status','-')
        label(canvas,'QUEUE    '+queue+'      Remaining   '+str(z.get('remaining_actions','-'))+'      Progress   '+display(z.get('progress_m'))+' m',18,821,.57)
        label(canvas,'Replans   %d     Collisions   %d      %s'%(replans,len(collisions),reason),18,866,.56,white,1,751)
        label(canvas,'Frozen support',804,822,.56,(243,162,92),2);label(canvas,'New depth',1010,822,.56,(114,206,49),2)
        label(canvas,'Disconnected',1200,822,.56,disco,2);label(canvas,'Inflated',1410,822,.56,infl,2)
        label(canvas,'t = %d    /    '%t+('STOP   '+status if not a else status)+'    /    '+ep['scene_name'],804,866,.57,white,1,748)
        enc.send(canvas)
    enc.close();verify(dst,len(rs),(1600,900),key)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        done=set();todo=[]
        while len(done)<len(tasks)*len(hist+fresh):
            for x in todo:
                if x.done():x.result()
            for i in [7,8,14]+[x for x in tasks if x not in (7,8,14)]:
                for g in hist+fresh:
                    if (g,i) not in done and (audit/f'{g}_{i}.json').exists():
                        todo.append(pool.submit(film,g,i));done.add((g,i))
            if len(done)<len(tasks)*len(hist+fresh):time.sleep(8)
        for x in todo:x.result()
