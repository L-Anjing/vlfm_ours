"""Time-separated evaluation of frozen geometry predictions on recorded M0 trajectories."""
from capture import *
from vlfm.lidar.geometry import *
from vlfm.lidar.prediction import *
import pandas as pd
import resource,sys
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

HORIZONS=[1,5,10,25,50]
class First:
    def __init__(self):
        self.vox=np.zeros(2**28,np.uint16)
        self.bev=np.zeros(2048**2,np.uint16)
        self.s=[];self.b=[]
    def update(self,a,v,t):
        b=a[self.bev[a]==0]
        s=np.unique(v[(v>=0)&(self.vox[v]==0)])
        self.vox[s]=t+1;self.bev[b]=t+1
        self.s.append(s);self.b.append(b)
        return s
    def ids(self):return np.concatenate(self.b),np.concatenate(self.s)

def ratio(a,b):return a/b if b else np.nan
def iou(x,y):return ratio(len(np.intersect1d(x,y,assume_unique=True)),len(np.union1d(x,y)))
def clock():return perf_counter()*1000
def save(path,key,rows):
    pd.DataFrame(rows).to_csv(path/(key+'.csv'),index=False,float_format='%.8g')
def compare(w,c,l,m,pred,truth):
    # This function runs after prediction. Ground-truth keys never enter forecast().
    x,s=pred.new(c);y,v=truth.new(c)
    r=dict(**w,method=m,support=pred.support,unknown=pred.unsupported,valid=int(pred.support>0),
         vis_iou=iou(pred.area,truth.area),new_iou=iou(x,y),area=.0025*len(x),actual=.0025*len(y),
         visible=.0025*len(pred.area),repeated=.0025*(len(pred.area)-len(x)),actual_visible=.0025*len(truth.area),
         seen_later=len(v),prior=int((l.vox[v]>0).sum()),known_new=int((l.bev[y]>0).sum()),new_count=len(y))
    known=truth.area[(c.bev[truth.area]>0) if m in 'AC' else ((l.bev[truth.area]>0)|(c.bev[truth.area]>0)) if m=='E' else l.bev[truth.area]>0]
    r['supported_iou']=iou(pred.area,known)
    r['supported_new_iou']=iou(x,known[c.bev[known]==0])
    if m not in 'AB':
        a=pred.surface;b=truth.surface
        tp=len(np.intersect1d(a,b,assume_unique=True))
        inmap=(c.vox[b]>0) if m=='C' else ((l.vox[b]>0)|(c.vox[b]>0)) if m=='E' else l.vox[b]>0
        r.update(surface=.01*len(s),actual_surface=.01*len(v),evidence=pred.score,actual_evidence=truth.score,
            tp=tp,n_pred=len(a),n_true=len(b),n_supported=inmap.sum(),precision=ratio(tp,len(a)),
            recall=ratio(tp,len(b)),supported_recall=ratio(tp,inmap.sum()),surface_iou=iou(s,v))
    return r

def category(names):
    code=np.zeros(max(names.keys())+2,int)
    for i,label in names.items():
        label=label.lower()
        for j,group in enumerate([['chair','sofa','table','bed','couch','desk','cabinet','shelf','stool'],
                                 ['wall'],['floor','carpet'],['door','entrance'],['ceiling']]):
            if any(x in label for x in group):
                code[i]=j+1;break
    return code

def lead_data(c,l,dist,sem,path,meta):
    cb,cs=c.ids();lb,ls=l.ids()
    first=c.vox[cs].astype(int)-1
    laser=l.vox[cs].astype(int)-1
    delta=first-laser
    label=np.concatenate(sem)
    rows=[]
    for j,key in enumerate(['other','furniture','wall','floor','door','ceiling','all']):
        use=(label==j) if j!=6 else np.ones(len(cs),bool)
        h=use&(laser>=0)&(delta>0)
        lead=delta[h];d=dist[first[h]]-dist[laser[h]]
        b=dict(**meta,kind=key,n=use.sum(),early=h.sum(),same=(use&(delta==0)).sum(),
               camera_first=(use&(laser>=0)&(delta<0)).sum(),missing=(use&(laser<0)).sum(),
               total_steps=lead.sum(),metres=d.sum())
        for n in [1,5,10,25,50,100]:b['lead'+str(n)]=(h&(delta>=n)).sum()
        if len(lead):b.update(mean=lead.mean(),median=np.median(lead),p25=np.percentile(lead,25),p75=np.percentile(lead,75),distance=d.mean())
        rows.append(b)
    np.savez_compressed(path/'lead.npz',step=first.astype('i2'),prior=laser.astype('i2'),category=label.astype('u1'))
    save(path,'lead',rows)
    return cb,cs,lb,ls

def coverage(meta,c,l,cg,lg,ev,t):
    cb,cs=c.ids();lb,ls=l.ids()
    lc=lb[c.bev[lb]>0];both=ls[c.vox[ls]>0]
    occ,_=lg.cells(lc,2);co,_=cg.cells(lc,2)
    a,b=occ[:,0]>0,co[:,0]>0
    e,v=evidence_at(both,ev,0)
    return dict(**meta,t=t,laser=.0025*len(lb),camera=.0025*len(cb),both=.0025*len(lc),
        laser_only=.0025*(len(lb)-len(lc)),camera_only=.0025*(len(cb)-len(lc)),
        sl=.01*len(ls),sc=.01*len(cs),overlap=.01*len(both),
        sl_only=.01*(len(ls)-len(both)),sc_only=.01*(len(cs)-len(both)),
        weak=.01*np.sum((e<.8)&v),strong=.01*np.sum((e>=.8)&v),unmodeled=.01*np.sum(~v),
        occupied_iou=ratio((a&b).sum(),(a|b).sum()),contradiction=ratio((a!=b).sum(),len(lc)),
        laser_navigable=.0025*len(lg.navigable(lb)))

def paths(d,poses):
    ref=Grid()
    return [ref.observe(frame,p,j)[0] for j,(frame,p) in enumerate(zip(d,poses))]

def query(cg,lg,poses,ev,method,timers):
    start=clock()
    views=[forecast(cg,lg,p,method) for p in poses]
    timers[method].append((clock()-start)/len(views))
    return views

def diagnostics(i,smoke=False):
    path=TMP/('smoke' if smoke else str(i))
    if (path/'done.json').exists() and not smoke and read(path/'done.json').get('beams')==len(BEAMS[3]):return
    t0=clock()
    common,tr,actions=traj(i)
    meta=dict(task=i,scene=M[i]['scene_name'],split=M[i]['split'])
    P=np.load(path/'p.npy');D=np.load(path/'d.npy',mmap_mode='r')
    LAB=np.load(path/'sem.npy',mmap_mode='r')
    lab=category(annotation_ids(F['episodes'][i]))
    R=np.load(path/'laser.npz'); E=np.load(path/'ev.npz');A=np.load(path/'actions.npz')
    reference=paths(D,P) # isolated evaluation stream, indexed only after a forecast
    cg=Grid();lg=Grid();c=First();l=First()
    ev=np.zeros(8000000,'f')
    pred=[];ac=[];curve=[];fr=[];classes=[];selected=[];timers=collections.defaultdict(list)
    dist=np.array([x['distance_m'] for x in tr])
    branch={b['step'] for b in BR if b['task']==i}
    track=-1
    for t,p in enumerate(P):
        st=clock()
        o,x,h=S.rays(R['arr_'+str(t)],t,p)
        timers['cloud'].append(clock()-st)
        aa,_,vv=lg.update(o,x,h,t,p[2,3])
        l.update(aa,vv,t)
        now,_=cg.observe(D[t],p,t)
        ids=c.update(now.bev,now.hit,t)
        v,ii=np.unique(now.hit,return_index=True)
        gt=LAB[t].ravel()[ii[np.searchsorted(v,ids)]]
        classes.append(lab[np.clip(gt,0,len(lab)-1)])
        delta=E[str(t)]
        ev[delta[0]]=delta[1].view('f')
        if t in (0,11,24,49,99,199,299,399,len(P)-1):curve.append(coverage(meta,c,l,cg,lg,ev,t))
        def score(views,ps,m):
            return combine(views,ps,ev,p[2,3],2 if m in 'AB' else 3)
        if t%25==0 or t in (1,5,12,15):
            horizons=[h for h in HORIZONS if t+h<len(P)]
            if horizons:
                future=P[t+1:t+max(horizons)+1]
                forecasts={m:query(cg,lg,future,ev,m,timers) for m in METHODS}
                for n in horizons:
                    q=P[t+n]
                    turn=np.arccos(np.clip(p[:2,0]@q[:2,0],-1,1))
                    move=dist[t+n]-dist[t]
                    motion='turn' if move<.01 and turn>.1 else 'stalled' if move<.01 else 'straight' if not any(a in (2,3) for a in actions[t:t+n]) else 'mixed'
                    sem=LAB[t+n].ravel()
                    cats=lab[np.clip(sem,0,len(lab)-1)]
                    context='door' if np.mean(cats==4)>.03 else 'furniture' if np.mean(cats==1)>.15 else 'open' if np.median(D[t+n])>3 else 'enclosed'
                    for k in ['end','path']:
                        sl=slice(n-1,n) if k=='end' else slice(0,n)
                        ps=future[sl]
                        truth=score(reference[t+1:t+1+n][sl],ps,'D')
                        for m,views in forecasts.items():
                            estimate=score(views[sl],ps,m)
                            row=compare(dict(**meta,t=t,H=n,mode=k,motion=motion,context=context),c,l,m,estimate,truth)
                            if k=='end':
                                v0=views[n-1]
                                # Compare hit depth on matched sampled rays. 2D is horizontal-center approximation.
                                z=D[t+n].ravel() if m not in 'AB' else np.repeat(D[t+n][60],2)
                                valid=(z>.5)&(z<5)&(v0.hit>=0)
                                row['occlusion_fp']=int(((v0.depth>z+.15)&valid).sum())
                                row['occlusion_n']=int(valid.sum())
                                row['short_hit']=int(((v0.depth<z-.15)&valid).sum())
                            pred.append(row)
            for a,q in enumerate(action_poses(p)):
                forecasts={m:query(cg,lg,[q],ev,m,timers) for m in METHODS}
                b=A[f'p{t}_{a}'];d=A[f'd{t}_{a}']
                truth=score([ground.observe(d,b,t)[0]],[b],'D')
                for m,view in forecasts.items():
                    ac.append(compare(dict(**meta,t=t,candidate=a,collision=bool(A[f'c{t}_{a}']),
                        pose_error=np.linalg.norm(b[:3,3]-q[:3,3])),c,l,m,score(view,[q],m),truth))
        dec=tr[t].get('decision')
        if not dec:continue
        chosen=dec['chosen'];new=track!=chosen['track_id'];track=chosen['track_id']
        if not new and t not in branch:continue
        points=dec['selection']['candidate_xy']
        start=clock()
        for j,goal in enumerate(points):
            if j!=chosen['index_base'] and t not in branch:continue
            ps=approach(p,goal)
            for m in METHODS:
                views=query(cg,lg,ps,ev,m,timers)
                for k in ('end','path'):
                    u=score(views[-1:],ps[-1:],m) if k=='end' else score(views,ps,m)
                    area,surface=u.new(c)
                    rec=dict(**meta,t=t,candidate=j,method=m,mode=k,area=len(area)*.0025,surface=len(surface)*.01,
                        support=u.support,evidence=u.score,V=dec['selection']['candidate_value'][j],steps=len(ps))
                    if new and j==chosen['index_base'] and k=='path':selected.append(rec)
                    if t in branch:fr.append(rec)
        if t in branch:timers['all_candidates'].append(clock()-start)
        if t in branch and not smoke:
            for j,s in enumerate(BR):
                if s['task']!=i or s['step']!=t:continue
                with np.load(path/f'branch{j}.npz') as b:bs=b['p'];bd=b['d']
                refs=[ground.observe(d,pose,t)[0] for d,pose in zip(bd,bs)]
                for k in ('end','path'):
                    u=score(refs[-1:],bs[-1:],'D') if k=='end' else score(refs,bs,'D')
                    area,surface=u.new(c)
                    for r in fr:
                        if r['t']==t and r['candidate']==s['index'] and r['mode']==k:
                            r.update(actual=len(area)*.0025,actual_surface=len(surface)*.01,actual_evidence=u.score,branch=j,
                                goal_error=np.linalg.norm(bs[-1,:2,3]-points[s['index']]),actual_steps=len(bs))
    lead_data(c,l,dist,classes,path,meta)
    for key,tab in [('queries',pred),('coverage',curve),('actions',ac),('frontiers',fr),('selected',selected)]:
        if tab:save(path,key,tab)
    for key,grid in [('lidar',lg),('rgbd',cg)]:
        timers[key+'_bev'],timers[key+'_voxel']=np.array(grid.times).T
    np.savez_compressed(path/'timings.npz',**timers)
    summary=dict(**meta,beams=len(BEAMS[3]),n=len(P),seconds=(clock()-t0)/1000,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (path/'done.json').write_text(json.dumps(summary))
    print('MAP',summary,flush=True)
def run(i):
    global ground
    ground=Grid()
    diagnostics(i,i<0)
if __name__=='__main__':
    if 'smoke' in sys.argv:
        ground=Grid()
        diagnostics(0,True)
    else:
        with ProcessPoolExecutor(4) as exe:list(exe.map(run,sorted(tasks())))
