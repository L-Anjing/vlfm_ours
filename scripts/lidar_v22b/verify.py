"""Offline, output-only instance evaluation. The live runner cannot import these results."""
from history import *
from replay import xyz,match_detection
from native import prefix
from analyze import meaningful
import time,sys
from collections import defaultdict

def evaluate(path):
    trial=read(path/'done.json')
    i=trial['i'];ep=F['episodes'][i]
    reachable=set(M[i]['reachable_target_ids'])
    goals=F['goals_by_category'][Path(ep['scene_id']).name+'_chair']
    targets=[int(x['object_id']) for x in goals]
    common=lines(path,'common_observation');trace=lines(path,'search_v2')
    docs={x['frame_id']:x for x in lines(path,'detection_reports_eval')}
    acts=trial['actions']
    assert len(common)==len(trace)==len(acts)
    first={k:{} for k in ['visible','exposure','detection','report']}
    events=[];invalid=[];surface_missing=[]
    rig=Rig(False,True)
    st,ok,collide,err=prefix(rig,ep,common,acts)
    end_state=rig.sim.get_agent(0).get_state()
    mask=np.zeros(max(targets)+1,dtype=bool);mask[targets]=True
    pathpoints=np.stack([s.position for s in st+[end_state]])
    lengths=np.linalg.norm(np.diff(pathpoints,axis=0)[:,[0,2]],axis=1)
    for t,(s,row) in enumerate(zip(st,common)):
        assert row['step']==t and trace[t]['action']==acts[t]
        frame=rig.obs(s)
        if not ok[t] or not check(row,frame):
            invalid.append(t);continue
        sem=frame['semantic'];depth=frame['depth']
        ob=dict(semantic_eval=sem,depth_eval=depth,rgb_eval=frame['rgb'])
        for det in docs.get(t,{}).get('detections',[]):
            outcome,k,_,why=match_detection(ob,det,targets,FX,FX)
            rid=det['report_id']
            if k in reachable:
                first['detection'].setdefault(k,t)
                if rid is not None:first['report'].setdefault(k,t)
            if rid is not None:events.append(dict(t=t,id=k,report=rid,status=outcome,reason=why))
        # Select relevant labels only; use V2.1 pixel sampling and gates on the full render.
        idx=np.flatnonzero(mask.take(sem,mode='clip')&(sem<len(mask)))
        if len(idx):
            labels=sem.ravel()[idx]
            for k in np.unique(labels):
                k=int(k)
                if k not in reachable or k in first['exposure']:continue
                pts=idx[labels==k];n=len(pts)
                if n>=25:first['visible'].setdefault(k,t)
                if n<400 or not trace[t]['detector_ok']:continue
                v,u=np.divmod(pts[np.linspace(0,n-1,min(384,n),dtype=int)],640)
                z=depth[v,u];cam=xyz(u,v,z)
                test=dict(pix=n,valid=float(((z>.5)&(z<5)).mean()),distance=float(np.median(np.linalg.norm(cam,axis=1))),
                    angle=float(np.median(np.degrees(np.arctan2(np.linalg.norm(cam[:,1:],axis=1),z)))))
                if meaningful(test):first['exposure'][k]=t
    rig.close()
    for z in lines(path,'instance_reports'):
        if not any(e['report']==z['report_id'] for e in events):
            events.append(dict(t=z['step'],id=None,report=z['report_id'],status='unknown',reason='unmatched'))
    rec=dict(first=first,reports=events,unknown=invalid,n=len(reachable),path=lengths.tolist(),
        max_pose_error=float(max(err)),collision_diff=int(np.sum(np.asarray(collide)!=trial['collision'])))
    return json.loads(json.dumps(rec))

def verify(p):
    if (p/'gt.json').exists():return
    tr=read(p/'done.json');i=tr['i']
    dig=hashlib.sha256(bytes(tr['actions']))
    for f in ('common_observation.jsonl','instance_reports.jsonl','detection_reports_eval.jsonl'):
        if (p/f).exists():dig.update((p/f).read_bytes())
    dig.update(bytes(int(a['detector_ok']) for a in lines(p,'search_v2')))
    ref=base/'verified'/(str(i)+'_'+dig.hexdigest()+'.json')
    if not ref.is_file():
        t=evaluate(p)
        ref.write_text(json.dumps(t))
    t=read(ref)
    if tr['method']=='A':
        x=pd.read_csv(ART/'diagnosis.csv',na_values='UNKNOWN').query('method=="M0" and task==@i')
        for name,k in [('visible','visible'),('opportunity','exposure'),('reported','report'),('detected','detection')]:
            old={str(int(r.id)):int(getattr(r,name)) for r in x.dropna(subset=[name]).itertuples()}
            if old!=t['first'][k]:print('DIFFERENCE',i,k,old,t['first'][k],flush=True)
    print('VERIFIED',p.name,len(t['first']['report']),len(t['unknown']),t['max_pose_error'],flush=True)
    tmp=p/'gt.part';tmp.write_text(json.dumps(t));tmp.replace(p/'gt.json')
if __name__=='__main__':
    (base/'verified').mkdir(exist_ok=True)
    while True:
        for p in sorted(base.glob('*/'+'*/done.json')):
            if p.parent.parent.name in ('formal','counter'):verify(p.parent)
        if 'watch' not in sys.argv or len(list(base.glob('formal/*/gt.json')))>=162:break
        time.sleep(10)
