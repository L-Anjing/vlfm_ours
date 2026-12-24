"""Export real single replays + log-rendered multi replays + prioritized comparisons."""
import base64,csv,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'results/predictive_v23';BASE=ROOT/'runtime/predictive_v23/formal';OUT=DEST/'MP4'
SINGLE=OUT/'single';MULTI=OUT/'multi';COMP=OUT/'comparisons'
for d in (SINGLE,MULTI,COMP): d.mkdir(parents=True,exist_ok=True)
W,H,FPS=960,540,8
cv2.setNumThreads(1)

def resolve_ffmpeg():
    c=[]
    for k in ('PREDICTIVE_V23_FFMPEG','FFMPEG'):
        if os.environ.get(k): c.append(os.environ[k])
    c += [shutil.which('ffmpeg'),'/usr/bin/ffmpeg','/usr/local/bin/ffmpeg']
    for base in sorted(Path('/home').glob('*/miniforge3/envs/*/bin/ffmpeg')):
        c.append(str(base))
    try:
        import imageio_ffmpeg; c.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception: pass
    for x in c:
        if x and Path(x).is_file() and os.access(x,os.X_OK): return str(x)
    raise FileNotFoundError('ffmpeg not found')
FFMPEG=resolve_ffmpeg()

def rows(p):
    p=Path(p); return [json.loads(x) for x in p.open()] if p.exists() else []

def label(img,txt,x,y,s=.5,c=(240,240,240),th=1):
    cv2.putText(img,str(txt)[:110],(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,float(s),c,int(th),cv2.LINE_AA)

def enc(path,n_frames,iter_frames):
    path.parent.mkdir(parents=True,exist_ok=True)
    cmd=[FFMPEG,'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}',
         '-r',str(FPS),'-i','-','-c:v','libx264','-preset','veryfast','-crf','24',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    n=0
    for fr in iter_frames:
        if fr.shape[:2]!=(H,W): fr=cv2.resize(fr,(W,H))
        p.stdin.write(np.ascontiguousarray(fr,dtype=np.uint8).tobytes()); n+=1
    p.stdin.close(); rc=p.wait()
    if rc!=0: raise RuntimeError(f'ffmpeg encode failed {path} rc={rc}')
    cap=cv2.VideoCapture(str(path)); dec=0
    while True:
        ok,_=cap.read()
        if not ok: break
        dec+=1
    cap.release()
    assert dec==n_frames,(path,n_frames,dec)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def single_path(method,task):
    return BASE/f'single_{method}_{int(task)}'/'replay.mp4'

def read_single_frame(cap,fallback):
    ok,fr=cap.read()
    if ok: return cv2.resize(fr,(W,H))
    return fallback

def multi_frames(method,task):
    p=BASE/f'multi_{method}_{int(task)}'
    done=json.loads((p/'done.json').read_text());gt=json.loads((p/'gt.json').read_text())
    sv=rows(p/'search_v2.jsonl');co=rows(p/'common_observation.jsonl')
    gt_report=gt.get('first',{}).get('report',{})
    trail=[];last=None
    for t,r in enumerate(sv):
        c=co[t] if t<len(co) else {}
        canvas=np.full((H,W,3),24,np.uint8)
        # 8x8 genuine RGB samples retained by the online common observer.
        try:
            raw=np.frombuffer(base64.b64decode(c.get('rgb_samples') or ''),'B').reshape(8,8,3)[:,:,::-1]
            thumb=cv2.resize(raw,(320,240),interpolation=cv2.INTER_NEAREST)
            canvas[40:280,12:332]=thumb
        except Exception: pass
        label(canvas,'8x8 retained RGB samples',12,36,.45,(170,220,170))
        # BEV from poses/candidates/instance reports (logged, no simulator rerun).
        bev=np.full((400,560,3),38,np.uint8)
        xy=r.get('pose',[0,0,0]);trail.append((xy[0],xy[1]))
        xs=[p0[0] for p0 in trail];ys=[p0[1] for p0 in trail]
        cx,cy=float(np.mean(xs)),float(np.mean(ys));scale=18.0
        def px(q): return int(280+scale*(q[0]-cx)),int(200-scale*(q[1]-cy))
        cv2.rectangle(bev,(0,0),(559,399),(70,70,70),1)
        d=r.get('decision') or {}
        for cand in (d.get('selection',{}) or {}).get('candidate_xy',[]) or []:
            cv2.circle(bev,px(cand),4,(50,140,250),1,cv2.LINE_AA)
        for s in r.get('instance_status',[]) or []:
            if s.get('position_mean') is not None:
                q=s['position_mean'];cl=(0,200,255) if s.get('reported') else (80,230,80)
                cv2.circle(bev,px(q),5,cl,2,cv2.LINE_AA)
        for a,b in zip(trail[:-1],trail[1:]): cv2.line(bev,px(a),px(b),(230,220,60),1,cv2.LINE_AA)
        cv2.circle(bev,px(xy),6,(40,40,240),-1)
        canvas[40:440,336:896]=bev
        unique_gt=sum(1 for s in gt_report.values() if s<=t)
        rep=r.get('reported_total',0)
        label(canvas,f'{method}  MULTI  task {int(task):02d}  step {t:03d}/{len(sv)-1:03d}',12,22,.62)
        label(canvas,f'action {r.get("action")}   reports {rep}   GT unique {unique_gt}/{gt.get("n")}',12,310,.5)
        label(canvas,f'pose ({xy[0]:.2f},{xy[1]:.2f})  frontier decisions {(d.get("counts") or {}).get("frontier_decisions",0)}',12,335,.46)
        label(canvas,'LOG REPLAY: retained poses/search_v2/instance_reports + 8x8 RGB samples (no Habitat rerun)',12,520,.42,(160,180,190))
        last=canvas
        yield canvas
    if last is None:
        yield np.full((H,W,3),24,np.uint8)

def single_frames(method,task,b2_crop=False):
    if method=='N3-B2':
        src=ROOT/'results/nav_backend_n3b2/MP4/comparisons'/f'task_{int(task):02d}_compare_N3B_N3B2.mp4'
        cap=cv2.VideoCapture(str(src))
        last=np.full((H,W,3),24,np.uint8)
        while True:
            ok,fr=cap.read()
            if not ok: break
            # right-side N3-B2 panel from the retained synchronized comparison
            panel=fr[0:540,960:1920]
            last=cv2.resize(panel,(W,H))
            yield last
        cap.release()
        return
    cap=cv2.VideoCapture(str(single_path(method,task)))
    last=np.full((H,W,3),24,np.uint8)
    while True:
        ok,fr=cap.read()
        if not ok: break
        last=cv2.resize(fr,(W,H))
        yield last
    cap.release()

def count_frames(method,task):
    if method=='N3-B2':
        src=ROOT/'results/nav_backend_n3b2/MP4/comparisons'/f'task_{int(task):02d}_compare_N3B_N3B2.mp4'
    else:
        src=single_path(method,task)
    cap=cv2.VideoCapture(str(src))
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    cap.release(); return max(1,n)

def compose_frames(a_iter,b_iter):
    a=b=None;done_a=done_b=False;last_a=last_b=None
    while not (done_a and done_b):
        if not done_a:
            try: a=next(a_iter); last_a=a
            except StopIteration: done_a=True
        if not done_b:
            try: b=next(b_iter); last_b=b
            except StopIteration: done_b=True
        if a is None: a=last_a if last_a is not None else np.full((H,W,3),24,np.uint8)
        if b is None: b=last_b if last_b is not None else np.full((H,W,3),24,np.uint8)
        if last_a is None or last_b is None: break
        yield a,b

def transcode_single(method,task):
    out=SINGLE/f'{method}_{int(task):02d}.mp4'
    src=single_path(method,task)
    assert src.exists() and src.stat().st_size>1000,src
    tmp=out.with_suffix('.tmp.mp4')
    cmd=[FFMPEG,'-y','-v','error','-i',str(src),'-vf',f'scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2',
         '-c:v','libx264','-preset','veryfast','-crf','24','-pix_fmt','yuv420p','-an','-movflags','+faststart',str(tmp)]
    subprocess.run(cmd,check=True); tmp.replace(out)
    cap=cv2.VideoCapture(str(out));n=0
    while True:
        ok,_=cap.read()
        if not ok: break
        n+=1
    cap.release(); assert n>0
    return out,n,hashlib.sha256(out.read_bytes()).hexdigest()

def render_multi(method,task):
    out=MULTI/f'{method}_{int(task):02d}.mp4'
    p=BASE/f'multi_{method}_{int(task)}'
    n=len(rows(p/'search_v2.jsonl'))
    sha=enc(out,n,multi_frames(method,task))
    return out,n,sha

def render_compare(name,ma,ta,mb,tb,it_a,it_b,meta):
    out=COMP/f'{name}.mp4'
    WW,HH=W*2,H+34
    out.parent.mkdir(parents=True,exist_ok=True)
    cmd=[FFMPEG,'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{WW}x{HH}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','veryfast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    n=0
    for a,b in compose_frames(it_a,it_b):
        canvas=np.full((HH,WW,3),16,np.uint8)
        canvas[34:34+H,0:W]=a;canvas[34:34+H,W:2*W]=b
        label(canvas,f'{ma} task {int(ta):02d}  (LEFT)',10,23,.55,(240,240,240))
        label(canvas,f'{mb} task {int(tb):02d}  (RIGHT)',W+10,23,.55,(240,240,240))
        proc.stdin.write(np.ascontiguousarray(canvas,dtype=np.uint8).tobytes()); n+=1
    proc.stdin.close(); rc=proc.wait()
    if rc!=0 or n==0: raise RuntimeError(f'comparison encode failed {name} rc={rc} n={n}')
    cap=cv2.VideoCapture(str(out));dec=0
    while True:
        ok,_=cap.read()
        if not ok: break
        dec+=1
    cap.release(); assert dec==n,(dec,n)
    return out,n,hashlib.sha256(out.read_bytes()).hexdigest()

def load_eps():
    p=DEST/'episodes.csv'
    if not p.exists(): return []
    return list(csv.DictReader(p.open()))

def fl(x,default=None):
    try: return float(x)
    except Exception: return default

def select_single_rep(eps):
    out=[]
    by={}
    for r in eps:
        if r.get('mode')!='single': continue
        by.setdefault(r['method'],[]).append(r)
    for m in ['D','E','F','G','H']:
        rs=by.get(m,[])
        if not rs: continue
        best=max(rs,key=lambda r:(fl(r.get('success'),0),fl(r.get('spl'),0),-fl(r.get('steps'),999)))
        worst=max(rs,key=lambda r:(-fl(r.get('success'),0),fl(r.get('steps'),0),-fl(r.get('spl'),0)))
        for r in [best,worst]:
            t=int(fl(r['task'])); 
            if t not in [x[1] for x in out if x[0]==m]: out.append((m,t))
    return out

def select_multi_rep(per_task):
    out=[];by={}
    for r in per_task:
        if r.get('method') in 'CEFGH': by.setdefault(r['method'],[]).append(r)
    for m in 'CEFGH':
        rs=by.get(m,[])
        if not rs: continue
        best=max(rs,key=lambda r:fl(r.get('unique_discoveries'),0))
        rep=max(rs,key=lambda r:fl(r.get('repeated_search_distance_m'),0))
        for r in [best,rep]:
            t=int(fl(r['task']));
            if t not in [x[1] for x in out if x[0]==m]: out.append((m,t))
    return out

def main():
    eps=load_eps(); per=[]
    if (DEST/'multi_per_task.csv').exists():
        for r in csv.DictReader((DEST/'multi_per_task.csv').open()): per.append(r)
    index=[]
    for m,t in select_single_rep(eps):
        if not single_path(m,t).exists(): continue
        out,n,sha=transcode_single(m,t)
        index.append(dict(category='single_real_replay',task=t,methods=m,video=str(out.relative_to(ROOT)),frames=n,fps=FPS,video_sha256=sha,decode_ok=True))
        print('SINGLE',m,t,n,flush=True)
    for m,t in select_multi_rep(per):
        out,n,sha=render_multi(m,t)
        index.append(dict(category='multi_log_replay',task=t,methods=m,video=str(out.relative_to(ROOT)),frames=n,fps=FPS,video_sha256=sha,decode_ok=True))
        print('MULTI',m,t,n,flush=True)
    # Prioritized comparisons (single: N3-B2 vs E/G, D vs E, E vs F, G vs H).
    single_pairs=[('N3-B2','E'),('N3-B2','G'),('D','E'),('E','F'),('G','H')]
    single_rows={(r['method'],int(fl(r['task']))):r for r in eps if r.get('mode')=='single'}
    # Add historical N3-B2 (C) single-goal reference rows.
    cpath=ROOT/'results/nav_backend_n3b2/episodes.csv'
    if cpath.exists():
        import csv as _csv
        for r in _csv.DictReader(cpath.open()):
            t=int(float(r['task']))
            single_rows[('N3-B2',t)]=dict(method='N3-B2',task=str(t),success=r.get('success'),spl=r.get('spl'),steps=r.get('steps'))
    for ma,mb in single_pairs:
        tasks=[4,7,8,18] if ma=='N3-B2' else sorted({int(fl(r['task'])) for r in eps if r.get('mode')=='single'})
        cand=[]
        for t in tasks:
            ra=single_rows.get((ma,t));rb=single_rows.get((mb,t))
            if not ra or not rb: continue
            if ma=='N3-B2' and not (ROOT/'results/nav_backend_n3b2/MP4/comparisons'/f'task_{t:02d}_compare_N3B_N3B2.mp4').exists(): continue
            if not single_path(mb,t).exists(): continue
            ds=(fl(rb.get('success'),0)-fl(ra.get('success'),0), fl(rb.get('spl'),0)-fl(ra.get('spl'),0))
            cand.append((ds,t))
        if not cand: continue
        up=sorted(cand,key=lambda x:(-x[0][0],-x[0][1]))
        down=sorted(cand,key=lambda x:(x[0][0],x[0][1]))
        picks=[]
        for label_,item in [('improve',up[0]),('degrade_or_longtail',down[-1])]:
            if item[1] not in [p[1] for p in picks]: picks.append((label_,item[1]))
        for cat,t in picks:
            out,n,sha=render_compare(f'single_compare_{ma}_vs_{mb}_task{t:02d}_{cat}',ma,t,mb,t,single_frames(ma,t),single_frames(mb,t),{})
            index.append(dict(category='single_compare',task=t,methods=f'{ma}+{mb}',video=str(out.relative_to(ROOT)),frames=n,fps=FPS,video_sha256=sha,decode_ok=True,note=cat))
            print('CMP_SINGLE',ma,mb,t,cat,n,flush=True)
    # Multi comparisons C vs E/G, E vs F, G vs H.
    for ma,mb in [('C','E'),('C','G'),('E','F'),('G','H')]:
        rows_a={int(fl(r['task'])):r for r in per if r.get('method')==ma}
        rows_b={int(fl(r['task'])):r for r in per if r.get('method')==mb}
        common=sorted(set(rows_a)&set(rows_b))
        if not common: continue
        scored=[]
        for t in common:
            a,b=rows_a[t],rows_b[t]
            d=(fl(b.get('unique_discoveries'),0)-fl(a.get('unique_discoveries'),0),fl(b.get('recall'),0)-fl(a.get('recall'),0))
            scored.append((d,t))
        up=sorted(scored,key=lambda x:(-x[0][0],-x[0][1]))[0]
        down=sorted(scored,key=lambda x:(x[0][0],x[0][1]))[-1]
        picks=[('improve',up[1])]
        if down[1]!=up[1]: picks.append(('degrade_or_longtail',down[1]))
        for cat,t in picks:
            out,n,sha=render_compare(f'multi_compare_{ma}_vs_{mb}_task{t:02d}_{cat}',ma,t,mb,t,multi_frames(ma,t),multi_frames(mb,t),{})
            index.append(dict(category='multi_compare',task=t,methods=f'{ma}+{mb}',video=str(out.relative_to(ROOT)),frames=n,fps=FPS,video_sha256=sha,decode_ok=True,note=cat))
            print('CMP_MULTI',ma,mb,t,cat,n,flush=True)
    if index:
        fields=sorted(set().union(*(r.keys() for r in index)))
        with (DEST/'video_index.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(index)
    print('VIDEOS',len(index),flush=True)

if __name__=='__main__': main()
