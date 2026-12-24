"""Finite output-only evaluation and H264 video verification, resilient per episode."""
import json,csv,subprocess,hashlib,traceback,shutil,os,sys
from pathlib import Path
import numpy as np
def resolve_ffmpeg(argv=None):
    """Find an explicit ffmpeg executable; never require PATH to contain it."""
    cands=[]
    args=list(sys.argv[1:] if argv is None else argv)
    for j,a in enumerate(args):
        if a=='--ffmpeg' and j+1<len(args): cands.append(args[j+1])
        if a.startswith('--ffmpeg='): cands.append(a.split('=',1)[1])
    for envk in ('PREDICTIVE_V23_FFMPEG','FFMPEG'):
        if os.environ.get(envk): cands.append(os.environ[envk])
    cands += [shutil.which('ffmpeg'),'/usr/bin/ffmpeg','/usr/local/bin/ffmpeg']
    for base in sorted(Path('/home').glob('*/miniforge3/envs/*/bin/ffmpeg'))+sorted(Path('/home').glob('*/miniconda3/envs/*/bin/ffmpeg')):
        cands.append(str(base))
    try:
        import imageio_ffmpeg
        cands.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    for c in cands:
        if c and Path(c).is_file() and os.access(c,os.X_OK): return str(c)
    raise FileNotFoundError('ffmpeg executable not found; pass --ffmpeg PATH or set PREDICTIVE_V23_FFMPEG')
FFMPEG=resolve_ffmpeg()
R=Path.cwd();dest=R/'results/predictive_v23';state=json.loads((dest/'progress.json').read_text());episodes=[];videos=[];errors=[]
def write(name,rows):
    if not rows:return
    with (dest/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))));w.writeheader();w.writerows(rows)
for key,v in state.items():
    if not isinstance(v,dict) or v.get('status')!='completed':continue
    p=Path(v['path']);mode,g,task=key.split('_');row=dict(mode=mode,method=g,task=int(task))
    try:
        if mode=='single':
            e=json.loads((p/'episode.json').read_text());row.update(e)
            from navdata_b2 import cfg,fixturedata
            from offline_verify import OfflineRenderer,verify_detection_reports
            renderer=OfflineRenderer(cfg)
            try:verified=verify_detection_reports(p,fixturedata,renderer)
            finally:renderer.close()
            hits=[int(x['frame_id']) for x in verified if x.get('hit')]
            row['first_verified_step']=min(hits,default=None)
            row['discovery_auc']=0 if not hits else (500-min(hits))/500
            (p/'verification.json').write_text(json.dumps(verified,default=str))
        else:
            # Isolated import path prevents similarly named historical helpers colliding.
            command="import sys;sys.path[:0]=['scripts/lidar_v22b','scripts/lidar_v22a','scripts/search_v21'];from verify import evaluate;from pathlib import Path;import json;p=Path(sys.argv[1]);(p/'gt.json').write_text(json.dumps(evaluate(p)))"
            result=subprocess.run(['/home/carl/miniforge3/envs/vlfm/bin/python','-c',command,str(p)],capture_output=True,text=True)
            (p/'evaluation.log').write_text(result.stdout+result.stderr)
            if result.returncode:raise RuntimeError('multi evaluation failed, see evaluation.log')
            row.update(json.loads((p/'gt.json').read_text()))
        episodes.append({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    except Exception:errors.append(dict(job=key,stage='evaluation',traceback=traceback.format_exc()))
    try:
        target=dest/'MP4'/mode/f'{g}_{int(task):02d}.mp4';target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():src=p/('replay.mp4' if (mode=='single' and (p/'replay.mp4').exists() and (p/'replay.mp4').stat().st_size>1000) else 'visual.mp4')
        if src.stat().st_size<=1000: raise RuntimeError('no retained raw video frames')
        subprocess.run([FFMPEG,'-v','error','-i',str(src),'-c:v','libx264','-preset','fast','-crf','24','-pix_fmt','yuv420p','-threads','2',str(target)],check=True)
        subprocess.run([FFMPEG,'-v','error','-i',str(target),'-f','null','-'],check=True)
        videos.append(dict(job=key,path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    except Exception:errors.append(dict(job=key,stage='video',traceback=traceback.format_exc()))
write('episodes.csv',episodes);write('video_index.csv',videos)
(dest/'post_status.json').write_text(json.dumps(dict(errors=errors,evaluated=len(episodes),videos=len(videos)),indent=2))
# Compact summaries retain missing values instead of inventing unavailable metrics.
import collections
summary=[];multi=[]
for mode in ['single','multi']:
    for method in sorted({r['method'] for r in episodes if r['mode']==mode}):
        selected=[r for r in episodes if r['mode']==mode and r['method']==method]
        row=dict(method=method,episodes=len(selected))
        for k in ['success','spl','discovery_auc','steps','collision_count','path_length_m']:
            vals=[float(r[k]) for r in selected if r.get(k) is not None and isinstance(r.get(k),(float,int))]
            if vals:row[k]=float(np.mean(vals))
        (summary if mode=='single' else multi).append(row)
write('metrics.csv',summary);write('multi_metrics.csv',multi)
