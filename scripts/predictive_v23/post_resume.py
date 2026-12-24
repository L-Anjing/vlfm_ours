"""Evaluate only newly resumed episodes; preserve existing 120 evaluated rows."""
import json,csv,subprocess,traceback,sys
from pathlib import Path
import numpy as np
R=Path.cwd();dest=R/'results/predictive_v23';base=R/'runtime/predictive_v23/formal'
state=json.loads((dest/'progress.json').read_text())
existing={}
if (dest/'episodes.csv').exists():
    for row in csv.DictReader((dest/'episodes.csv').open()):
        try: key=(row['mode'],row['method'],int(float(row['task'])))
        except Exception: continue
        existing[key]=row
errors=[]
for key,v in state.items():
    if not isinstance(v,dict) or v.get('status')!='completed': continue
    mode,g,task=key.split('_');task=int(task);k=(mode,g,task)
    p=Path(v['path'])
    if k in existing:
        continue  # completed/evaluated earlier; do not rerun
    row=dict(mode=mode,method=g,task=task)
    try:
        if mode=='single':
            e=json.loads((p/'episode.json').read_text());row.update(e)
            from navdata_b2 import cfg,fixturedata
            from offline_verify import OfflineRenderer,verify_detection_reports
            renderer=OfflineRenderer(cfg)
            try: verified=verify_detection_reports(p,fixturedata,renderer)
            finally: renderer.close()
            hits=[int(x['frame_id']) for x in verified if x.get('hit')]
            row['first_verified_step']=min(hits,default=None)
            row['discovery_auc']=0 if not hits else (500-min(hits))/500
            (p/'verification.json').write_text(json.dumps(verified,default=str))
        else:
            command="import sys;sys.path[:0]=['scripts/lidar_v22b','scripts/lidar_v22a','scripts/search_v21'];from verify import evaluate;from pathlib import Path;import json;p=Path(sys.argv[1]);(p/'gt.json').write_text(json.dumps(evaluate(p)))"
            result=subprocess.run(['/home/carl/miniforge3/envs/vlfm/bin/python','-c',command,str(p)],capture_output=True,text=True)
            (p/'evaluation.log').write_text(result.stdout+result.stderr)
            if result.returncode: raise RuntimeError('multi evaluation failed, see evaluation.log')
            row.update(json.loads((p/'gt.json').read_text()))
        existing[k]={ck:(json.dumps(v) if isinstance(v,(list,dict)) else v) for ck,v in row.items()}
        print('EVALUATED',key,flush=True)
    except Exception:
        errors.append(dict(job=key,stage='evaluation',traceback=traceback.format_exc()))
        print('EVAL_ERROR',key,traceback.format_exc(),flush=True)
rows=list(existing.values())
if rows:
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with (dest/'episodes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
summary=[];multi=[]
for mode in ['single','multi']:
    for method in sorted({r['method'] for r in rows if r['mode']==mode}):
        sel=[r for r in rows if r['mode']==mode and r['method']==method]
        out=dict(method=method,episodes=len(sel))
        for k in ['success','spl','discovery_auc','steps','collision_count','path_length_m']:
            vals=[]
            for r in sel:
                x=r.get(k)
                try: vals.append(float(x))
                except Exception: pass
            if vals: out[k]=float(np.mean(vals))
        (summary if mode=='single' else multi).append(out)
for name,data in [('metrics.csv',summary),('multi_metrics.csv',multi)]:
    if data:
        fields=sorted(set().union(*(r.keys() for r in data)))
        with (dest/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
prev=json.loads((dest/'post_status.json').read_text()) if (dest/'post_status.json').exists() else {}
prev_errors=[e for e in prev.get('errors',[]) if e.get('stage')!='evaluation']
(dest/'post_status.json').write_text(json.dumps(dict(errors=prev_errors+errors,evaluated=len(rows),videos=0),indent=2))
print('POST_RESUME evaluated rows',len(rows),'new errors',len(errors),flush=True)
