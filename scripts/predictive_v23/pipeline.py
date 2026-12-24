import json,subprocess,time,hashlib,os,threading
lock=threading.Lock()
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R=Path.cwd();dest=R/'results/predictive_v23';base=R/'runtime/predictive_v23/formal';base.mkdir(exist_ok=True);(base/'logs').mkdir(exist_ok=True)
tasks=[0,1,4,7,8,11,12,14,17,18,20,21]
jobs=[('single',g,i) for g in 'EFGHD' for i in tasks]+[('multi',g,i) for g in 'CEFGH' for i in range(18)]
state=json.loads((dest/'progress.json').read_text()) if (dest/'progress.json').exists() else {};dest.mkdir(exist_ok=True)
def save():
    with lock:
        p=dest/'progress.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(p)
def run(job):
    mode,g,i=job;key=f'{mode}_{g}_{i}';out=base/key
    previous=state.get(key)
    if isinstance(previous,dict) and previous.get('status')=='completed' and (Path(previous['path'])/'COMPLETE').exists():return
    if (out/'COMPLETE').exists():state[key]=dict(status='completed',path=str(out));save();return
    for attempt in range(2):
        work=out if attempt==0 and not out.exists() else base/f'{key}_attempt_{attempt}_{int(time.time())}'
        state[key]='running';save()
        with (base/'logs'/f'{key}_{attempt}.log').open('w') as f:
            result=subprocess.run(['bash','scripts/run_predictive_v23.sh','run.py',mode,g,str(i),str(work),'500'],stdout=f,stderr=subprocess.STDOUT)
        if result.returncode==0:
            state[key]=dict(status='completed',path=str(work));save();return
        state[key]=dict(status='error',path=str(work),returncode=result.returncode);save()
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,jobs))
subprocess.run(['bash','scripts/run_predictive_v23.sh','post.py'],check=False)
(dest/'FINAL_STATUS.json').write_text(json.dumps(dict(jobs=state,finished=time.time(),evaluation='see post_status.json',videos='see video_index.csv'),indent=2))
