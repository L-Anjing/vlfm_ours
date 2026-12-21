from history import *
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,time
from vlfm.lidar_b.lookahead import C
from dataclasses import asdict
def group(i):
    order=sys.argv[2] if len(sys.argv)>2 else 'ABHCDEFGI'
    log=base/f'task{i}.log'
    with log.open('a') as f:
        rc=subprocess.call(['bash','scripts/run_lidar_v22b.sh','live',str(i),'formal',order],stdout=f,stderr=subprocess.STDOUT)
    print('EXIT',i,rc,flush=True)
def freeze():
    meta=dict(seed=100,settings=asdict(C),source=sha(ROOT/'results/lidar_v22a/manifest.json'),groups=['original','continuous','local_area','raycast','bounded','bamos','lidar_binary','lidar_bamos','geometry'],budget=500,
        primary_video=[3,24,0],video_tasks=sorted(tasks()),tasks=read(ROOT/'results/lidar_v22a/manifest.json')['trajectories'],
        lidar=asdict(S.c),preflight='smoke2',formula='semantic + bounded positive bonus - gated repeat penalty',
        counterfactual='first change in E vs B, D vs B, H vs E, G vs E at least 50 steps before budget per scene, up to 3 scenes per contrast',
        hashes={str(p.relative_to(ROOT)):sha(p) for p in [*sorted((ROOT/'vlfm/lidar_b').glob('*.py')),Path(__file__).parent/'live.py',Path(__file__).parent/'records.py']})
    target=dest/'manifest.json'
    if not target.exists():target.write_text(json.dumps(meta,indent=2))
    assert read(target)==json.loads(json.dumps(meta))
if __name__=='__main__':
    freeze()
    ids=[3,24,0,6,9,12,15,27,4,1,7,10,13,16,25,26,28,29]
    if len(sys.argv)>3:ids=list(map(int,sys.argv[3:]))
    with ThreadPoolExecutor(int(sys.argv[1])) as ex:list(ex.map(group,ids))
