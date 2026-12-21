import capture as c
from capture import *
import pandas as pd
base=ROOT/'runtime/lidar_v22b'
dest=ROOT/'results/lidar_v22b'
if __name__=='__main__':
    c.TMP=base/'capture'
    a=read(ROOT/'results/lidar_v22a/manifest.json')
    for x in ['search_v2','search_v21','lidar_v22a']:
        p=ROOT/'archives'/(x+'.zip')
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
        assert sha(p)==(a['hashes'][str(p.relative_to(ROOT))] if x!='lidar_v22a' else '9e4cd347d8e15307a65fcb031fa815fda60c61f1bc21d88a872c2a29dd5ccb79')
    stats=[]
    for i,(d,e) in sorted(tasks().items()):
        ep=F['episodes'][i]
        m=next(x for x in a['trajectories'] if x['task']==i)
        assert m['actions']==e['actions']
        for k in ['start_position','start_rotation']: assert ep[k]==m[k]
        with zipfile.ZipFile(ROOT/'archives/search_v2.zip') as z:
            for file in ['episodes','common_observation','search_v2','detection_reports_eval']:
                p=d/(file+'.jsonl')
                if p.exists():assert p.read_bytes()==z.read(str(p.relative_to(ROOT)))
        _,trace,_=traj(i)
        dec=[r['decision'] for r in trace if r.get('decision')]
        reselect=[v['selection']['candidate_value'] for v in dec if not v['chosen']['hold_used']]
        stats.append(dict(task=i,n=len(trace),dec=len(dec),reselect=len(reselect),multi=sum(len(v)>1 for v in reselect),
            competitive=sum(len(v)>1 and v[1]>=0 and v[0]-v[1]<=.01 for v in reselect),stop=trace[-1]['action']==0,
            last_count=len(trace[-1].get('decision',{}).get('selection',{}).get('candidate_xy',[]))))
    x=pd.DataFrame(stats);print(x);print(x.sum());x.to_csv(base/'audit.csv',index=False)
    print(pd.read_csv(ART/'diagnosis.csv',na_values='UNKNOWN').query("method=='M0' and split=='main'")[['id','visible','opportunity','detected','reported']].count())
    for i in sorted(tasks()):c.capture(i)
