from navdata import *
from replay3 import replay
from offline_verify import OfflineRenderer,verify_detection_reports
import time
def check(g,i):
    d=path(g,i)
    if not (d/'complete').exists():return
    done=d/'verification.json'
    if not done.exists():
        renderer=OfflineRenderer(cfg)
        try:rr=verify_detection_reports(d,fixturedata,renderer)
        finally:renderer.close()
        hit=[int(x['frame_id']) for x in rr if x.get('hit')]
        doc=dict(task=i,backend=g,detection_frames=len(rr),hit_steps=hit,first_verified_step=min(hit,default=None),
            aligned_frames=sum(1 for x in rr if x.get('aligned')),unknown_frames=sum(1 for x in rr if x.get('unknown')),
            rows=[dict(frame_id=int(x['frame_id']),aligned=bool(x['aligned']),hit=bool(x.get('hit')),unknown=bool(x.get('unknown'))) for x in rr])
        done.write_text(json.dumps(doc))
    replay(g,i)
if __name__=='__main__':
    while True:
        for g in fresh:
            for i in tasks:check(g,i)
        if all(data(g,i).exists() for g in fresh for i in tasks):break
        time.sleep(10)
