"""Post hoc intervention only. Associate reports by past GT verification, never feed results back."""
from replay import *
import cv2
from analyze import gt,historical,save,pd
from vlfm.vlm.blip2itm import BLIP2ITMClient

def mask_control(mask,avoid,rng):
    y,x=np.nonzero(mask)
    y-=min(y);x-=min(x)
    for _ in range(200):
        v=y+rng.integers(0,480-max(y));u=x+rng.integers(0,640-max(x))
        if not avoid[v,u].any():
            ctrl=np.zeros_like(mask);ctrl[v,u]=True
            return ctrl

def effect(arrays,delta):
    out=[]
    for raw in arrays:
        v=raw[:,0].astype(float)+raw[:,1]*delta
        out.append(float(np.median(v[v>0])) if (v>0).any() else -1.)
    return out
def main():
    r=OfflineRenderer(yaml.safe_load((OLD/'multi_main/M0_s0/hydra/.hydra/config.yaml').read_text()))
    model=BLIP2ITMClient(port=12182)
    prompt='Seems like there is a chair ahead.'
    stats=[];diag=[];seen=[]
    for g,i,d,e in multi():
        if g!='M0':continue
        new=OUT/d.parent.name/d.name.replace('M0','Replay')
        repeat=rows(new,'search_v2',e)
        trace=rows(d,'search_v2',e)
        common=rows(d,'common_observation',e)
        assert [v['action'] for v in repeat]==e['actions']
        assert all(x['pose']==y['pose'] for x,y in zip(trace,repeat))
        ep=F['episodes'][i];allids=[int(v['object_id']) for v in F['goals_by_category'][Path(ep['scene_id']).name+'_chair']]
        reports=historical(d,i)['verified_reports']
        ys=heights(r,ep,common,e['actions'])
        fs=gt(g,i)['frames']
        last=-20
        for t,row in enumerate(repeat):
            a=row.get('decision')
            if not a:continue
            s=a['diagnostic']
            reported={v['gt_instance_id'] for v in reports if v['outcome']=='true' and v['step']<t}
            target=[v for v in fs[t]['items'] if v['k'] in reported and v['pix']>=25]
            diag.append(dict(task=i,t=t,confidence=s['conf'],support=s['support'],cosine=s['cosine'],
                visible=len(target),pixels=sum(v['pix'] for v in target),aligned=fs[t]['aligned']))
            if not target or t%5 or t-last<15 or len(a['selection']['candidate_xy'])<2:continue
            obs,ok,_,_=render(r,ep,common[t],ys)
            if not ok:continue
            sem=obs['semantic_eval'];rgb=obs['rgb_eval'][:,:,:3].copy()
            rng=np.random.default_rng([100,i,t])
            # Both an online associated box proxy and an independent oracle surface mask.
            reported_ids={v['instance_id'] for v in reports if v['step']<t}
            box=np.zeros_like(sem,bool)
            for det in fs[t]['dets']:
                if det['instance'] in reported_ids:
                    x,y,x2,y2=np.rint(det['box']).astype(int)
                    box[max(0,y):y2,max(0,x):x2]=True
            masks={'oracle':np.isin(sem,list(reported)),'box':box}
            blurred=cv2.GaussianBlur(rgb,(51,51),15)
            def score(m):return model.cosine(np.where(m[...,None],blurred,rgb),prompt)
            original=model.cosine(rgb,prompt)
            file=next(new.glob(f"patch_*_{t}_{e['episode_id']}.npz"))
            with np.load(file) as f:arrays=[f[k] for k in f.files]
            original_v=effect(arrays,0)
            if not np.allclose(original_v,a['selection']['candidate_value'],atol=2e-6):continue
            for kind,mask in masks.items():
                if mask.sum()<100:continue
                ctrl=mask_control(mask,np.isin(sem,allids)|mask,rng)
                if ctrl is None:continue
                b=score(mask);c=score(ctrl)
                post=effect(arrays,b-original);cm=effect(arrays,c-original)
                stats.append(dict(task=i,scene=M[i]['scene_name'],split=M[i]['split'],t=t,mask=kind,
                    pixels=int(mask.sum()),n=len(target),original=original,online=s['cosine'],masked=b,control=c,
                    delta=original-b,adjusted=c-b,rank_change=int(np.argmax(post)!=np.argmax(original_v)),
                    control_change=int(np.argmax(cm)!=np.argmax(original_v)),change_V=max(original_v)-max(post),
                    other_visible=any(v['k'] not in reported and v['pix']>=25 for v in fs[t]['items'])))
                last=t
        print('MASKS',i,len(stats),flush=True)
    r.close()
    (OUT/'confidence.json.gz').write_bytes(gzip.compress(json.dumps(diag).encode()))
    save(pd.DataFrame(stats),'mask_frames',True)
if __name__=='__main__':main()
