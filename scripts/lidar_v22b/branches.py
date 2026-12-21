"""Real single-intervention counterfactual. Selection is solely by task, prefix and decision index."""
from history import *
import sys,gc
def trials():
    for g,h in ['EB','DB','HE','GE']:
        seen=set()
        for i in sorted(tasks()):
            if len(seen)==3:break
            if M[i]['scene_name'] in seen:continue
            p=base/'formal'/f'{g}{i}'
            assert (p/'done.json').exists()
            for x in lines(p,'decisions'):
                if 'choices' not in x or x['t']>449 or x.get('recovered'):continue
                j=x['choices'][h]
                if j==x['chosen']:continue
                seen.add(M[i]['scene_name'])
                name=f"{g}{h}_{i}_{x['t']}"
                yield g,h,i,p,base/'counter'/name,dict(step=x['t'],index=j,xy=x['features'][j]['xy'])
                break
def generate():
    from live import run
    for g,h,i,p,q,z in trials():
        print('BRANCH',q.name,z,flush=True)
        run(i,g,q,z['step']+51,z)
        gc.collect()
        validate(p,q,z)
def validate(p,q,z):
    t=z['step']
    a,b=[lines(k,'decisions') for k in (p,q)]
    for u,v in zip(a[:t+1],b[:t+1]):
        for k in ['raw_hash','map_hash','vc_hash','pre_state','features','choices','last_value']:
            assert u.get(k)==v.get(k),(q.name,u['t'],k)
        if u['t']<t:
            for k in ['action','goal','state']:assert u.get(k)==v.get(k),(q.name,u['t'],k)
    assert b[t]['chosen']==z['index'] and a[t]['chosen']!=b[t]['chosen']
    for k in ['search_v2','common_observation']:
        a,b=[lines(r,k) for r in (p,q)]
        for u,v in zip(a[:t+1],b[:t+1]):
            for name in ['pose','instance_status','reported_total','new_cells','rgb_samples']:
                assert u.get(name)==v.get(name),(q.name,u.get('step'),name)
    print('PREFIX OK',q.name)
def summarize():
    detail=[];summary=[]
    for g,h,i,p,q,z in trials():
        validate(p,q,z)
        t=z['step']
        for n in (10,25,50):
            pair=[]
            for r in (p,q):
                gt=read(r/'gt.json');assert not gt['unknown']
                a=read(r/'done.json')['actions'][t:t+n]
                dec=lines(r,'decisions');w=dec[t+1:t+n+1]
                tr=lines(r,'search_v2')[t+1:t+n+1]
                selected=dec[t]['features'][dec[t]['chosen']]
                row=dict(gain=selected.get('gain'),actions=len(a),observations=len(w),area=sum(x['new_area'] for x in w),
                    distance=sum(gt['path'][t:t+n]),turns=a.count(2)+a.count(3),
                    repeated=sum(x['repeated_surface_voxels'] for x in tr)/max(sum(x['visible_surface_voxels'] for x in tr),1),
                    **{k:sum(t<j<=t+n for j in v.values()) for k,v in gt['first'].items()})
                pair.append(row)
                detail.append(dict(group=g+h,arm='actual' if r==p else 'override',i=i,t=t,H=n,**row))
            summary.append(dict(pair=g+'-'+h,task=i,t=t,H=n,**{k:pair[0][k]-pair[1][k] for k in pair[0] if k!='gain'}))
    pd.DataFrame(detail).to_csv(base/'counter_detail.csv',index=False)
    pd.DataFrame(summary).to_csv(dest/'counterfactual.csv',index=False)
if __name__=='__main__':
    if 'run' in sys.argv:generate()
    elif 'list' in sys.argv:print([x[4].name for x in trials()])
    else:summarize()
