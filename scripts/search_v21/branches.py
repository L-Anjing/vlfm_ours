"""Prospective sampling from logged prefix state; no post-decision filtering."""
from analyze import *
def choose():
    specs=[]
    for g,i,d,e in multi():
        if g!='M0' or M[i]['split']!='main' or i%3:continue
        data=gt(g,i)
        for r,f in zip(rows(d,'search_v2',e),data['frames']):
            a=r.get('decision')
            if not a or not f['aligned'] or a['hold_preview']['held'] or r['step']<12:continue
            pts=np.array(a['selection']['candidate_xy'])
            near=int(np.argmin(np.linalg.norm(pts-r['pose'][:2],axis=1)))
            if len(pts)<2 or near==0:continue
            support=[(v,j) for j,v in enumerate(f.get('local',[])) if v is not None]
            cand=dict(original=a['chosen']['index_base'],semantic=0,nearest=near)
            if len(support)>=2:cand['lowE']=min(support)[1]
            for j in sorted(set(cand.values())):
                specs.append(dict(task=i,shard=int(d.name.split('_s')[1]),step=r['step'],point=pts[j].tolist(),
                    index=j,roles=[k for k,v in cand.items() if v==j],V=a['selection']['candidate_value'][j],
                    reported=r['reported_total'],local_E=f['local'][j]))
            break
    return sorted(specs,key=lambda x:(x['task'],x['index']))
def launch():
    p=OUT/'branches.json'
    if not p.exists():p.write_text(json.dumps(choose(),indent=2))
    specs=read(p)
    for j,s in enumerate(specs):
        trial('multi_main','Branch'+str(j),s['shard'],s)
def compare():
    result=[]
    for j,s in enumerate(read(OUT/'branches.json')):
        i=s['task'];t=s['step'];g='Branch'+str(j)
        d=OUT/'multi_main'/(g+'_s'+str(s['shard']))
        orig=OLD/'multi_main'/('M0_s'+str(s['shard']))
        a,b=[lines(z,'search_v2') for z in [orig,d]]
        prefix=all(a[k]['action']==b[k]['action'] and a[k]['pose']==b[k]['pose'] and a[k]['instance_status']==b[k]['instance_status'] and
            a[k]['last_goal']==b[k]['last_goal'] for k in range(t))
        rgb=[lines(z,'common_observation') for z in [orig,d]]
        prefix=prefix and all(rgb[0][k]['rgb_samples']==rgb[1][k]['rgb_samples'] for k in range(t+1))
        assert prefix and np.allclose(s['point'],b[t]['decision']['chosen']['xy'],atol=.0001)
        if 'original' in s['roles']:
            assert all(x['action']==y['action'] and x['pose']==y['pose'] for x,y in zip(a,b))
            assert all(x['rgb_samples']==y['rgb_samples'] for x,y in zip(*rgb))
        fs=gt(g,i)['frames']
        def sets(h):
            return [set(v['k'] for f in h for v in f['items'] if v['pix']>=25),
                    set(v['k'] for f in h for v in f['items'] if v['det']),
                    set(v['id'] for f in h for v in f['dets'] if v['report'] is not None and v['id'] is not None)]
        prev=sets(fs[:t+1])
        for w in [25,50,100]:
            end=min(len(fs)-1,t+w)
            gain=[len((x-y)&set(M[i]['reachable_target_ids'])) for x,y in zip(sets(fs[t+1:end+1]),prev)]
            result.append(dict(**s,window=w,length=end-t,visible=gain[0],detections=gain[1],reports=gain[2],
                distance=b[end]['distance_m']-b[t]['distance_m'],geometry=sum(h['new_explored_area_m2'] for h in b[t+1:end+1]),
                stalls=sum(b[k]['action']==1 and b[k+1]['distance_m']-b[k]['distance_m']<.01 for k in range(t,end)),
                unknown=sum(not x['aligned'] for x in fs[:end+1])))
    save(pd.DataFrame(result),'branches',True)
if __name__=='__main__':compare() if 'compare' in sys.argv else launch()
